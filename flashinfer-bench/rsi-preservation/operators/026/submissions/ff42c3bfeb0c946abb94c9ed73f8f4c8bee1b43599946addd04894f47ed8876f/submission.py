# SPDX-License-Identifier: Apache-2.0
# Based on RSI-Kernel-Tune's sol-example-triton-rmsnorm.
# CTA replication for small batches was inspired by QianQu's
# CompoundingKernel-Explorer, FlashInfer/026_rmsnorm_h7168.
import triton
import triton.language as tl


# (output slices, row tile, warps, stages) by maximum small-batch size.
_SMALL_KNOBS = {
    1: (14, 8192, 16, 3),
    7: (7, 8192, 16, 3),
    32: (4, 8192, 16, 3),
    64: (2, 8192, 16, 3),
}

# (row tile, warps, stages, input cache, output cache, early weight load) by batch regime.
_ROW_KNOBS = {
    "medium": (8192, 8, 3, "", "", False),
    "large": (8192, 8, 1, ".cg", ".cs", True),
}


@triton.jit
def _small(X, W, Y, SPAN: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    shifted = lane + tl.program_id(1) * SPAN
    col = tl.where(shifted < 7168, shifted, shifted - 7168)

    # Every CTA computes the full row statistic. Only its leading lanes
    # handle the owned slice, whose data is already in registers.
    x = tl.load(X + row * 7168 + col, lane < 7168, 0).to(tl.float32)
    owned = lane < SPAN
    w = tl.load(W + col, owned, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 7168) + 1e-6)
    tl.store(Y + row * 7168 + col, (x * scale) * w, owned)


@triton.jit
def _unpack_bf16_pair(value):
    return tl.inline_asm_elementwise(
        """
        shl.b32 $0, $2, 16;
        and.b32 $1, $2, 0xffff0000;
        """,
        "=r,=r,r",
        [value],
        dtype=tl.uint32,
        is_pure=True,
        pack=2,
    ).to(tl.float32, bitcast=True)


@triton.jit
def _row(
    X, W, Y, BLOCK: tl.constexpr, LOAD_CACHE: tl.constexpr, STORE_CACHE: tl.constexpr,
    EARLY_WEIGHT: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < 7168
    activation = tl.load(X + row * 7168 + col, valid, 0, cache_modifier=LOAD_CACHE)
    x = activation.to(tl.float32)
    if EARLY_WEIGHT:
        stat = tl.sum(x * x, 0)
        w = tl.load(W + col, valid, 0)
        scale = tl.rsqrt(stat * (1.0 / 7168) + 1e-6)
        # Preserve packed activations in the upper half until their epilogue use.
        x = tl.where(col < BLOCK // 2, x, _unpack_bf16_pair(activation))
        w = w.to(tl.float32)
    else:
        scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 7168) + 1e-6)
        w = tl.load(W + col, valid, 0).to(tl.float32)
    tl.store(Y + row * 7168 + col, (x * scale) * w, valid, cache_modifier=STORE_CACHE)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch <= 64:
        limit = 1 if batch == 1 else 7 if batch <= 7 else 32 if batch <= 32 else 64
        parts, block, warps, stages = _SMALL_KNOBS[limit]
        _small[(batch, parts)](
            hidden_states, weight, output, SPAN=7168 // parts, BLOCK=block,
            num_warps=warps, num_stages=stages,
        )
    else:
        regime = "medium" if batch < 1024 else "large"
        block, warps, stages, load_cache, store_cache, early_weight = _ROW_KNOBS[regime]
        _row[(batch,)](
            hidden_states, weight, output, BLOCK=block, num_warps=warps, num_stages=stages,
            LOAD_CACHE=load_cache, STORE_CACHE=store_cache, EARLY_WEIGHT=early_weight,
        )
