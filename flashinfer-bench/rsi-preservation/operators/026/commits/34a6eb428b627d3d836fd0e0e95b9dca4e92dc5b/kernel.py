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

# (row tile, warps, stages, input cache, output cache) by batch regime.
_ROW_KNOBS = {
    "medium": (8192, 8, 3, "", ""),
    "large": (8192, 8, 1, ".cg", ".cs"),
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
def _row(X, W, Y, BLOCK: tl.constexpr, LOAD_CACHE: tl.constexpr, STORE_CACHE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < 7168
    x = tl.load(X + row * 7168 + col, valid, 0, cache_modifier=LOAD_CACHE).to(tl.float32)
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
        block, warps, stages, load_cache, store_cache = _ROW_KNOBS[regime]
        _row[(batch,)](
            hidden_states, weight, output, BLOCK=block, num_warps=warps, num_stages=stages,
            LOAD_CACHE=load_cache, STORE_CACHE=store_cache,
        )
