# SPDX-License-Identifier: Apache-2.0
# Based on RSI-Kernel-Tune's sol-example-triton-rmsnorm.
# CTA replication for small batches was inspired by QianQu's
# CompoundingKernel-Explorer, FlashInfer/026_rmsnorm_h7168.
import triton
import triton.language as tl


_SMALL_LAUNCH = {
    1: (512, 16, 3),
    7: (1024, 16, 3),
    32: (1792, 16, 3),
    64: (3584, 16, 3),
}
_ROW_LAUNCH = {
    "medium": (8192, 8, 3),
    "large": (2048, 8, 1),
}


@triton.jit
def _small(X, W, Y, SPAN: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 8192)
    shifted = lane + tl.program_id(1) * SPAN
    col = tl.where(shifted < 7168, shifted, shifted - 7168)

    # Every CTA computes the full row statistic. Only its leading lanes
    # handle the owned slice, whose data is already in registers.
    x = tl.load(X + row * 7168 + col, lane < 7168, 0).to(tl.float32)
    owned = lane < SPAN
    w = tl.load(W + col, owned, 0).to(tl.float32)
    # Accumulate one partial per half-row in each lane, then combine the pair.
    squares = tl.reshape(x * x, (2, 512, 8))
    partials = tl.sum(squares, 2)
    lane_sums = tl.sum(partials, 0)
    scale = tl.rsqrt(tl.sum(lane_sums, 0) * (1.0 / 7168) + 1e-6)
    tl.store(Y + row * 7168 + col, (x * scale) * w, owned)


@triton.jit
def _medium(X, W, Y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < 7168
    x = tl.load(X + row * 7168 + col, valid, 0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 7168) + 1e-6)
    w = tl.load(W + col, valid, 0).to(tl.float32)
    tl.store(Y + row * 7168 + col, (x * scale) * w, valid)


@triton.jit
def _add_row_sums(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@triton.jit
def _large(X, W, Y, batch, BLOCK: tl.constexpr):
    SEGMENTS: tl.constexpr = (7168 + BLOCK - 1) // BLOCK
    row = 2 * tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    base = row * 7168 + lane
    has_second = row + 1 < batch
    squares0 = tl.full((BLOCK,), 0, tl.float32)
    squares1 = tl.full((BLOCK,), 0, tl.float32)
    values0 = ()
    values1 = ()

    # Keep each row's input for writeback and accumulate across column segments.
    for segment in tl.static_range(SEGMENTS):
        start = segment * BLOCK
        valid = start + lane < 7168
        x0 = tl.load(X + base + start, valid, 0, cache_modifier=".cg")
        x1 = tl.load(X + base + start + 7168, valid & has_second, 0, cache_modifier=".cg")
        values0 += (x0,)
        values1 += (x1,)
        f0 = x0.to(tl.float32)
        f1 = x1.to(tl.float32)
        squares0 = tl.fma(f0, f0, squares0)
        squares1 = tl.fma(f1, f1, squares1)

    # Reduce both rows together so the warp sums share the CTA barriers.
    sum0, sum1 = tl.reduce((squares0, squares1), 0, _add_row_sums)
    scale0 = tl.rsqrt(sum0 * (1.0 / 7168) + 1e-6)
    scale1 = tl.rsqrt(sum1 * (1.0 / 7168) + 1e-6)

    for segment in tl.static_range(SEGMENTS):
        start = segment * BLOCK
        col = start + lane
        valid = col < 7168
        w = tl.load(W + col, valid, 0).to(tl.float32)
        y0 = (values0[segment].to(tl.float32) * scale0) * w
        y1 = (values1[segment].to(tl.float32) * scale1) * w
        tl.store(Y + base + start, y0, valid, cache_modifier=".cs")
        tl.store(Y + base + start + 7168, y1, valid & has_second, cache_modifier=".cs")


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch <= 64:
        key = 1 if batch == 1 else 7 if batch <= 7 else 32 if batch <= 32 else 64
        span, warps, stages = _SMALL_LAUNCH[key]
        _small[(batch, 7168 // span)](
            hidden_states, weight, output, span, num_warps=warps, num_stages=stages
        )
    elif batch < 1024:
        block, warps, stages = _ROW_LAUNCH["medium"]
        _medium[(batch,)](
            hidden_states, weight, output, block, num_warps=warps, num_stages=stages
        )
    else:
        block, warps, stages = _ROW_LAUNCH["large"]
        _large[(triton.cdiv(batch, 2),)](
            hidden_states, weight, output, batch, block, num_warps=warps, num_stages=stages
        )
