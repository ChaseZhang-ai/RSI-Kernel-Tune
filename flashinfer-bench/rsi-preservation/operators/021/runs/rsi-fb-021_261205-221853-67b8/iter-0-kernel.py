"""Fused BF16 RMSNorm with the tiered row geometry specified in M0."""

from bisect import bisect_left

import triton
import triton.language as tl


_BATCH_LIMITS = (256, 1024, 16384)
# (rows per CTA, warps per CTA, stages), ordered by increasing batch size.
_LAUNCH_CONFIGS = ((1, 1, 2), (4, 2, 2), (16, 4, 2), (32, 4, 2))


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm(
    X,
    W,
    Y,
    batch,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    INV_WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    FULL: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    offsets = rows[:, None] * WIDTH + cols[None, :]

    if FULL:
        x = tl.load(X + offsets, eviction_policy="evict_first")
    else:
        valid = rows[:, None] < batch
        x = tl.load(X + offsets, valid, other=0.0, eviction_policy="evict_first")
    x = x.to(tl.float32)
    weight = tl.load(W + cols, eviction_policy="evict_last").to(tl.float32)

    mean_square = tl.sum(x * x, axis=1) * INV_WIDTH
    inv_rms = tl.rsqrt(mean_square + EPS)
    result = ((x * inv_rms[:, None]) * weight[None, :]).to(tl.bfloat16)

    if FULL:
        tl.store(Y + offsets, result)
    else:
        tl.store(Y + offsets, result, valid)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    rows, warps, stages = _LAUNCH_CONFIGS[bisect_left(_BATCH_LIMITS, batch)]
    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states,
        weight,
        output,
        batch,
        ROWS=rows,
        WIDTH=128,
        INV_WIDTH=0.0078125,
        EPS=1e-6,
        FULL=batch % rows == 0,
        num_warps=warps,
        num_stages=stages,
    )
