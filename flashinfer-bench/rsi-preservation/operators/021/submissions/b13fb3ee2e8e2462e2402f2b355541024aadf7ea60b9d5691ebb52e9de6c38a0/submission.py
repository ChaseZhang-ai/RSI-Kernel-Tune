"""Single-pass BF16 RMSNorm for dense rows of 128 elements."""

from bisect import bisect_left

import triton
import triton.language as tl


_BATCH_CUTOFFS = (512, 4096)
# Rows per CTA, warps per CTA, pipeline stages.
_TILES = ((1, 1, 1), (8, 2, 1), (32, 4, 1))


@triton.jit(do_not_specialize=["batch"])
def _normalize(x_ptr, weight_ptr, out_ptr, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    offsets = row[:, None] * 128 + col[None, :]
    mask = None
    if FULL:
        x = tl.load(x_ptr + offsets).to(tl.float32)
    else:
        mask = row[:, None] < batch
        x = tl.load(x_ptr + offsets, mask, other=0).to(tl.float32)

    # Reduce adjacent groups of four before the reduction over the row.
    squares = tl.reshape(x * x, (ROWS, 32, 4))
    partial = tl.sum(squares, axis=2)
    mean_square = tl.sum(partial, axis=1) * (1.0 / 128.0)
    scale = tl.rsqrt(mean_square + 1e-6)

    # Load weights in the activation tile's layout to avoid a shared-memory exchange.
    weight_cols = tl.broadcast_to(col[None, :], (ROWS, 128))
    weight = tl.load(weight_ptr + weight_cols).to(tl.float32)
    normalized = (x * scale[:, None]) * weight
    tl.store(out_ptr + offsets, normalized.to(tl.bfloat16), mask)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    rows, warps, stages = _TILES[bisect_left(_BATCH_CUTOFFS, batch)]
    _normalize[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch, ROWS=rows, FULL=batch % rows == 0,
        num_warps=warps, num_stages=stages,
    )
