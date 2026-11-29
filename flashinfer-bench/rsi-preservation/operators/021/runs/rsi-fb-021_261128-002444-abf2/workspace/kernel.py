"""One-pass BF16 RMSNorm for rows of 128 elements."""

import triton
import triton.language as tl


# (largest batch, rows per CTA, warps, stages), in ascending batch order.
_TILES = (
    (512, 1, 1, 1),
    (4096, 8, 4, 1),
    (131072, 16, 2, 1),
    (float("inf"), 16, 4, 1),
)


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm(X, W, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 128)
    offsets = rows[:, None] * 128 + cols[None, :]
    # Match the activation layout so each warp can load its own weights.
    weight_cols = tl.broadcast_to(cols[None, :], (ROWS, 128))
    weight = tl.load(W + weight_cols).to(tl.float32)

    if FULL:
        values = tl.load(X + offsets).to(tl.float32)
    else:
        active = rows[:, None] < batch
        values = tl.load(X + offsets, active, other=0).to(tl.float32)

    mean_square = tl.sum(values * values, axis=1) * (1.0 / 128)
    inv_rms = tl.rsqrt(mean_square + 1e-6)
    result = (values * inv_rms[:, None] * weight).to(tl.bfloat16)

    if FULL:
        tl.store(Y + offsets, result)
    else:
        tl.store(Y + offsets, result, active)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for max_batch, rows, warps, stages in _TILES:
        if batch <= max_batch:
            break

    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states,
        weight,
        output,
        batch,
        ROWS=rows,
        FULL=batch % rows == 0,
        num_warps=warps,
        num_stages=stages,
    )
