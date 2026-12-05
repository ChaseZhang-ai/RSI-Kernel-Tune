"""Direct-launch BF16 RMSNorm for contiguous rows of 128 elements."""

import triton
import triton.language as tl


# Upper batch bound, rows per program, warps per program, pipeline stages.
_LAUNCH_CONFIGS = (
    (136, 1, 1, 1),
    (512, 2, 1, 1),
    (4096, 8, 2, 1),
    (float("inf"), 32, 4, 1),
)


@triton.jit(do_not_specialize=["batch"])
def _rmsnorm(X, W, Y, batch, ROWS: tl.constexpr, FULL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 128)
    offsets = row[:, None] * 128 + col[None, :]
    weight_cols = tl.broadcast_to(col[None, :], (ROWS, 128))
    weight = tl.load(W + weight_cols).to(tl.float32)
    if FULL:
        x = tl.load(X + offsets).to(tl.float32)
    else:
        valid = row[:, None] < batch
        x = tl.load(X + offsets, valid, other=0).to(tl.float32)

    mean_square = tl.sum(x * x, axis=1) * (1.0 / 128)
    inv_rms = tl.rsqrt(mean_square + 1e-6)
    result = ((x * inv_rms[:, None]) * weight).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if FULL:
        tl.store(Y + offsets, result)
    else:
        tl.store(Y + offsets, result, valid)


def run(hidden_states, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    for limit, rows, warps, stages in _LAUNCH_CONFIGS:
        if batch <= limit:
            break

    _rmsnorm[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch,
        ROWS=rows, FULL=batch % rows == 0, num_warps=warps, num_stages=stages,
    )
