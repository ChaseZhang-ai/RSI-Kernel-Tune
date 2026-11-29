"""Destination-passing RMS normalization for contiguous BF16 rows."""

import triton
import triton.language as tl


# Hidden width -> (block width, cooperating warps, pipeline stages).
_LAUNCH_CONFIG = {512: (512, 4, 1)}


@triton.jit
def _rmsnorm_row(hidden_states, weight, output, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    row_offset = row * BLOCK

    x = tl.load(hidden_states + row_offset + cols).to(tl.float32)
    mean_square = tl.sum(x * x, axis=0) * (1.0 / BLOCK)
    inv_rms = tl.rsqrt(mean_square + 1.0e-6)

    w = tl.load(weight + cols).to(tl.float32)
    y = (x * inv_rms) * w
    tl.store(output + row_offset + cols, y.to(tl.bfloat16))


def run(hidden_states, weight, output):
    batch, hidden_width = hidden_states.shape
    if batch == 0:
        return

    block, warps, stages = _LAUNCH_CONFIG[hidden_width]
    _rmsnorm_row[(batch,)](
        hidden_states, weight, output, BLOCK=block, num_warps=warps, num_stages=stages
    )
