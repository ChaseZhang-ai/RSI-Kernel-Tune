# SPDX-License-Identifier: Apache-2.0
import triton
import triton.language as tl


# Hidden width -> (tile width, num_warps, num_stages).
_ROW_CONFIG = {2048: (2048, 4, 3)}


@triton.jit
def _fused_add_rmsnorm(hidden_states, residual, weight, output, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * BLOCK + col
    h = tl.load(hidden_states + offset).to(tl.float32)
    r = tl.load(residual + offset).to(tl.float32)
    w = tl.load(weight + col).to(tl.float32)

    x = h + r
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-6)
    tl.store(output + offset, ((x * inv_rms) * w).to(tl.bfloat16))


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    block, warps, stages = _ROW_CONFIG[width]
    _fused_add_rmsnorm[(batch,)](
        hidden_states, residual, weight, output,
        BLOCK=block, num_warps=warps, num_stages=stages,
    )
