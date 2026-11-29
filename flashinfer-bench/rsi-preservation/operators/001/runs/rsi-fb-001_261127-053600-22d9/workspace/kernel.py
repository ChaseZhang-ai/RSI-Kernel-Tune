# SPDX-License-Identifier: Apache-2.0
# Wide memory operations, CTA replication, and cache policies are inspired by
# CompoundingKernel-Explorer, FlashInfer/001_fused_add_rmsnorm_h2048 (QianQu).
import triton
import triton.language as tl


# Row width -> (tile width, warps, stages).
_ROW_CONFIGS = {2048: (2048, 4, 1)}


@triton.jit
def _fused_add_rmsnorm(H, R, W, Y, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    offset = tl.program_id(0) * BLOCK + col
    h = tl.load(H + offset).to(tl.float32)
    r = tl.load(R + offset).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / BLOCK) + 1.0e-6)
    tl.store(Y + offset, ((x * inv) * w).to(tl.bfloat16))


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    block, warps, stages = _ROW_CONFIGS[width]
    _fused_add_rmsnorm[(batch,)](
        hidden_states, residual, weight, output,
        BLOCK=block, num_warps=warps, num_stages=stages,
    )
