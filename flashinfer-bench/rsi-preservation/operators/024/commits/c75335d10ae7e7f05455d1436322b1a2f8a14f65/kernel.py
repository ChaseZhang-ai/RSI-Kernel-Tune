"""Destination-passing BF16 RMSNorm for hidden size 2048."""

import torch
import triton
import triton.language as tl


# Hidden size -> (row tile, warps, stages).
_ROW_CONFIG = {2048: (2048, 4, 3)}


@triton.jit
def _strided_row(X, W, Y, X_ROW, X_COL: tl.constexpr, W_COL: tl.constexpr,
                 Y_ROW, Y_COL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK).to(tl.int64)
    x = tl.load(X + row * X_ROW + col * X_COL).to(tl.float32)
    w = tl.load(W + col * W_COL).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / BLOCK) + 1e-6)
    tl.store(Y + row * Y_ROW + col * Y_COL, ((x * inv) * w).to(tl.bfloat16))


def run(hidden_states, weight, output):
    batch, hidden = hidden_states.shape
    if batch == 0:
        return

    block, warps, stages = _ROW_CONFIG[hidden]
    with torch.cuda.device(hidden_states.device):
        _strided_row[(batch,)](
            hidden_states, weight, output,
            *hidden_states.stride(), weight.stride(0), *output.stride(),
            BLOCK=block, num_warps=warps, num_stages=stages, enable_fp_fusion=False,
        )
