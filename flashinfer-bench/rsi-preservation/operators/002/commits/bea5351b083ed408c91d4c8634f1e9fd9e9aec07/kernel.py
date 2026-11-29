# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# (maximum batch, output slices per row, warps, stages)
_ALIGNED_CONFIGS = (
    (7, 8, 8, 1),
    (16, 4, 8, 1),
    (79, 2, 4, 1),
    (float("inf"), 1, 4, 1),
)
_STRIDED_CONFIG = (4, 1)
_WIDTH = 4096
_ALIGNMENT = 16


@triton.jit
def _aligned_row(H, R, W, O, WIDTH: tl.constexpr, SLICES: tl.constexpr):
    block = tl.program_id(0)
    row = block // SLICES
    col = tl.arange(0, WIDTH)
    offset = row * WIDTH + col
    if SLICES == 1:
        h = tl.load(H + offset, cache_modifier=".cg").to(tl.float32)
        r = tl.load(R + offset, cache_modifier=".cg").to(tl.float32)
    else:
        h = tl.load(H + offset).to(tl.float32)
        r = tl.load(R + offset).to(tl.float32)
    x = h + r
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-5)
    if SLICES == 1:
        w = tl.load(W + col).to(tl.float32)
        tl.store(O + offset, (x * inv_rms) * w, cache_modifier=".cs")
    else:
        owns_col = col // (WIDTH // SLICES) == block % SLICES
        w = tl.load(W + col, mask=owns_col, other=0).to(tl.float32)
        tl.store(O + offset, (x * inv_rms) * w, mask=owns_col)


@triton.jit
def _strided_row(
    H, R, W, O, WIDTH: tl.constexpr,
    H_ROW: tl.constexpr, H_COL: tl.constexpr,
    R_ROW: tl.constexpr, R_COL: tl.constexpr,
    W_COL: tl.constexpr, O_ROW: tl.constexpr, O_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH).to(tl.int64)
    h = tl.load(H + row * H_ROW + col * H_COL).to(tl.float32)
    r = tl.load(R + row * R_ROW + col * R_COL).to(tl.float32)
    x = h + r
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-5)
    w = tl.load(W + col * W_COL).to(tl.float32)
    tl.store(O + row * O_ROW + col * O_COL, (x * inv_rms) * w)


def _aligned_config(batch, tensors):
    for tensor in tensors:
        if (tensor.dtype != torch.bfloat16 or not tensor.is_contiguous()
                or tensor.data_ptr() % _ALIGNMENT):
            return None
    for limit, slices, warps, stages in _ALIGNED_CONFIGS:
        if batch <= limit:
            return slices, warps, stages


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    config = _aligned_config(batch, tensors)
    # Triton launches on the active stream of the current device.
    with torch.cuda.device(hidden_states.device):
        if config is not None:
            slices, warps, stages = config
            _aligned_row[(batch * slices,)](
                *tensors, _WIDTH, slices, num_warps=warps, num_stages=stages,
            )
        else:
            warps, stages = _STRIDED_CONFIG
            _strided_row[(batch,)](
                *tensors, width, *hidden_states.stride(), *residual.stride(),
                weight.stride(0), *output.stride(), num_warps=warps, num_stages=stages,
            )
