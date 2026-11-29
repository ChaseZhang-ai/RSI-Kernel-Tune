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
    if SLICES <= 2:
        HALF: tl.constexpr = WIDTH // 2
        h_row = H + row * WIDTH
        r_row = R + row * WIDTH
        o_row = O + row * WIDTH
        cols = tl.arange(0, HALF)
        if SLICES == 1:
            owned = cols
            other = HALF + cols
            h = tl.load(h_row + owned, cache_modifier=".cg").to(tl.float32)
            r = tl.load(r_row + owned, cache_modifier=".cg").to(tl.float32)
            h_other = tl.load(h_row + other, cache_modifier=".cg").to(tl.float32)
            r_other = tl.load(r_row + other, cache_modifier=".cg").to(tl.float32)
        else:
            part = block % SLICES
            owned = part * HALF + cols
            # The half selector leaves each adjacent BF16 pair aligned.
            other = tl.max_contiguous(tl.multiple_of(owned ^ HALF, 2), 2)
            h = tl.load(h_row + owned).to(tl.float32)
            r = tl.load(r_row + owned).to(tl.float32)
            h_other = tl.load(h_row + other).to(tl.float32)
            r_other = tl.load(r_row + other).to(tl.float32)
        x = h + r
        x_other = h_other + r_other
        # Fold the two halves before the warp exchange. Only the full-row
        # path needs the second half's FP32 sums in the epilogue.
        ss = tl.sum(tl.fma(x_other, x_other, x * x), 0)
        inv_rms = tl.rsqrt(ss * (1.0 / WIDTH) + 1.0e-5)
        if SLICES == 1:
            w = tl.load(W + owned).to(tl.float32)
            tl.store(o_row + owned, (x * inv_rms) * w, cache_modifier=".cs")
            w_other = tl.load(W + other).to(tl.float32)
            tl.store(o_row + other, (x_other * inv_rms) * w_other, cache_modifier=".cs")
        else:
            w = tl.load(W + owned).to(tl.float32)
            tl.store(o_row + owned, (x * inv_rms) * w)
    else:
        col = tl.arange(0, WIDTH)
        offset = row * WIDTH + col
        h = tl.load(H + offset).to(tl.float32)
        r = tl.load(R + offset).to(tl.float32)
        x = h + r
        inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-5)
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
