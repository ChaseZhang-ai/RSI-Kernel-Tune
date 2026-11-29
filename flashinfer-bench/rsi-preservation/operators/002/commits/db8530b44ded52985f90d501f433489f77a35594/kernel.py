# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# Inclusive batch limits mapped to (rows per CTA, slices per row, warps, stages).
_DENSE_CONFIGS = {
    4: (1, 16, 4, 1),
    16: (1, 8, 4, 1),
    80: (1, 2, 4, 1),
    256: (1, 1, 4, 1),
    float("inf"): (2, 1, 8, 1),
}
_STRIDED_CONFIGS = {4096: (4, 1)}


@triton.jit
def _row_scale(values, axis: tl.constexpr, width: tl.constexpr):
    return tl.rsqrt(tl.sum(values * values, axis) * (1.0 / width) + 1.0e-5)


@triton.jit
def _dense_slice(hidden, residual, weight, output, width: tl.constexpr, parts: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    start = tl.program_id(1) * (width // parts)
    row_start = row * width
    cols = tl.arange(0, width)
    own_cols = start + tl.arange(0, width // parts)

    h = tl.load(hidden + row_start + cols).to(tl.float32)
    r = tl.load(residual + row_start + cols).to(tl.float32)
    scale = _row_scale(h + r, 0, width)

    h_own = tl.load(hidden + row_start + own_cols).to(tl.float32)
    r_own = tl.load(residual + row_start + own_cols).to(tl.float32)
    w = tl.load(weight + own_cols).to(tl.float32)
    tl.store(output + row_start + own_cols, ((h_own + r_own) * scale) * w)


@triton.jit(do_not_specialize=["batch"])
def _dense_rows(hidden, residual, weight, output, batch, width: tl.constexpr, rows: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * rows + tl.arange(0, rows)
    cols = tl.arange(0, width)
    offsets = row[:, None] * width + cols[None, :]

    if rows == 1:
        h = tl.load(hidden + offsets).to(tl.float32)
        r = tl.load(residual + offsets).to(tl.float32)
    else:
        valid = row[:, None] < batch
        h = tl.load(hidden + offsets, valid, other=0).to(tl.float32)
        r = tl.load(residual + offsets, valid, other=0).to(tl.float32)

    values = h + r
    scale = _row_scale(values, 1, width)
    w = tl.load(weight + cols).to(tl.float32)
    result = (values * scale[:, None]) * w[None, :]
    if rows == 1:
        tl.store(output + offsets, result)
    else:
        tl.store(output + offsets, result, valid)


@triton.jit
def _strided_row(
    hidden, residual, weight, output, width: tl.constexpr,
    hs_row: tl.constexpr, hs_col: tl.constexpr,
    rs_row: tl.constexpr, rs_col: tl.constexpr,
    ws_col: tl.constexpr, os_row: tl.constexpr, os_col: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, width).to(tl.int64)
    h = tl.load(hidden + row * hs_row + cols * hs_col).to(tl.float32)
    r = tl.load(residual + row * rs_row + cols * rs_col).to(tl.float32)
    values = h + r
    scale = _row_scale(values, 0, width)
    w = tl.load(weight + cols * ws_col).to(tl.float32)
    tl.store(output + row * os_row + cols * os_col, (values * scale) * w)


def _dense_config(tensors, batch):
    device = tensors[-1].device
    if device.type != "cuda":
        return None
    for tensor in tensors:
        if (
            tensor.device != device
            or tensor.dtype != torch.bfloat16
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 16
        ):
            return None
    for limit, cfg in _DENSE_CONFIGS.items():
        if batch <= limit:
            return cfg


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    cfg = _dense_config(tensors, batch)
    with torch.cuda.device(output.device):
        if cfg is None:
            warps, stages = _STRIDED_CONFIGS[width]
            _strided_row[(batch,)](
                *tensors, width, *hidden_states.stride(), *residual.stride(),
                *weight.stride(), *output.stride(), num_warps=warps, num_stages=stages,
            )
        else:
            rows, parts, warps, stages = cfg
            if parts > 1:
                _dense_slice[(batch, parts)](
                    *tensors, width, parts, num_warps=warps, num_stages=stages,
                )
            else:
                _dense_rows[(triton.cdiv(batch, rows),)](
                    *tensors, batch, width, rows, num_warps=warps, num_stages=stages,
                )
