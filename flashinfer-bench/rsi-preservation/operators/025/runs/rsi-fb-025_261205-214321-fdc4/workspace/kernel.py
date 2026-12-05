"""Fused row-wise RMS normalization for BF16 tensors."""

import os

import torch
import triton
import triton.language as tl


# Inclusive batch limit, output slices per row, warps, pipeline stages.
_LAUNCH_BY_WIDTH = {
    4096: (
        (16, 8, 16, 1),
        (64, 2, 16, 1),
        (256, 1, 16, 1),
        (float("inf"), 1, 4, 1),
    ),
}


@triton.jit
def _normalize_rows(
    hidden, scale, dest,
    hidden_row_stride: tl.constexpr,
    hidden_col_stride: tl.constexpr,
    scale_stride: tl.constexpr,
    dest_row_stride: tl.constexpr,
    dest_col_stride: tl.constexpr,
    row_width: tl.constexpr,
    slices_per_row: tl.constexpr,
):
    if slices_per_row > 1:
        row = tl.program_id(1)
    else:
        row = tl.program_id(0)

    feature = tl.arange(0, row_width)
    row_index = row.to(tl.int64)
    hidden_row = hidden + row_index * hidden_row_stride
    dest_row = dest + row_index * dest_row_stride
    values = tl.load(hidden_row + feature * hidden_col_stride).to(tl.float32)

    if slices_per_row > 1:
        slice_width: tl.constexpr = row_width // slices_per_row
        owned = feature // slice_width == tl.program_id(0)
        weights_bf16 = tl.load(scale + feature * scale_stride, owned, other=0)

    square_sum = tl.sum(values * values, 0)
    inv_rms = tl.rsqrt(tl.fma(square_sum, 1.0 / row_width, 1.0e-5))
    normalized = values * inv_rms

    if slices_per_row == 1:
        weights_bf16 = tl.load(scale + feature * scale_stride)
    result = (normalized * weights_bf16.to(tl.float32)).to(tl.bfloat16)
    addresses = dest_row + feature * dest_col_stride

    if slices_per_row > 1:
        tl.store(addresses, result, owned)
    else:
        tl.store(addresses, result)


def run(hidden_states, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    for batch_limit, slices, warps, stages in _LAUNCH_BY_WIDTH[width]:
        if batch <= batch_limit:
            break

    grid = (batch,)
    if slices > 1:
        physical_sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
        cap = os.getenv("FK_TARGET_SMS")
        effective_sms = physical_sms if cap is None else min(physical_sms, int(cap))
        if batch * slices <= effective_sms:
            grid = (slices, batch)
        else:
            slices = 1

    _normalize_rows[grid](
        hidden_states, weight, output,
        *hidden_states.stride(), weight.stride(0), *output.stride(),
        width, slices, num_warps=warps, num_stages=stages,
    )
