# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 residual add and rowwise RMS normalization."""

import os

import torch
import triton
import triton.language as tl


# Hidden size: (column tile, number of warps, number of stages).
_ROW_CONFIGS = {7168: (8192, 8, 1)}
_SPLIT_COUNTS = (4, 2)


@triton.jit
def _fused_row(
    hidden,
    residual,
    weight,
    output,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIPES: tl.constexpr,
):
    columns = tl.arange(0, BLOCK)
    offsets = tl.program_id(0) * WIDTH + columns
    valid = columns < WIDTH

    hidden_values = tl.load(hidden + offsets, valid, 0).to(tl.float32)
    residual_values = tl.load(residual + offsets, valid, 0).to(tl.float32)
    values = hidden_values + residual_values
    sum_squares = tl.sum(values * values, axis=0)
    inv_rms = tl.rsqrt(sum_squares * (1.0 / WIDTH) + 1e-6)

    if STRIPES == 1:
        owned = valid
    else:
        stripe_width: tl.constexpr = WIDTH // STRIPES
        start = tl.program_id(1) * stripe_width
        owned = (columns >= start) & (columns < start + stripe_width)

    weights = tl.load(weight + columns, owned, 0).to(tl.float32)
    normalized = (values * inv_rms) * weights
    tl.store(output + offsets, normalized.to(tl.bfloat16), owned)


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    block, warps, stages = _ROW_CONFIGS[width]
    sms = torch.cuda.get_device_properties(output.device).multi_processor_count
    target_sms = os.getenv("FK_TARGET_SMS")
    if target_sms:
        sms = min(sms, int(target_sms))

    stripes = 1
    for count in _SPLIT_COUNTS:
        if batch * count <= sms:
            stripes = count
            break

    _fused_row[(batch, stripes)](
        hidden_states, residual, weight, output,
        WIDTH=width, BLOCK=block, STRIPES=stripes,
        num_warps=warps, num_stages=stages,
    )
