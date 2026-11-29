# SPDX-License-Identifier: Apache-2.0
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl


# Configurations are (row replicas, rows per CTA, warps, stages).
_CONFIGS = {
    1: (16, 1, 4, 1),
    6: (8, 1, 4, 1),
    34: (2, 1, 4, 1),
    64: (1, 1, 4, 1),
    79: (1, 1, 4, 1),
    12383: (1, 4, 8, 1),
    16254: (1, 4, 8, 1),
}
_WHOLE_ROW = (1, 1, 4, 1)
_STREAMING = (1, 4, 8, 1)


@triton.jit
def _sliced_rows(H, R, W, Y, WIDTH: tl.constexpr, REPLICAS: tl.constexpr):
    slice_width: tl.constexpr = WIDTH // REPLICAS
    pid = tl.program_id(0)
    row = pid // REPLICAS
    part = pid % REPLICAS

    # Rotate the row so the owned slice is first in the CTA's column vector.
    local_cols = tl.arange(0, WIDTH)
    cols = (local_cols + part * slice_width) % WIDTH
    offsets = row * WIDTH + cols
    owned = local_cols < slice_width

    hidden = tl.load(H + offsets).to(tl.float32)
    residual = tl.load(R + offsets).to(tl.float32)
    weight = tl.load(W + cols, owned, other=0).to(tl.float32)
    added = hidden + residual
    inv_rms = tl.rsqrt(tl.sum(added * added, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    result = ((added * inv_rms) * weight).to(tl.bfloat16)
    tl.store(Y + offsets, result, owned)


@triton.jit
def _whole_rows(H, R, W, Y, WIDTH: tl.constexpr):
    cols = tl.arange(0, WIDTH)
    offsets = tl.program_id(0) * WIDTH + cols
    hidden = tl.load(H + offsets).to(tl.float32)
    residual = tl.load(R + offsets).to(tl.float32)
    weight = tl.load(W + cols).to(tl.float32)
    added = hidden + residual
    inv_rms = tl.rsqrt(tl.sum(added * added, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    result = ((added * inv_rms) * weight).to(tl.bfloat16)
    tl.store(Y + offsets, result)


@triton.jit
def _streaming_rows(H, R, W, Y, BATCH, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, WIDTH)
    offsets = rows[:, None] * WIDTH + cols[None, :]
    valid = rows[:, None] < BATCH

    weight = tl.load(W + cols).to(tl.float32)
    hidden = tl.load(H + offsets, valid, other=0, cache_modifier=".cg").to(tl.float32)
    residual = tl.load(R + offsets, valid, other=0, cache_modifier=".cg").to(tl.float32)
    added = hidden + residual
    inv_rms = tl.rsqrt(tl.sum(added * added, axis=1) * (1.0 / WIDTH) + 1.0e-6)
    result = ((added * inv_rms[:, None]) * weight[None, :]).to(tl.bfloat16)
    tl.store(Y + offsets, result, valid)


@lru_cache(maxsize=None)
def _device_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    replicas, rows, warps, stages = _CONFIGS.get(
        batch, _WHOLE_ROW if batch <= 79 else _STREAMING
    )
    if replicas > 1:
        sms = _device_sms(output.device)
        override = os.getenv("FK_TARGET_SMS")
        if override:
            sms = min(sms, int(override))
        slots = max(1, sms // batch)
        replicas = min(replicas, 1 << (slots.bit_length() - 1))

    if replicas > 1:
        _sliced_rows[(batch * replicas,)](
            hidden_states, residual, weight, output, width, replicas,
            num_warps=warps, num_stages=stages,
        )
    elif rows == 1:
        _whole_rows[(batch,)](
            hidden_states, residual, weight, output, width,
            num_warps=warps, num_stages=stages,
        )
    else:
        _streaming_rows[(triton.cdiv(batch, rows),)](
            hidden_states, residual, weight, output, batch, width, rows,
            num_warps=warps, num_stages=stages,
        )
