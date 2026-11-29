# SPDX-License-Identifier: Apache-2.0
# Wide memory operations, CTA replication, and cache policies are inspired by
# CompoundingKernel-Explorer, FlashInfer/001_fused_add_rmsnorm_h2048 (QianQu).
import os

import torch
import triton
import triton.language as tl


_HIDDEN = 2048
# (output slices per row, rows per CTA, warps, stages)
_SHAPE_KNOBS = {
    1: (16, 1, 4, 1),
    6: (8, 1, 4, 1),
    34: (2, 1, 4, 1),
    64: (1, 1, 4, 1),
    79: (1, 1, 4, 1),
}
_SINGLE_ROW = (1, 1, 4, 1)
_STREAMING = (1, 4, 8, 1)


@triton.jit
def _sliced_rows(H, R, W, Y, WIDTH: tl.constexpr, SLICES: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // SLICES
    part = pid % SLICES
    span: tl.constexpr = WIDTH // SLICES
    lane = tl.arange(0, WIDTH)
    # Place each program's output slice at the same positions in its reduction tile.
    col = ((lane // span) ^ part) * span + lane % span
    offset = row * WIDTH + col
    owned = lane < span

    h = tl.load(H + offset).to(tl.float32)
    r = tl.load(R + offset).to(tl.float32)
    w = tl.load(W + col, owned, other=0).to(tl.float32)
    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-6)
    tl.store(Y + offset, ((x * inv) * w).to(tl.bfloat16), owned)


@triton.jit
def _tiled_rows(
    H, R, W, Y, batch, WIDTH: tl.constexpr, ROWS: tl.constexpr,
    MASK_TAIL: tl.constexpr,
):
    col = tl.arange(0, WIDTH)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    offset = row[:, None] * WIDTH + col[None, :]
    cache: tl.constexpr = ".cg" if ROWS > 1 else ""
    w = tl.load(W + col).to(tl.float32)
    if MASK_TAIL:
        valid = row[:, None] < batch
        h = tl.load(H + offset, valid, other=0, cache_modifier=cache).to(tl.float32)
        r = tl.load(R + offset, valid, other=0, cache_modifier=cache).to(tl.float32)
    else:
        h = tl.load(H + offset, cache_modifier=cache).to(tl.float32)
        r = tl.load(R + offset, cache_modifier=cache).to(tl.float32)

    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / WIDTH) + 1.0e-6)
    y = ((x * inv[:, None]) * w[None, :]).to(tl.bfloat16)
    if MASK_TAIL:
        tl.store(Y + offset, y, valid)
    else:
        tl.store(Y + offset, y)


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    default = _STREAMING if batch >= 256 else _SINGLE_ROW
    slices, rows, warps, stages = _SHAPE_KNOBS.get(batch, default)
    if slices > 1:
        sms = torch.cuda.get_device_properties(output.device).multi_processor_count
        target_sms = max(1, min(sms, int(os.environ.get("FK_TARGET_SMS", sms))))
        slots_per_row = max(1, target_sms // batch)
        slices = min(slices, 1 << (slots_per_row.bit_length() - 1))

    if slices > 1:
        _sliced_rows[(batch * slices,)](
            hidden_states, residual, weight, output, _HIDDEN, slices,
            num_warps=warps, num_stages=stages,
        )
    else:
        _tiled_rows[(triton.cdiv(batch, rows),)](
            hidden_states, residual, weight, output, batch, _HIDDEN, rows,
            batch % rows != 0, num_warps=warps, num_stages=stages,
        )
