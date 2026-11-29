# SPDX-License-Identifier: Apache-2.0
import os

import torch
import triton
import triton.language as tl


_HIDDEN = 2048
_SECTOR = 64  # BF16 elements in a 128-byte stripe.

_SMALL_PARTS = {1: 8, 6: 8, 34: 4, 64: 2, 79: 1}
# Output partitions per row -> (warps, stages).
_SLICE_KNOBS = {1: (4, 1), 2: (4, 1), 4: (2, 1), 8: (1, 1)}
# Hidden size -> (rows, columns per stripe, warps, stages).
_STREAM_KNOBS = {2048: (4, 256, 4, 1)}


@triton.jit
def _add_row(H, R, row, col, HS0: tl.constexpr, HS1: tl.constexpr,
             RS0: tl.constexpr, RS1: tl.constexpr):
    h = tl.load(H + row * HS0 + col * HS1).to(tl.float32)
    r = tl.load(R + row * RS0 + col * RS1).to(tl.float32)
    return h + r


@triton.jit
def _striped_row(H, R, W, Y,
                 HS0: tl.constexpr, HS1: tl.constexpr,
                 RS0: tl.constexpr, RS1: tl.constexpr,
                 WS: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr,
                 HIDDEN: tl.constexpr, SECTOR: tl.constexpr,
                 PARTS: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // PARTS
    part = pid % PARTS
    local_col = tl.arange(0, HIDDEN // PARTS)
    # Each program writes one stripe from each group and reduces the whole row.
    group_base = local_col // SECTOR * (PARTS * SECTOR)
    within_sector = local_col % SECTOR
    col = group_base + part * SECTOR + within_sector
    weight = tl.load(W + col * WS).to(tl.float32)
    x = _add_row(H, R, row, col, HS0, HS1, RS0, RS1)
    squares = x * x
    for other_part in tl.static_range(1, PARTS):
        other_col = group_base + (part ^ other_part) * SECTOR + within_sector
        other = _add_row(H, R, row, other_col, HS0, HS1, RS0, RS1)
        squares = tl.fma(other, other, squares)

    scale = tl.rsqrt(tl.sum(squares, axis=0) * (1.0 / HIDDEN) + 1.0e-6)
    tl.store(Y + row * YS0 + col * YS1, (x * scale) * weight)


@triton.jit
def _row_tile(H, R, W, Y, batch,
              HS0: tl.constexpr, HS1: tl.constexpr,
              RS0: tl.constexpr, RS1: tl.constexpr,
              WS: tl.constexpr, YS0: tl.constexpr, YS1: tl.constexpr,
              HIDDEN: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    stripe = tl.arange(0, HIDDEN // COLS)
    lane_col = tl.arange(0, COLS)
    col = stripe[None, :, None] * COLS + lane_col[None, None, :]
    row = row[:, None, None]
    valid = row < batch

    h = tl.load(H + row * HS0 + col * HS1, valid, 0, cache_modifier=".cg")
    r = tl.load(R + row * RS0 + col * RS1, valid, 0, cache_modifier=".cg")
    x = h.to(tl.float32) + r.to(tl.float32)
    # Fold the stripes into one partial per column before the row reduction.
    partial = tl.sum(x * x, axis=1)
    scale = tl.rsqrt(tl.sum(partial, axis=1) * (1.0 / HIDDEN) + 1.0e-6)
    # Load weights in each row's layout to keep the epilogue warp-local.
    weight = tl.load(W + col * WS, valid, 0).to(tl.float32)
    tl.store(Y + row * YS0 + col * YS1, (x * scale[:, None, None]) * weight,
             valid, cache_modifier=".cs")


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    strides = (*hidden_states.stride(), *residual.stride(), weight.stride(0),
               *output.stride())
    preferred_parts = _SMALL_PARTS.get(batch)
    if preferred_parts is not None:
        parts = preferred_parts
        if parts > 1:
            sms = torch.cuda.get_device_properties(hidden_states.device).multi_processor_count
            override = os.environ.get("FK_TARGET_SMS")
            if override:
                sms = min(sms, int(override))
            while parts > 1 and batch * parts > sms:
                parts //= 2
        warps, stages = _SLICE_KNOBS[parts]
        _striped_row[(batch * parts,)](
            hidden_states, residual, weight, output, *strides, _HIDDEN, _SECTOR,
            parts, num_warps=warps, num_stages=stages,
        )
    else:
        rows, cols, warps, stages = _STREAM_KNOBS[_HIDDEN]
        _row_tile[(triton.cdiv(batch, rows),)](
            hidden_states, residual, weight, output, batch, *strides,
            _HIDDEN, rows, cols, num_warps=warps, num_stages=stages,
        )
