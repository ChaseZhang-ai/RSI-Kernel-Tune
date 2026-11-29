# SPDX-License-Identifier: Apache-2.0
import os

import torch
import triton
import triton.language as tl


# (replicas per row, warps per CTA, pipeline stages)
_SMALL_CONFIGS = {
    1: (32, 8, 1),
    6: (4, 8, 1),
    34: (4, 8, 1),
    64: (2, 8, 1),
    79: (1, 8, 1),
}
_SMALL_DEFAULT = (1, 4, 1)

# (rows per CTA, warps per CTA, pipeline stages)
_LARGE_CONFIGS = {
    12383: (2, 4, 1),
    16254: (2, 4, 1),
}
_LARGE_DEFAULT = (2, 4, 1)


@triton.jit
def _small_rows(H, R, W, Y, PARTS: tl.constexpr):
    block = tl.program_id(0)
    row = block // PARTS
    part = block % PARTS
    lane_col = tl.arange(0, 2048)
    # Each replica reduces the entire row. Map its output segment to the
    # first positions so only those positions need weights and stores.
    segment: tl.constexpr = 2048 // PARTS
    col = ((lane_col // segment) ^ part) * segment + lane_col % segment
    owns_output = lane_col < segment
    offset = row * 2048 + col

    x = tl.load(H + offset).to(tl.float32) + tl.load(R + offset).to(tl.float32)
    weight = tl.load(W + col, owns_output, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 2048) + 1.0e-6)
    tl.store(Y + offset, (x * inv) * weight, owns_output)


@triton.jit(do_not_specialize=["batch"])
def _large_rows(H, R, W, Y, batch, ROWS: tl.constexpr, HAS_TAIL: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, 2048)
    offset = row[:, None] * 2048 + col[None, :]
    if HAS_TAIL:
        valid = row[:, None] < batch
        other = 0
    else:
        valid = None
        other = None

    hidden = tl.load(H + offset, valid, other, cache_modifier=".cg").to(tl.float32)
    residual = tl.load(R + offset, valid, other, cache_modifier=".cg").to(tl.float32)
    weight = tl.load(W + col).to(tl.float32)
    x = hidden + residual
    inv = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 2048) + 1.0e-6)
    tl.store(Y + offset, (x * inv[:, None]) * weight[None, :], valid)


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch <= 79:
        parts, warps, stages = _SMALL_CONFIGS.get(batch, _SMALL_DEFAULT)
        if parts > 1:
            sms = torch.cuda.get_device_properties(output.device).multi_processor_count
            override = os.environ.get("FK_TARGET_SMS")
            if override:
                sms = min(sms, int(override))
            while parts > 1 and batch * parts > sms:
                parts //= 2

        _small_rows[(batch * parts,)](
            hidden_states, residual, weight, output, parts, num_warps=warps, num_stages=stages
        )
    else:
        rows, warps, stages = _LARGE_CONFIGS.get(batch, _LARGE_DEFAULT)
        _large_rows[(triton.cdiv(batch, rows),)](
            hidden_states, residual, weight, output, batch, rows, batch % rows != 0,
            num_warps=warps, num_stages=stages,
        )
