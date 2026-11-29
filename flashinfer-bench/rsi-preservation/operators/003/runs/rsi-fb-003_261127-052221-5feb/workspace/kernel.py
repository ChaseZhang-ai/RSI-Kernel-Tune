# SPDX-License-Identifier: Apache-2.0
"""Fused BF16 add and RMSNorm at hidden size 7168."""

import triton
import triton.language as tl


# Output stripes per row, warps per CTA, stages, and padded row tile.
_ROW_KNOBS = {
    "small": (4, 16, 1, 8192),
    "medium": (2, 16, 1, 8192),
    "whole": (1, 8, 1, 8192),
}


@triton.jit
def _fused_row(
    hidden, residual, weight, output,
    WIDTH: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr,
):
    local = tl.arange(0, BLOCK)
    valid = local < WIDTH
    if PARTS > 1:
        STRIPE: tl.constexpr = WIDTH // PARTS
        GROUP: tl.constexpr = 256
        # Rotate in aligned groups so each CTA owns the start of its tile.
        group_start = tl.program_id(1) * STRIPE + (local // GROUP) * GROUP
        group_start = tl.where(group_start < WIDTH, group_start, group_start - WIDTH)
        column = group_start + local % GROUP
        owns_output = local < STRIPE
        w = tl.load(weight + column, owns_output, 0).to(tl.float32)
    else:
        column = local
        owns_output = valid

    offset = tl.program_id(0).to(tl.int64) * WIDTH + column
    x = tl.load(hidden + offset, valid, 0).to(tl.float32)
    r = tl.load(residual + offset, valid, 0).to(tl.float32)
    v = x + r
    inv_rms = tl.rsqrt(tl.sum(v * v, 0) * (1.0 / WIDTH) + 1e-6)

    if PARTS == 1:
        w = tl.load(weight + column, owns_output, 0).to(tl.float32)
    tl.store(output + offset, (v * inv_rms) * w, owns_output)


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if batch == 0:
        return

    regime = "whole"
    if batch <= 64 and all(
        tensor.data_ptr() % 32 == 0
        for tensor in (hidden_states, residual, weight, output)
    ):
        regime = "small" if batch <= 40 else "medium"

    parts, warps, stages, block = _ROW_KNOBS[regime]
    _fused_row[(batch, parts)](
        hidden_states, residual, weight, output,
        WIDTH=width, PARTS=parts, BLOCK=block,
        num_warps=warps, num_stages=stages,
    )
