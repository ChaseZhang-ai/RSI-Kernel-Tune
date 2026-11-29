# SPDX-License-Identifier: Apache-2.0
# CTA replication follows the supplied seed, inspired by
# CompoundingKernel-Explorer, FlashInfer/001_fused_add_rmsnorm_h2048 (QianQu).
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl


# (replicas per row, warps, stages) for latency-oriented shapes.
_SLICED = {
    1: (32, 1, 1),
    6: (8, 1, 1),
    34: (4, 1, 1),
}
# (rows per CTA, columns per warp stripe, warps, stages) for streaming.
_STREAM = {
    12383: (4, 256, 4, 1),
    16254: (4, 256, 4, 1),
}
_ROW_WARPS, _ROW_STAGES = 4, 1


@triton.jit
def _sliced_lane_term(x, WIDTH: tl.constexpr, VEC: tl.constexpr, TERM: tl.constexpr):
    STRIPE: tl.constexpr = 32 * VEC
    STRIPE_BITS: tl.constexpr = (WIDTH // STRIPE).bit_length() - 1
    stripe = x
    # Select the stripe, then pick the element within each lane's vector.
    for bit in tl.static_range(STRIPE_BITS):
        left, right = tl.split(stripe.reshape(2, WIDTH >> (bit + 1)).trans())
        if ((TERM // VEC) >> (STRIPE_BITS - 1 - bit)) & 1:
            stripe = right
        else:
            stripe = left
    for bit in tl.static_range(VEC.bit_length() - 1):
        even, odd = tl.split(stripe.reshape(STRIPE >> (bit + 1), 2))
        if (TERM >> bit) & 1:
            stripe = odd
        else:
            stripe = even
    return stripe


@triton.jit
def _sliced_square_sum(x, WIDTH: tl.constexpr, VEC: tl.constexpr):
    a0 = tl.full((32,), 0, tl.float32)
    a1 = tl.full((32,), 0, tl.float32)
    a2 = tl.full((32,), 0, tl.float32)
    a3 = tl.full((32,), 0, tl.float32)
    for term in tl.static_range(0, WIDTH // 32, 4):
        x0 = _sliced_lane_term(x, WIDTH, VEC, term)
        x1 = _sliced_lane_term(x, WIDTH, VEC, term + 1)
        a0 = tl.fma(x0, x0, a0)
        a1 = tl.fma(x1, x1, a1)
        x2 = _sliced_lane_term(x, WIDTH, VEC, term + 2)
        x3 = _sliced_lane_term(x, WIDTH, VEC, term + 3)
        a2 = tl.fma(x2, x2, a2)
        a3 = tl.fma(x3, x3, a3)
    return tl.sum((a0 + a1) + (a2 + a3), 0)


@triton.jit
def _sliced_row(H, R, W, Y, WIDTH: tl.constexpr, SLICE: tl.constexpr, VEC: tl.constexpr = 0):
    part = tl.program_id(0)
    row = tl.program_id(1)
    logical = tl.arange(0, WIDTH)
    # Move the output slice to the first positions in the register tile.
    col = ((logical // SLICE) ^ part) * SLICE + logical % SLICE
    col = tl.max_contiguous(tl.multiple_of(col, SLICE), SLICE)
    base = row * WIDTH
    h = tl.load(H + base + col).to(tl.float32)
    r = tl.load(R + base + col).to(tl.float32)
    x = h + r

    # Take whole warp stripes before masking a slice narrower than a stripe.
    TILE: tl.constexpr = max(256, SLICE)
    lane = tl.arange(0, TILE)
    out_col = part * SLICE + lane
    w = tl.load(W + out_col, lane < SLICE, other=0).to(tl.float32)
    if VEC:
        square_sum = _sliced_square_sum(x, WIDTH, VEC)
    else:
        square_sum = tl.sum(x * x, 0)
    inv = tl.rsqrt(square_sum * (1.0 / WIDTH) + 1.0e-6)
    out_x = x
    for step in tl.static_range(0, (WIDTH // TILE).bit_length() - 1):
        out_x, _ = tl.split(out_x.reshape(2, WIDTH >> (step + 1)).trans())
    tl.store(Y + base + out_col, (out_x * inv) * w, lane < SLICE)


@triton.jit
def _stream_rows(H, R, W, Y, N_ROWS, WIDTH: tl.constexpr, ROWS: tl.constexpr,
                 STRIPE: tl.constexpr):
    # Each warp owns the same column stripe in every fragment of its row.
    stripe_col = tl.arange(0, ROWS * STRIPE)
    row = tl.program_id(0) * ROWS + stripe_col // STRIPE
    fragment = tl.arange(0, WIDTH // STRIPE)
    col = fragment[:, None] * STRIPE + (stripe_col % STRIPE)[None, :]
    offset = row[None, :] * WIDTH + col
    valid = row[None, :] < N_ROWS

    h = tl.load(H + offset, valid, other=0, cache_modifier=".cg").to(tl.float32)
    r = tl.load(R + offset, valid, other=0, cache_modifier=".cg").to(tl.float32)
    x = h + r
    w = tl.load(W + col, eviction_policy="evict_last").to(tl.float32)

    stripe_sum = tl.sum(x * x, 0).reshape(ROWS, STRIPE)
    row_sum = tl.sum(stripe_sum, 1)
    inv = tl.rsqrt(row_sum * (1.0 / WIDTH) + 1.0e-6)
    scale = tl.broadcast_to(inv[:, None], (ROWS, STRIPE)).reshape(ROWS * STRIPE)
    tl.store(Y + offset, (x * scale[None, :]) * w, valid, cache_modifier=".cs")


@triton.jit
def _strided_row(
    H, R, W, Y,
    H_ROW: tl.constexpr, H_COL: tl.constexpr,
    R_ROW: tl.constexpr, R_COL: tl.constexpr,
    W_COL: tl.constexpr, Y_ROW: tl.constexpr, Y_COL: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    h = tl.load(H + row * H_ROW + col * H_COL).to(tl.float32)
    r = tl.load(R + row * R_ROW + col * R_COL).to(tl.float32)
    w = tl.load(W + col * W_COL).to(tl.float32)
    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / WIDTH) + 1.0e-6)
    tl.store(Y + row * Y_ROW + col * Y_COL, (x * inv) * w)


@lru_cache(maxsize=None)
def _sm_budget(device, override):
    count = getattr(torch.cuda.get_device_properties(device), "multi_processor_count", 1)
    return min(count, max(1, int(override))) if override else count


def run(hidden_states, residual, weight, output):
    batch, width = hidden_states.shape
    if not batch:
        return

    sliced = _SLICED.get(batch)
    stream = _STREAM.get(batch)
    if ((sliced or stream) and hidden_states.is_contiguous() and residual.is_contiguous()
            and weight.is_contiguous() and output.is_contiguous()):
        if sliced:
            replicas, warps, stages = sliced
            sms = _sm_budget(output.device, os.getenv("FK_TARGET_SMS"))
            replicas = min(replicas, 1 << (max(1, sms // batch).bit_length() - 1))
            h_offset = hidden_states.data_ptr() & 15
            r_offset = residual.data_ptr() & 15
            w_offset = weight.data_ptr() & 15
            y_offset = output.data_ptr() & 15
            if not (h_offset | r_offset | w_offset | y_offset):
                vec = 8
            elif h_offset and r_offset and w_offset and y_offset:
                vec = 1
            else:
                # Mixed alignment can require a different compiler lane layout.
                vec = 0
            _sliced_row[(replicas, batch)](
                hidden_states, residual, weight, output, WIDTH=width,
                SLICE=width // replicas, VEC=vec, num_warps=warps, num_stages=stages,
                enable_fp_fusion=False,
            )
            return

        # The stripe-to-warp mapping relies on 16-byte vector accesses.
        if not ((hidden_states.data_ptr() | residual.data_ptr()
                 | weight.data_ptr() | output.data_ptr()) & 15):
            rows, stripe, warps, stages = stream
            _stream_rows[(triton.cdiv(batch, rows),)](
                hidden_states, residual, weight, output, batch,
                WIDTH=width, ROWS=rows, STRIPE=stripe,
                num_warps=warps, num_stages=stages, enable_fp_fusion=False,
            )
            return

    _strided_row[(batch,)](
        hidden_states, residual, weight, output,
        *hidden_states.stride(), *residual.stride(), weight.stride(0), *output.stride(),
        WIDTH=width, num_warps=_ROW_WARPS, num_stages=_ROW_STAGES,
        enable_fp_fusion=False,
    )
