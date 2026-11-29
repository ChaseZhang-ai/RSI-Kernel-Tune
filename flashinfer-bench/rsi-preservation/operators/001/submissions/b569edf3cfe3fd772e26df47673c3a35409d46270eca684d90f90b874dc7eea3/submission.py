# SPDX-License-Identifier: Apache-2.0
# Packed FP32 normalization and replicated small rows build on the campaign
# seed (B200 submission 106232).
from functools import lru_cache
from os import getenv

import torch
import triton
import triton.language as tl


# (warps, stages, maximum log2 output stripes) by batch-size bucket.
_PACKED_KNOBS = {
    "tiny": (8, 1, 3),
    "small": (4, 1, 2),
    "medium": (4, 1, 1),
    "stream": (4, 1, 0),
}
_STRIDED_KNOBS = (4, 1)


@triton.jit
def _add_and_square_pair(hidden, residual):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b16 h_lo, h_hi;
            .reg .b32 r_lo, r_hi;
            .reg .f32 x_lo, x_hi, square_lo;
            mov.b32 {h_lo, h_hi}, $2;
            shl.b32 r_lo, $3, 16;
            and.b32 r_hi, $3, 0xffff0000;
            add.rn.f32.bf16 x_lo, h_lo, r_lo;
            add.rn.f32.bf16 x_hi, h_hi, r_hi;
            mul.rn.f32 square_lo, x_lo, x_lo;
            fma.rn.f32 $1, x_hi, x_hi, square_lo;
            mov.b64 $0, {x_lo, x_hi};
        }
        """,
        "=l,=f,r,r",
        [hidden, residual],
        dtype=(tl.uint64, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _normalize_pair(values, inv, weight):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 w_lo, w_hi, y_lo, y_hi;
            .reg .b64 w, scale, normalized;
            shl.b32 w_lo, $3, 16;
            and.b32 w_hi, $3, 0xffff0000;
            mov.b64 w, {w_lo, w_hi};
            mov.b64 scale, {$2, $2};
            mul.rn.f32x2 normalized, $1, scale;
            mul.rn.f32x2 normalized, normalized, w;
            mov.b64 {y_lo, y_hi}, normalized;
            cvt.rn.bf16x2.f32 $0, y_hi, y_lo;
        }
        """,
        "=r,l,f,r",
        [values, inv, weight],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _packed_rows(H, R, W, Y, LOG_STRIPES: tl.constexpr, STREAM: tl.constexpr):
    PAIRS: tl.constexpr = 1024
    STRIPE: tl.constexpr = PAIRS >> LOG_STRIPES
    row = tl.program_id(0).to(tl.int64)
    pair = tl.arange(0, PAIRS)

    hidden = H.to(tl.pointer_type(tl.uint32)) + row * PAIRS
    residual = R.to(tl.pointer_type(tl.uint32)) + row * PAIRS
    weight = W.to(tl.pointer_type(tl.uint32))
    output = Y.to(tl.pointer_type(tl.uint32)) + row * PAIRS

    if STREAM:
        h = tl.load(hidden + pair, cache_modifier=".cg")
        r = tl.load(residual + pair, cache_modifier=".cg")
    else:
        h = tl.load(hidden + pair)
        r = tl.load(residual + pair)

    if LOG_STRIPES:
        # Issue the output stripe loads before the reduction. Each replicated
        # CTA retains only its stripe's values across the warp exchange.
        stripe_pair = tl.program_id(1) * STRIPE + tl.arange(0, STRIPE)
        own_h = tl.load(hidden + stripe_pair)
        own_r = tl.load(residual + stripe_pair)
    else:
        stripe_pair = pair
    w = tl.load(weight + stripe_pair, eviction_policy="evict_last")
    values, squares = _add_and_square_pair(h, r)
    if LOG_STRIPES:
        values, _ = _add_and_square_pair(own_h, own_r)
    inv = tl.rsqrt(tl.sum(squares, axis=0) * (1.0 / 2048) + 1.0e-6)

    result = _normalize_pair(values, inv, w)
    if STREAM:
        tl.store(output + stripe_pair, result, cache_modifier=".cs")
    else:
        tl.store(output + stripe_pair, result)


@triton.jit
def _strided_row(
    H, R, W, Y,
    H_ROW: tl.constexpr, H_COL: tl.constexpr,
    R_ROW: tl.constexpr, R_COL: tl.constexpr,
    W_COL: tl.constexpr, Y_ROW: tl.constexpr, Y_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 2048)
    h = tl.load(H + row * H_ROW + col * H_COL).to(tl.float32)
    r = tl.load(R + row * R_ROW + col * R_COL).to(tl.float32)
    w = tl.load(W + col * W_COL).to(tl.float32)
    values = h + r
    inv = tl.rsqrt(tl.sum(values * values, axis=0) * (1.0 / 2048) + 1.0e-6)
    tl.store(Y + row * Y_ROW + col * Y_COL, (values * inv) * w)


@lru_cache(maxsize=None)
def _target_sms(device, override):
    actual = torch.cuda.get_device_properties(device).multi_processor_count
    return min(actual, max(1, int(override))) if override else actual


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    if not all(
        tensor.is_contiguous() and tensor.data_ptr() % 4 == 0
        for tensor in (hidden_states, residual, weight, output)
    ):
        warps, stages = _STRIDED_KNOBS
        _strided_row[(batch,)](
            hidden_states, residual, weight, output,
            *hidden_states.stride(), *residual.stride(), weight.stride(0), *output.stride(),
            num_warps=warps, num_stages=stages,
        )
        return

    if batch <= 8:
        bucket = "tiny"
    elif batch <= 48:
        bucket = "small"
    elif batch <= 128:
        bucket = "medium"
    else:
        bucket = "stream"

    warps, stages, log_stripes = _PACKED_KNOBS[bucket]
    if log_stripes:
        sms = _target_sms(output.device, getenv("FK_TARGET_SMS"))
        max_stripes = max(1, sms // batch)
        log_stripes = min(log_stripes, max_stripes.bit_length() - 1)

    _packed_rows[(batch, 1 << log_stripes)](
        hidden_states, residual, weight, output,
        LOG_STRIPES=log_stripes, STREAM=bucket == "stream",
        num_warps=warps, num_stages=stages,
    )
