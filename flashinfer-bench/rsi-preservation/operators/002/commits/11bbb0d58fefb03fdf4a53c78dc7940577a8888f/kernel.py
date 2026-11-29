# SPDX-License-Identifier: Apache-2.0
# Packed FP32 operations and rotated slice ownership adapted from the supplied
# Apache-2.0 seed in prior/submission.py.

import torch
import triton
import triton.language as tl


# Inclusive batch limit, CTAs per row, warps per CTA, pipeline stages.
_ALIGNED_CONFIGS = (
    (16, 4, 8, 1),
    (170, 2, 8, 1),
    (float("inf"), 1, 4, 1),
)
_STRIDED_CONFIG = {"num_warps": 4, "num_stages": 1}
_HIDDEN = 4096


@triton.jit
def _add_and_square(h, r):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b16 h0, h1;
            .reg .b32 r0, r1;
            .reg .f32 x0, x1, s0, s1;
            .reg .b64 xx, ss;
            mov.b32 {h0, h1}, $2;
            shl.b32 r0, $3, 16;
            and.b32 r1, $3, 0xffff0000;
            add.rn.f32.bf16 x0, h0, r0;
            add.rn.f32.bf16 x1, h1, r1;
            mov.b64 xx, {x0, x1};
            mul.rn.f32x2 ss, xx, xx;
            mov.b64 {s0, s1}, ss;
            mov.b64 $0, {x0, x1};
            add.rn.f32 $1, s0, s1;
        }
        """,
        constraints="=l,=f,r,r",
        args=[h, r],
        dtype=(tl.uint64, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _normalize_pair(x, weight, scale):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 w0, w1;
            .reg .b64 ww, scale, y;
            .reg .f32 y0, y1;
            shl.b32 w0, $2, 16;
            and.b32 w1, $2, 0xffff0000;
            mov.b64 ww, {w0, w1};
            mov.b64 scale, {$3, $3};
            mul.rn.f32x2 y, $1, scale;
            mul.rn.f32x2 y, y, ww;
            mov.b64 {y0, y1}, y;
            cvt.rn.bf16x2.f32 $0, y1, y0;
        }
        """,
        constraints="=r,l,r,f",
        args=[x, weight, scale],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _aligned_rows(H, R, W, O, HIDDEN: tl.constexpr, PARTS: tl.constexpr):
    pairs_per_row: tl.constexpr = HIDDEN // 2
    pairs_per_slice: tl.constexpr = pairs_per_row // PARTS
    cta = tl.program_id(0)
    part = cta % PARTS
    row_offset = (cta // PARTS) * pairs_per_row
    local_pair = tl.arange(0, pairs_per_slice)
    owned_pair = part * pairs_per_slice + local_pair

    h_row = H.to(tl.pointer_type(tl.uint32)) + row_offset
    r_row = R.to(tl.pointer_type(tl.uint32)) + row_offset
    weight = tl.load(W.to(tl.pointer_type(tl.uint32)) + owned_pair,
                     eviction_policy="evict_last")

    if PARTS == 1:
        h = tl.load(h_row + owned_pair, cache_modifier=".cg")
        r = tl.load(r_row + owned_pair, cache_modifier=".cg")
    else:
        h = tl.load(h_row + owned_pair, eviction_policy="evict_last")
        r = tl.load(r_row + owned_pair, eviction_policy="evict_last")
    x, squares = _add_and_square(h, r)

    # Revisit the remaining slices for the statistic. Only the owned pair
    # values stay live through the CTA reduction.
    for relative_part in tl.static_range(1, PARTS):
        other_pair = (part ^ relative_part) * pairs_per_slice + local_pair
        other_h = tl.load(h_row + other_pair, eviction_policy="evict_last")
        other_r = tl.load(r_row + other_pair, eviction_policy="evict_last")
        _, other_squares = _add_and_square(other_h, other_r)
        squares += other_squares

    scale = tl.rsqrt(tl.sum(squares, 0) * (1.0 / HIDDEN) + 1.0e-5)
    y = _normalize_pair(x, weight, scale)
    tl.store(O.to(tl.pointer_type(tl.uint32)) + row_offset + owned_pair, y)


@triton.jit
def _strided_row(H, R, W, O, HS0: tl.constexpr, HS1: tl.constexpr,
                 RS0: tl.constexpr, RS1: tl.constexpr, WS: tl.constexpr,
                 OS0: tl.constexpr, OS1: tl.constexpr, HIDDEN: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, HIDDEN)
    h = tl.load(H + row * HS0 + col * HS1).to(tl.float32)
    r = tl.load(R + row * RS0 + col * RS1).to(tl.float32)
    w = tl.load(W + col * WS).to(tl.float32)
    x = h + r
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / HIDDEN) + 1.0e-5)
    tl.store(O + row * OS0 + col * OS1, ((x * scale) * w).to(tl.bfloat16))


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    tensors = (hidden_states, residual, weight, output)
    with torch.cuda.device(output.device):
        if any(not tensor.is_contiguous() or tensor.data_ptr() % 32 for tensor in tensors):
            _strided_row[(batch,)](
                *tensors, *hidden_states.stride(), *residual.stride(), *weight.stride(),
                *output.stride(), _HIDDEN, **_STRIDED_CONFIG,
            )
            return

        for limit, parts, warps, stages in _ALIGNED_CONFIGS:
            if batch <= limit:
                _aligned_rows[(batch * parts,)](
                    *tensors, _HIDDEN, parts, num_warps=warps, num_stages=stages,
                )
                return
