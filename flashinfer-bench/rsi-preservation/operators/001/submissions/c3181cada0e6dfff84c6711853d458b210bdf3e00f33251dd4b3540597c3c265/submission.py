# SPDX-License-Identifier: Apache-2.0
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl


# Each entry contains the maximum output stripes per row, warps, and stages.
_SMALL_KNOBS = {
    1: (16, 4, 1),
    6: (8, 4, 1),
    34: (4, 4, 1),
    64: (2, 4, 1),
    79: (1, 4, 1),
}
_DEFAULT_SMALL_KNOBS = (1, 4, 1)
# The streaming tile shares the weights across two adjacent rows.
_STREAM_KNOBS = (2, 4, 1)


@lru_cache(maxsize=None)
def _target_sms(device, override):
    available = torch.cuda.get_device_properties(device).multi_processor_count
    return min(available, max(1, int(override))) if override else available


@triton.jit
def _striped_row(
    H, R, W, Y,
    HS0: tl.constexpr, HS1: tl.constexpr,
    RS0: tl.constexpr, RS1: tl.constexpr,
    WS: tl.constexpr,
    YS0: tl.constexpr, YS1: tl.constexpr,
    PARTS: tl.constexpr,
):
    pid = tl.program_id(0)
    row = (pid // PARTS).to(tl.int64)
    index = tl.arange(0, 2048)
    width: tl.constexpr = 2048 // PARTS
    # Move the selected stripe to the front so the store can reuse the
    # reduction inputs. Keep the offsets inside each stripe consecutive.
    col = ((index // width) ^ (pid % PARTS)) * width + index % width
    selected = index < width

    h = tl.load(H + row * HS0 + col * HS1).to(tl.float32)
    r = tl.load(R + row * RS0 + col * RS1).to(tl.float32)
    w = tl.load(W + col * WS, selected, other=0).to(tl.float32)
    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 2048) + 1.0e-6)
    tl.store(Y + row * YS0 + col * YS1, (x * inv) * w, selected)


@triton.jit
def _sum_bf16_pair(h, r):
    # Each memory word holds two BF16 values. Widen both before adding.
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 h0, h1, r0, r1;
            .reg .b64 hp, rp;
            .reg .f32 lo, hi, lo2;
            shl.b32 h0, $2, 16;
            and.b32 h1, $2, 0xffff0000;
            shl.b32 r0, $3, 16;
            and.b32 r1, $3, 0xffff0000;
            mov.b64 hp, {h0, h1};
            mov.b64 rp, {r0, r1};
            add.rn.f32x2 $0, hp, rp;
            mov.b64 {lo, hi}, $0;
            mul.rn.f32 lo2, lo, lo;
            fma.rn.f32 $1, hi, hi, lo2;
        }""",
        constraints="=l,=f,r,r",
        args=[h, r],
        dtype=(tl.uint64, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _normalize_bf16_pair(x, inv, w):
    return tl.inline_asm_elementwise(
        """{
            .reg .b32 w0, w1;
            .reg .b64 wp, scale, normalized;
            .reg .f32 lo, hi;
            shl.b32 w0, $3, 16;
            and.b32 w1, $3, 0xffff0000;
            mov.b64 wp, {w0, w1};
            mov.b64 scale, {$2, $2};
            mul.rn.f32x2 normalized, $1, scale;
            mul.rn.f32x2 normalized, normalized, wp;
            mov.b64 {lo, hi}, normalized;
            cvt.rn.bf16x2.f32 $0, hi, lo;
        }""",
        constraints="=r,l,r,r",
        args=[x, inv.to(tl.uint32, bitcast=True), w],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _stream_rows(
    H, R, W, Y, batch,
    HS: tl.constexpr, RS: tl.constexpr, YS: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pairs = tl.arange(0, 1024)
    valid = rows[:, None] < batch
    h = tl.load(
        H.to(tl.pointer_type(tl.uint32)) + rows[:, None] * HS + pairs[None, :],
        valid, other=0, cache_modifier=".cg",
    )
    r = tl.load(
        R.to(tl.pointer_type(tl.uint32)) + rows[:, None] * RS + pairs[None, :],
        valid, other=0, cache_modifier=".cg",
    )
    w = tl.load(W.to(tl.pointer_type(tl.uint32)) + pairs)
    x, square_sum = _sum_bf16_pair(h, r)
    inv = tl.rsqrt(tl.sum(square_sum, 1) * (1.0 / 2048) + 1.0e-6)
    y = _normalize_bf16_pair(x, inv[:, None], w[None, :])
    tl.store(
        Y.to(tl.pointer_type(tl.uint32)) + rows[:, None] * YS + pairs[None, :],
        y, valid,
    )


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if batch == 0:
        return

    hs0, hs1 = hidden_states.stride()
    rs0, rs1 = residual.stride()
    ys0, ys1 = output.stride()
    ws = weight.stride(0)
    if (
        batch >= 256
        and hs1 == rs1 == ys1 == ws == 1
        and (hs0 | rs0 | ys0) % 2 == 0
        and (hidden_states.data_ptr() | residual.data_ptr()
             | weight.data_ptr() | output.data_ptr()) % 4 == 0
    ):
        rows, warps, stages = _STREAM_KNOBS
        _stream_rows[(triton.cdiv(batch, rows),)](
            hidden_states, residual, weight, output, batch,
            hs0 // 2, rs0 // 2, ys0 // 2, rows,
            num_warps=warps, num_stages=stages,
        )
        return

    parts, warps, stages = _SMALL_KNOBS.get(batch, _DEFAULT_SMALL_KNOBS)
    if parts > 1:
        target_sms = _target_sms(output.device, os.environ.get("FK_TARGET_SMS"))
        while parts > 1 and parts * batch > target_sms:
            parts //= 2
    _striped_row[(batch * parts,)](
        hidden_states, residual, weight, output,
        hs0, hs1, rs0, rs1, ws, ys0, ys1, parts,
        num_warps=warps, num_stages=stages, enable_fp_fusion=False,
    )
