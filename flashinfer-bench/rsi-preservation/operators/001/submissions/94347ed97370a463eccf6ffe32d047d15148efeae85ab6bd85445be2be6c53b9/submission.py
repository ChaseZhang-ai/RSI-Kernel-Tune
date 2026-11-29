# SPDX-License-Identifier: Apache-2.0
# The 32-byte accesses and packed FP32 arithmetic are adapted from the
# Apache-2.0 campaign seed, prior/submission.py.
# The seed's memory and replication strategies credit CompoundingKernel-Explorer
# for FlashInfer/001_fused_add_rmsnorm_h2048 (QianQu).
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl


_HIDDEN = 2048
# Batch shape -> (rows per CTA, maximum CTA replicas per row, warps, stages).
_LAUNCH = {
    1: (1, 16, 4, 1),
    6: (1, 8, 4, 1),
    34: (1, 4, 4, 1),
    64: (1, 2, 4, 1),
    79: (1, 2, 4, 1),
}
_SMALL = (1, 2, 4, 1)
_STREAMING = (2, 1, 4, 1)
_STRIDED = (4, 1)


@triton.jit
def _load_inputs(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.L1::no_allocate.L2::128B.v8.u32 "
        "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        [ptr], (tl.uint32,) * 8, is_pure=True, pack=1,
    )


@triton.jit
def _load_weights(ptr, active, MASKED: tl.constexpr):
    if MASKED:
        return tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.u32 p, $9, 0;"
            " @p ld.global.nc.L1::evict_last.v8.u32 "
            "{$0,$1,$2,$3,$4,$5,$6,$7}, [$8]; }",
            "=r,=r,=r,=r,=r,=r,=r,=r,l,r",
            [ptr, active.to(tl.uint32)], (tl.uint32,) * 8, is_pure=True, pack=1,
        )
    return tl.inline_asm_elementwise(
        "ld.global.nc.L1::evict_last.v8.u32 {$0,$1,$2,$3,$4,$5,$6,$7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        [ptr], (tl.uint32,) * 8, is_pure=True, pack=1,
    )


@triton.jit
def _bf16_add(hidden, residual):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 h0,h1; .reg .b32 lo,hi;"
        " mov.b32 {h0,h1}, $1;"
        " shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000;"
        " add.rn.f32.bf16 lo, h0, lo; add.rn.f32.bf16 hi, h1, hi;"
        " mov.b64 $0, {lo,hi}; }",
        "=l,r,r", [hidden, residual], tl.uint64, is_pure=True, pack=1,
    )


@triton.jit
def _square_accumulate(pair, acc):
    return tl.inline_asm_elementwise(
        "fma.rn.f32x2 $0, $1, $1, $2;",
        "=l,l,l", [pair, acc], tl.uint64, is_pure=True, pack=1,
    )


@triton.jit
def _read_row(H, R, offset):
    hidden = _load_inputs(H + offset)
    residual = _load_inputs(R + offset)
    values = ()
    even = tl.full((), 0, tl.uint64)
    odd = tl.full((), 0, tl.uint64)
    for i in tl.static_range(0, 8, 2):
        x0 = _bf16_add(hidden[i], residual[i])
        x1 = _bf16_add(hidden[i + 1], residual[i + 1])
        even = _square_accumulate(x0, even)
        odd = _square_accumulate(x1, odd)
        values += (x0, x1)

    squares = tl.inline_asm_elementwise(
        "{ .reg .b64 sum; .reg .f32 lo,hi;"
        " add.rn.f32x2 sum, $1, $2; mov.b64 {lo,hi}, sum;"
        " add.rn.f32 $0, lo, hi; }",
        "=f,l,l", [even, odd], tl.float32, is_pure=True, pack=1,
    )
    return values, squares


@triton.jit
def _sum_two_rows(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@triton.jit
def _write_row(ptr, values, weight, inv, active):
    packed = ()
    for i in tl.static_range(8):
        normalized = tl.inline_asm_elementwise(
            "{ .reg .b32 w0,w1; .reg .b64 scale,w,y; .reg .f32 lo,hi;"
            " shl.b32 w0, $2, 16; and.b32 w1, $2, 0xffff0000;"
            " mov.b64 w, {w0,w1}; mov.b64 scale, {$3,$3};"
            " mul.rn.f32x2 y, $1, scale; mul.rn.f32x2 y, y, w;"
            " mov.b64 {lo,hi}, y; cvt.rn.bf16x2.f32 $0, hi, lo; }",
            "=r,l,r,f",
            [values[i], weight[i], inv], tl.uint32, is_pure=True, pack=1,
        )
        packed += (normalized,)

    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $10, 0;"
        " @p st.global.L1::no_allocate.v8.u32 [$1],"
        " {$2,$3,$4,$5,$6,$7,$8,$9}; mov.u32 $0, 0; }",
        "=r,l,r,r,r,r,r,r,r,r,r",
        (ptr,) + packed + (active.to(tl.uint32),), tl.uint32, is_pure=False, pack=1,
    )


@triton.jit
def _wide_rms(
    H, R, W, Y, batch,
    ROWS: tl.constexpr, PARTS: tl.constexpr, WIDTH: tl.constexpr,
):
    pid = tl.program_id(0)
    lane = tl.arange(0, WIDTH // 16)
    span: tl.constexpr = WIDTH // (16 * PARTS)
    row = (pid // PARTS) * ROWS
    # Each replica reads the whole row and moves its write slice to the first lanes.
    col = (lane ^ ((pid % PARTS) * span)) * 16
    offset = row.to(tl.int64) * WIDTH + col
    active = lane < span
    weight = _load_weights(W + col, active, MASKED=PARTS > 1)
    x0, stat0 = _read_row(H, R, offset)

    if ROWS == 2:
        next_row = tl.minimum(row + 1, batch - 1)
        next_offset = next_row.to(tl.int64) * WIDTH + col
        x1, stat1 = _read_row(H, R, next_offset)
        total0, total1 = tl.reduce((stat0, stat1), 0, _sum_two_rows)
        inv1 = tl.rsqrt(total1 * (1.0 / WIDTH) + 1.0e-6)
        _write_row(Y + next_offset, x1, weight, inv1, active & (row + 1 < batch))
    else:
        total0 = tl.sum(stat0, axis=0)

    inv0 = tl.rsqrt(total0 * (1.0 / WIDTH) + 1.0e-6)
    _write_row(Y + offset, x0, weight, inv0, active)


# Use a uniform scalar layout for mixed alignment so only row partials cross warps.
@triton.jit(do_not_specialize_on_alignment=("H", "R", "W", "Y"))
def _strided_rms(
    H, R, W, Y, h_row, h_col, r_row, r_col, w_col, y_row, y_col,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    h = tl.load(H + row * h_row + col * h_col).to(tl.float32)
    r = tl.load(R + row * r_row + col * r_col).to(tl.float32)
    weight = tl.load(W + col * w_col).to(tl.float32)
    x = h + r
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    tl.store(Y + row * y_row + col * y_col, (x * inv) * weight)


@lru_cache(maxsize=None)
def _device_sms(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


def run(hidden_states, residual, weight, output):
    batch = hidden_states.shape[0]
    if not batch:
        return

    inputs = (hidden_states, residual, weight, output)
    if any(not t.is_contiguous() or t.data_ptr() % 32 for t in inputs):
        warps, stages = _STRIDED
        _strided_rms[(batch,)](
            *inputs, *hidden_states.stride(), *residual.stride(), weight.stride(0),
            *output.stride(), WIDTH=_HIDDEN, num_warps=warps, num_stages=stages,
        )
        return

    rows, parts, warps, stages = _LAUNCH.get(batch, _SMALL if batch < 80 else _STREAMING)
    if parts > 1:
        sms = _device_sms(output.device)
        cap = min(sms, int(os.environ.get("FK_TARGET_SMS") or sms))
        limit = max(1, cap // batch)
        parts = min(parts, 1 << (limit.bit_length() - 1))

    _wide_rms[(triton.cdiv(batch, rows) * parts,)](
        *inputs, batch, ROWS=rows, PARTS=parts, WIDTH=_HIDDEN,
        num_warps=warps, num_stages=stages,
    )
