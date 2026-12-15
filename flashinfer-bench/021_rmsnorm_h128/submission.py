# SPDX-License-Identifier: Apache-2.0
# Gen 8B: Gluon tiered BF16 RMSNorm (H=128) combining 021_rmsnorm_h128 small/mid
# layout with 022_rmsnorm_h512-style 256-bit v8.u32 + FHFMA large-batch streaming.
# Adapted from RSI-Kernel-Tune 021_rmsnorm_h128 and 022_rmsnorm_h512 baselines.

import torch
import torch.nn.functional as F
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout


@gluon.jit(do_not_specialize=["batch"])
def _rmsnorm(
    X, W, Y, batch, ROWS: gl.constexpr, WARPS: gl.constexpr,
    VECTOR: gl.constexpr, FULL: gl.constexpr,
):
    LANES: gl.constexpr = 128 // VECTOR
    LAYOUT: gl.constexpr = BlockedLayout(
        [1, VECTOR], [32 // LANES, LANES], [WARPS, 1], [1, 0]
    )
    rows = gl.program_id(0) * ROWS + gl.arange(
        0, ROWS, layout=gl.constexpr(SliceLayout(1, LAYOUT))
    )
    cols = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, LAYOUT)))
    offsets = rows[:, None] * 128 + cols[None, :]
    w = gl.load(W + cols, eviction_policy="evict_last")
    if FULL:
        x = gl.load(X + offsets)
    else:
        x = gl.load(X + offsets, rows[:, None] < batch, 0)

    # Keep the distributed type after global loads on fbtriton 3.7.1.
    x = gl.permute(x, (0, 1)).to(gl.float32)
    w = gl.permute(w, (0,)).to(gl.float32)
    inv_rms = gl.rsqrt(gl.sum(x * x, 1) * (1.0 / 128) + 1e-6)
    result = (x * inv_rms[:, None] * w[None, :]).to(gl.bfloat16)
    if FULL:
        gl.store(Y + offsets, result)
    else:
        gl.store(Y + offsets, result, rows[:, None] < batch)


def _read_activation_ptx():
    words = ", ".join(f"${i}" for i in range(8))
    lines = [
        "{",
        ".reg .b16 h0, h1;",
        ".reg .f32 a, b;",
        f"ld.global.nc.L1::no_allocate.v8.u32 {{{words}}}, [$9];",
        "mov.f32 a, 0f00000000;",
        "mov.f32 b, 0f00000000;",
    ]
    for i in range(8):
        lines.extend([
            f"mov.b32 {{h0, h1}}, ${i};",
            "fma.rn.f32.bf16 a, h0, h0, a;",
            "fma.rn.f32.bf16 b, h1, h1, b;",
        ])
    lines.extend(["add.rn.f32 $8, a, b;", "}"])
    return "\n".join(lines)


def _store_ptx(cache_modifier, unmasked):
    words = ", ".join(f"out{i}" for i in range(8))
    lines = [
        "{",
        ".reg .b32 lo, hi, out<8>;",
        ".reg .b64 x, w, inv, y;",
        ".reg .f32 l, h;",
        "mov.b32 $0, 0;",
        "mov.b64 inv, {$17, $17};",
    ]
    if not unmasked:
        lines.insert(1, ".reg .pred valid;")
        lines.insert(6, "setp.ne.u32 valid, $19, 0;")
    for i in range(8):
        lines.extend([
            f"shl.b32 lo, ${i + 1}, 16;",
            f"and.b32 hi, ${i + 1}, 0xffff0000;",
            "mov.b64 x, {lo, hi};",
            f"shl.b32 lo, ${i + 9}, 16;",
            f"and.b32 hi, ${i + 9}, 0xffff0000;",
            "mov.b64 w, {lo, hi};",
            "mul.rn.f32x2 y, x, inv;",
            "mul.rn.f32x2 y, y, w;",
            "mov.b64 {l, h}, y;",
            f"cvt.rn.bf16x2.f32 out{i}, h, l;",
        ])
    prefix = "" if unmasked else "@valid "
    lines.extend([f"{prefix}st.global{cache_modifier}.v8.u32 [$18], {{{words}}};", "}"])
    return "\n".join(lines)


_READ_ACT = gl.constexpr(_read_activation_ptx())
_STORE_L2_M = gl.constexpr(_store_ptx("", False))
_STORE_L2_U = gl.constexpr(_store_ptx("", True))
_STORE_EF_M = gl.constexpr(_store_ptx(".L1::evict_first", False))
_STORE_EF_U = gl.constexpr(_store_ptx(".L1::evict_first", True))
_WORDS = gl.constexpr((gl.uint32,) * 8)
_ACT_TYPES = gl.constexpr((gl.uint32,) * 8 + (gl.float32,))
_LOAD_W_CONSTRAINTS = gl.constexpr("=r," * 8 + "l")
_ACT_CONSTRAINTS = gl.constexpr("=r," * 8 + "=f,l")
_STORE_CONSTRAINTS_M = gl.constexpr("=r," + "r," * 16 + "f,l,r")
_STORE_CONSTRAINTS_U = gl.constexpr("=r," + "r," * 16 + "f,l")


@gluon.jit
def _activation(pointer):
    return gl.inline_asm_elementwise(
        _READ_ACT, constraints=_ACT_CONSTRAINTS, args=[pointer],
        dtype=_ACT_TYPES, is_pure=True, pack=1,
    )


@gluon.jit
def _weight_v8(pointer):
    return gl.inline_asm_elementwise(
        "ld.global.nc.L1::evict_last.v8.u32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        constraints=_LOAD_W_CONSTRAINTS, args=[pointer],
        dtype=_WORDS, is_pure=True, pack=1,
    )


@gluon.jit
def _write_masked(x, w, inv, pointer, valid, STREAM_STORE: gl.constexpr):
    if STREAM_STORE:
        asm: gl.constexpr = _STORE_EF_M
    else:
        asm: gl.constexpr = _STORE_L2_M
    gl.inline_asm_elementwise(
        asm, constraints=_STORE_CONSTRAINTS_M,
        args=[
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7],
            w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
            inv, pointer, valid.to(gl.uint32),
        ],
        dtype=gl.uint32, is_pure=False, pack=1,
    )


@gluon.jit
def _write_unmasked(x, w, inv, pointer, STREAM_STORE: gl.constexpr):
    if STREAM_STORE:
        asm: gl.constexpr = _STORE_EF_U
    else:
        asm: gl.constexpr = _STORE_L2_U
    gl.inline_asm_elementwise(
        asm, constraints=_STORE_CONSTRAINTS_U,
        args=[
            x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7],
            w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
            inv, pointer,
        ],
        dtype=gl.uint32, is_pure=False, pack=1,
    )


@gluon.jit(do_not_specialize=["batch"])
def _packed(
    X, W, Y, batch, ROWS: gl.constexpr, WARPS: gl.constexpr,
    STREAM_STORE: gl.constexpr, UNMASKED: gl.constexpr,
):
    LAYOUT: gl.constexpr = BlockedLayout([1, 1], [4, 8], [WARPS, 1], [1, 0])
    rows = gl.program_id(0) * ROWS + gl.arange(
        0, ROWS, layout=gl.constexpr(SliceLayout(1, LAYOUT))
    )
    cols = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, LAYOUT))) * 16
    w = _weight_v8(W + cols)
    if UNMASKED:
        in_offsets = rows[:, None] * 128 + cols[None, :]
    else:
        in_offsets = gl.minimum(rows[:, None], batch - 1) * 128 + cols[None, :]
    a, b, c, d, e, f, g, h, lane_sums = _activation(X + in_offsets)
    inv = gl.rsqrt(gl.sum(lane_sums, axis=1) * (1.0 / 128) + 1.0e-6)
    out_offsets = rows[:, None] * 128 + cols[None, :]
    ww = (
        w[0][None, :], w[1][None, :], w[2][None, :], w[3][None, :],
        w[4][None, :], w[5][None, :], w[6][None, :], w[7][None, :],
    )
    if UNMASKED:
        _write_unmasked(
            (a, b, c, d, e, f, g, h), ww, inv[:, None], Y + out_offsets, STREAM_STORE
        )
    else:
        _write_masked(
            (a, b, c, d, e, f, g, h), ww, inv[:, None], Y + out_offsets,
            rows[:, None] < batch, STREAM_STORE,
        )


def run(hidden_states, weight, output):
    if hidden_states.numel() == 0:
        return
    if (
        hidden_states.ndim != 2
        or weight.ndim != 1
        or output.shape != hidden_states.shape
        or hidden_states.shape[1] != 128
        or weight.shape[0] != 128
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or not weight.is_cuda
        or not output.is_cuda
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
        or not output.is_contiguous()
    ):
        output.copy_(
            F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, 1e-6)
        )
        return

    batch = hidden_states.shape[0]
    if batch <= 512:
        rows, warps, vector = 4, 2, 16
        _rmsnorm[(triton.cdiv(batch, rows),)](
            hidden_states, weight, output, batch, rows, warps, vector,
            batch % rows == 0, num_warps=warps,
        )
        return
    if batch <= 4096:
        rows, warps, vector = 8, 2, 16
        _rmsnorm[(triton.cdiv(batch, rows),)](
            hidden_states, weight, output, batch, rows, warps, vector,
            batch % rows == 0, num_warps=warps,
        )
        return

    if (hidden_states.data_ptr() | weight.data_ptr() | output.data_ptr()) & 31:
        rows, warps, vector = 16, 4, 8
        _rmsnorm[(triton.cdiv(batch, rows),)](
            hidden_states, weight, output, batch, rows, warps, vector,
            batch % rows == 0, num_warps=warps,
        )
        return

    rows = 32
    _packed[(triton.cdiv(batch, rows),)](
        hidden_states, weight, output, batch, rows, 4,
        batch > 131072, batch % rows == 0, num_warps=4,
    )
