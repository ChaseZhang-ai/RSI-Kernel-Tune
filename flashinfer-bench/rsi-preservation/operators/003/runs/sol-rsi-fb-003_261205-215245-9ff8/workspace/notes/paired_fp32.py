"""Probe adjacent BF16 lanes through two FP32 square accumulators and packed output."""

from collections import Counter
import math
import re
from shutil import which

import torch
import triton
import triton.language as tl


@triton.jit
def _lanes(word):
    lo = (word << 16).to(tl.float32, bitcast=True)
    hi = (word & 0xFFFF0000).to(tl.float32, bitcast=True)
    return lo, hi


@triton.jit
def _add_packed(left, right):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 ll, lh, rl, rh;
            .reg .b64 l, r;
            shl.b32 ll, $1, 16;
            and.b32 lh, $1, 0xffff0000;
            shl.b32 rl, $2, 16;
            and.b32 rh, $2, 0xffff0000;
            mov.b64 l, {ll, lh};
            mov.b64 r, {rl, rh};
            add.rn.f32x2 $0, l, r;
        }
        """,
        constraints="=l,r,r", args=[left, right], dtype=tl.uint64,
        is_pure=True, pack=1,
    )


@triton.jit
def _square_add_packed(value, accum):
    return tl.inline_asm_elementwise(
        "fma.rn.f32x2 $0, $1, $1, $2;",
        constraints="=l,l,l", args=[value, accum], dtype=tl.uint64,
        is_pure=True, pack=1,
    )


@triton.jit
def _fold_packed(even, odd):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b64 sum;
            .reg .f32 lo, hi;
            add.rn.f32x2 sum, $1, $2;
            mov.b64 {lo, hi}, sum;
            add.rn.f32 $0, lo, hi;
        }
        """,
        constraints="=f,l,l", args=[even, odd], dtype=tl.float32,
        is_pure=True, pack=1,
    )


@triton.jit
def _epilogue_packed(value, scale, weight):
    return tl.inline_asm_elementwise(
        """
        {
            .reg .b32 wl, wh;
            .reg .b64 a, w, result;
            .reg .f32 lo, hi;
            shl.b32 wl, $3, 16;
            and.b32 wh, $3, 0xffff0000;
            mov.b64 a, {$2, $2};
            mov.b64 w, {wl, wh};
            mul.rn.f32x2 result, $1, a;
            mul.rn.f32x2 result, result, w;
            mov.b64 {lo, hi}, result;
            cvt.rn.bf16x2.f32 $0, hi, lo;
        }
        """,
        constraints="=r,l,f,r", args=[value, scale, weight], dtype=tl.uint32,
        is_pure=True, pack=1,
    )


@triton.jit
def _pair_contract(hidden, residual, weight, output, GROUPS: tl.constexpr, INLINE: tl.constexpr):
    group = tl.arange(0, 256)
    valid = group < GROUPS
    words = group * 4
    if INLINE:
        even = tl.full((256,), 0, tl.uint64)
        odd = tl.full((256,), 0, tl.uint64)
        values = ()
        for step in tl.static_range(2):
            offset = words + 2 * step
            a = _add_packed(tl.load(hidden + offset, valid, other=0),
                            tl.load(residual + offset, valid, other=0))
            b = _add_packed(tl.load(hidden + offset + 1, valid, other=0),
                            tl.load(residual + offset + 1, valid, other=0))
            even = _square_add_packed(a, even)
            odd = _square_add_packed(b, odd)
            values += (a, b)
        scale = tl.rsqrt(_fold_packed(even, odd) * 0.125 + 1.0e-6)
        for pair in tl.static_range(4):
            w = tl.load(weight + words + pair, valid, other=0)
            tl.store(output + words + pair, _epilogue_packed(values[pair], scale, w), valid)
    else:
        zero = tl.full((256,), 0, tl.float32)
        even_lo, even_hi = zero, zero
        odd_lo, odd_hi = zero, zero
        values = ()
        for step in tl.static_range(2):
            offset = words + 2 * step
            h0, h1 = _lanes(tl.load(hidden + offset, valid, other=0))
            r0, r1 = _lanes(tl.load(residual + offset, valid, other=0))
            a0, a1 = h0 + r0, h1 + r1
            h2, h3 = _lanes(tl.load(hidden + offset + 1, valid, other=0))
            r2, r3 = _lanes(tl.load(residual + offset + 1, valid, other=0))
            b0, b1 = h2 + r2, h3 + r3
            even_lo, even_hi = tl.fma(a0, a0, even_lo), tl.fma(a1, a1, even_hi)
            odd_lo, odd_hi = tl.fma(b0, b0, odd_lo), tl.fma(b1, b1, odd_hi)
            values += ((a0, a1), (b0, b1))
        total = (even_lo + odd_lo) + (even_hi + odd_hi)
        scale = tl.rsqrt(total * 0.125 + 1.0e-6)
        for pair in tl.static_range(4):
            w0, w1 = _lanes(tl.load(weight + words + pair, valid, other=0))
            x0, x1 = values[pair]
            lo = ((x0 * scale) * w0).to(tl.bfloat16).to(tl.uint16, bitcast=True)
            hi = ((x1 * scale) * w1).to(tl.bfloat16).to(tl.uint16, bitcast=True)
            packed = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
            tl.store(output + words + pair, packed, valid)


def footprint(compiled, label):
    pattern = r"\b(?:add|mul|fma)(?:\.rn)?\.f32(?:x2)?\b|\bcvt\.[\w.]+"
    ptx = Counter(re.findall(pattern, compiled.asm["ptx"]))
    sass = Counter(re.findall(r"\b(?:FADD|FMUL|FFMA|F2FP|F2F)[.\w]*", compiled.asm["sass"]))
    print(f"{label} PTX={dict(ptx)} SASS={dict(sass)} "
          f"regs={compiled.n_regs} spills={compiled.n_spills}", flush=True)
    if label == "B":
        return (compiled.n_spills == 0
                and sass["FADD2"] >= 5 and sass["FFMA2"] >= 4
                and sass["FMUL2"] == 8 and ptx["cvt.rn.bf16x2.f32"] == 4)
    return compiled.n_spills == 0


def check():
    groups, guard = 224, 16
    index = torch.arange(groups * 8, dtype=torch.int32, device="cuda").reshape(groups, 8)
    hidden = (((index * 11 + 2) % 31 - 15).float() / 8).bfloat16()
    residual = (((index * 13 + 7) % 29 - 14).float() / 8).bfloat16()
    weight = (((index * 7 + 3) % 37 - 18).float() / 16).bfloat16()
    residual[0].copy_(-hidden[0])
    hidden[1].mul_(2.0 ** -16)
    residual[1].mul_(2.0 ** -16)

    summed = hidden.float() + residual.float()
    variance = summed.square().mean(dim=1, keepdim=True)
    expected = ((summed * torch.rsqrt(variance + 1.0e-6)) * weight.float()).bfloat16()
    # Include the entire padded tile in the output guard so stray stores are observable.
    sentinel = 123
    buffer = torch.full((guard + 256 * 8 + guard,), sentinel, dtype=torch.bfloat16, device="cuda")
    output = buffer[guard:guard + groups * 8].view_as(hidden)
    errors = []
    contracts = []
    for inline in (False, True):
        buffer.fill_(sentinel)
        compiled = _pair_contract[(1,)](
            hidden.view(torch.uint32), residual.view(torch.uint32),
            weight.view(torch.uint32), output.view(torch.uint32),
            GROUPS=groups, INLINE=inline, num_warps=8, num_stages=1, enable_fp_fusion=False,
        )
        torch.cuda.synchronize()
        contracts.append(footprint(compiled, "B" if inline else "A"))
        errors.extend((
            (output.float() - expected.float()).abs().max().item(),
            (buffer[:guard].float() - sentinel).abs().max().item(),
            (buffer[guard + output.numel():].float() - sentinel).abs().max().item(),
        ))
    diff = max(errors) if all(map(math.isfinite, errors)) else math.inf
    passed = all(contracts) and diff <= 0.0078125
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={diff}")


if __name__ == "__main__":
    with triton.knobs.nvidia.scope():
        if ptxas := which("ptxas"):
            triton.knobs.nvidia.ptxas = ptxas
        if cuobjdump := which("cuobjdump"):
            triton.knobs.nvidia.cuobjdump = cuobjdump
        check()
