"""Check the CTA-local split-K reduction and row bounds at the starting presets."""

import re

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["m"])
def _split_gemm(A, B, C, m, N: tl.constexpr, K: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                SPLITS: tl.constexpr):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split_k = tl.arange(0, SPLITS) * (K // SPLITS)
    k = split_k[:, None] + tl.arange(0, BK)[None, :]
    a_ptrs = A + rows[None, :, None] * K + k[:, None, :]
    b_ptrs = B + cols[None, None, :] * K + k[:, :, None]

    partial = tl.zeros((SPLITS, BM, BN), tl.float32)
    for step in range(K // (SPLITS * BK)):
        a = tl.load(a_ptrs + step * BK, rows[None, :, None] < m, other=0)
        b = tl.load(b_ptrs + step * BK)
        partial = tl.dot(a, b, acc=partial, out_dtype=tl.float32)

    result = tl.sum(partial, axis=0)
    c_ptrs = C + rows[:, None] * N + cols[None, :]
    tl.store(c_ptrs, result.to(tl.float16), rows[:, None] < m)


def _has_split_lowering(compiled, splits, bm, bn, bk):
    ir = compiled.asm["ttir"]
    dot, = re.findall(r"tt\.dot[^\n]+", ir)
    operand_types = (f"tensor<{splits}x{bm}x{bk}xf16>",
                     f"tensor<{splits}x{bk}x{bn}xf16>")
    partial_type = f"tensor<{splits}x{bm}x{bn}xf32>"
    merge = re.search(r'"tt\.reduce"\([^\n]+\) <\{axis = 0 : i32\}>', ir)
    cast = re.search(r"arith\.truncf[^\n]+f32[^\n]+f16", ir)
    return (
        all(dtype in dot for dtype in (*operand_types, partial_type))
        and merge is not None
        and cast is not None
        and ir.index(dot) < merge.start() < cast.start()
        and "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in compiled.asm["ptx"]
        and compiled.n_regs <= 255
        and compiled.n_spills == 0
    )


def main():
    import torch

    n, k, bk = 128, 2048, 64
    cols = torch.arange(n)
    beats = torch.arange(k // bk)
    # One signed tap from every K beat, at a different offset for each column.
    taps = beats * bk + (cols[:, None] * 17 + beats * 13 + 3) % bk
    signs = 1 - 2 * ((cols[:, None] + beats + beats // 3) % 2)
    b = torch.zeros((n, k), dtype=torch.float16)
    b[cols[:, None], taps] = signs.to(torch.float16)
    b = b.cuda()

    max_diff = 0.0
    lowered = True
    for m, bm, bn, splits, warps in (
        (34, 8, 8, 8, 8),
        (64, 8, 8, 8, 8),
        (93, 16, 8, 8, 8),
        (128, 16, 8, 8, 8),
        (289, 16, 16, 8, 8),
        (952, 16, 32, 4, 4),
    ):
        rows = torch.arange(m)[:, None]
        features = torch.arange(k)[None, :]
        a = (rows * 313 + features * 17 + rows * features) % 47 - 23
        a_backing = torch.full((m + 2 * bm, k), float("nan"), device="cuda",
                               dtype=torch.float16)
        a_backing[bm : bm + m].copy_(a)
        c_backing = torch.full((m + 2 * bm, n), -2048, device="cuda",
                               dtype=torch.float16)
        expected = torch.full((m + 2 * bm, n), -2048, dtype=torch.float16)
        expected[bm : bm + m] = (a[:, taps] * signs).sum(dim=-1).to(torch.float16)

        grid = (n // bn, triton.cdiv(m, bm))
        compiled = _split_gemm[grid](
            a_backing[bm : bm + m], b, c_backing[bm : bm + m],
            m, n, k, bm, bn, bk, splits, num_warps=warps, num_stages=1,
        )
        torch.cuda.synchronize()
        error = (c_backing.cpu().float() - expected.float()).abs()
        max_diff = max(max_diff, error.nan_to_num(nan=float("inf")).max().item())
        preset_lowered = _has_split_lowering(compiled, splits, bm, bn, bk)
        lowered &= preset_lowered
        print(f"M={m} grid={grid} warps={warps} stages=1 "
              f"shared={compiled.metadata.shared} regs={compiled.n_regs} "
              f"spills={compiled.n_spills} split_lowering={preset_lowered}")

    print(f"PROBE {'PASS' if max_diff == 0.0 else 'FAIL'} max_diff={max_diff}")
    print(f"PROBE {'PASS' if lowered else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
