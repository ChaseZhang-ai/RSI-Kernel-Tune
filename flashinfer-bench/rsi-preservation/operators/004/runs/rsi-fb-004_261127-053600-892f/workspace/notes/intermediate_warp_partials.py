"""Check that warp-local MMA fragments reduce into the intended output coordinates."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _load_fragment(ptr, valid):
    return tl.inline_asm_elementwise(
        "{ .reg .pred p;\n"
        "  setp.ne.s32 p, $5, 0;\n"
        "  @p ld.global.v4.b32 {$0, $1, $2, $3}, [$4];\n"
        "  @!p mov.b32 $0, 0;\n"
        "  @!p mov.b32 $1, 0;\n"
        "  @!p mov.b32 $2, 0;\n"
        "  @!p mov.b32 $3, 0; }",
        "=r,=r,=r,=r,l,r", [ptr, valid.to(tl.int32)], (tl.uint32,) * 4,
        is_pure=True, pack=1,
    )


@triton.jit
def _mma_step(acc, a0, a1, b0, PAIR: tl.constexpr):
    return tl.inline_asm_elementwise(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        [a0[PAIR], a1[PAIR], a0[PAIR + 1], a1[PAIR + 1], b0[PAIR], b0[PAIR + 1],
         acc[0], acc[1], acc[2], acc[3]],
        (tl.float32,) * 4, is_pure=True, pack=1,
    )


@triton.jit
def _add_four(a0, a1, a2, a3, b0, b1, b2, b3):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3


@triton.jit
def _add_eight(a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5, b6, b7):
    return a0 + b0, a1 + b1, a2 + b2, a3 + b3, a4 + b4, a5 + b5, a6 + b6, a7 + b7


@triton.jit
def _store_pair(ptr, low, high, valid):
    pair = tl.inline_asm_elementwise(
        "cvt.rn.f16x2.f32 $0, $2, $1;",
        "=r,f,f", [low, high], tl.uint32, is_pure=True, pack=1,
    )
    tl.store(ptr.to(tl.pointer_type(tl.uint32)), pair, valid)


@triton.jit
def _store_fragment(C, M, N: tl.constexpr, BM: tl.constexpr, row, col, values):
    _store_pair(C + row * N + col, values[0], values[1], row < M)
    if BM == 16:
        _store_pair(C + (row + 8) * N + col, values[2], values[3], row + 8 < M)


@triton.jit
def _route_warp_partials(
    A, B, C, M,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WARPS: tl.constexpr,
):
    tile_row = tl.program_id(1) * BM
    tile_col = tl.program_id(0) * BN
    thread = tl.arange(0, WARPS * 32)
    group = (thread % 32) // 4
    # Each warp owns K / WARPS values. Both operands use the same
    # four-lane permutation so a lane can load both MMA steps together.
    k_base = (thread // 32) * (K // WARPS) + (thread % 4) * 8
    a = A + (tile_row + group) * K + k_base
    b = B + (tile_col + group) * K + k_base
    valid_low = tile_row + group < M
    valid_high = tile_row + group + 8 < M
    zero = tl.full((WARPS * 32,), 0, tl.float32)
    acc0 = (zero, zero, zero, zero)
    acc1 = (zero, zero, zero, zero)
    for step in tl.range(K // (32 * WARPS), loop_unroll_factor=2):
        k = step * 32
        a0 = _load_fragment(a + k, valid_low)
        if BM == 16:
            a1 = _load_fragment(a + 8 * K + k, valid_high)
        else:
            zero_word = tl.full((WARPS * 32,), 0, tl.uint32)
            a1 = (zero_word, zero_word, zero_word, zero_word)
        b0 = _load_fragment(b + k, tl.full((WARPS * 32,), True, tl.int1))
        acc0 = _mma_step(_mma_step(acc0, a0, a1, b0, 0), a0, a1, b0, 2)
        if BN == 16:
            b1 = _load_fragment(b + 8 * K + k, tl.full((WARPS * 32,), True, tl.int1))
            acc1 = _mma_step(_mma_step(acc1, a0, a1, b1, 0), a0, a1, b1, 2)

    # One tuple reduction carries the entire FP32 fragment exchange.
    partials = ()
    for i in tl.static_range(4):
        partials += (acc0[i].reshape(WARPS, 32),)
    lane = tl.arange(0, 32)
    row = tile_row + lane // 4
    col = tile_col + 2 * (lane % 4)
    if BN == 16:
        for i in tl.static_range(4):
            partials += (acc1[i].reshape(WARPS, 32),)
        values = tl.reduce(partials, axis=0, combine_fn=_add_eight)
        _store_fragment(C, M, N, BM, row, col + 8, (values[4], values[5], values[6], values[7]))
    else:
        values = tl.reduce(partials, axis=0, combine_fn=_add_four)
    _store_fragment(C, M, N, BM, row, col, (values[0], values[1], values[2], values[3]))


def main():
    n, k, warps = 128, 2048, 16
    max_diff = 0.0
    for m, bm, bn in ((34, 8, 8), (93, 16, 8), (172, 16, 16)):
        rng = np.random.default_rng(10)
        activations = rng.integers(-16, 17, size=(m + 1, k)).astype(np.float16)
        columns = np.arange(n)[:, None]
        warp = np.arange(warps)[None, :]
        # Give every column one signed selector in each warp's K slice.
        selected = warp * (k // warps) + (columns * 23 + warp * 11) % (k // warps)
        signs = (1 - 2 * ((columns + warp) % 2)).astype(np.float16)
        selectors = np.zeros((n, k), dtype=np.float16)
        selectors[columns, selected] = signs
        output = torch.full((m + 1, n), 1000, device="cuda", dtype=torch.float16)
        _route_warp_partials[(n // bn, triton.cdiv(m, bm))](
            torch.from_numpy(activations).cuda(), torch.from_numpy(selectors).cuda(), output,
            m, n, k, bm, bn, warps, num_warps=warps, num_stages=1,
        )
        expected = np.full((m + 1, n), 1000, dtype=np.float32)
        expected[:m] = (activations[:m, selected].astype(np.float32) * signs).sum(axis=-1)
        error = np.max(np.abs(output.cpu().numpy().astype(np.float32) - expected))
        max_diff = float(np.maximum(max_diff, error))

    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
