"""Destination-passing FP16 GEMM using Blackwell tensor cores."""

import triton
import triton.language as tl


# Launch configurations keyed by guard or upper row bound.
_TRITON_CONFIGS = {
    "strided": dict(num_warps=4, num_stages=3),
    1: dict(BN=4, num_warps=8),
    2: dict(BN=2, ROWS=2, num_warps=4),
    16: dict(BM=16, WEIGHTS_FIRST=True, num_warps=4, num_stages=3),
    32: dict(BM=32, WEIGHTS_FIRST=False, num_warps=8, num_stages=3),
}

# (tile M, tile N, tile K, row group, warps, pipeline stages)
_TILED_CONFIGS = {
    192: (64, 64, 128, 1, 4, 3),
    512: (128, 64, 128, 1, 4, 2),
    1024: (128, 128, 64, 1, 4, 3),
    None: (128, 256, 64, 8, 4, 2),
}


@triton.jit(do_not_specialize=["M"])
def _tiled_gemm(A, B, C, M, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr, GROUP: tl.constexpr):
    tiles_n: tl.constexpr = 2048 // BN
    tile = tl.program_id(0)
    if GROUP == 1:
        tile_m = tile // tiles_n
        tile_n = tile % tiles_n
    else:
        tiles_m = tl.cdiv(M, BM)
        group_m = tile // (GROUP * tiles_n) * GROUP
        group_size = tl.minimum(tiles_m - group_m, GROUP)
        in_group = tile % (GROUP * tiles_n)
        tile_m = group_m + in_group % group_size
        tile_n = in_group // group_size

    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid_rows = rows < M
    a_ptr = A + rows[:, None] * 4096 + k[None, :]
    b_ptr = B + cols[:, None] * 4096 + k[None, :]

    acc = tl.full((BM, BN), 0, tl.float32)
    for step in range(4096 // BK):
        a = tl.load(a_ptr + step * BK, valid_rows[:, None], other=0)
        b = tl.load(b_ptr + step * BK)
        acc = tl.dot(a, b.T, acc)

    c_ptr = C + rows[:, None] * 2048 + cols[None, :]
    tl.store(c_ptr, acc.to(tl.float16), valid_rows[:, None])


@triton.jit
def _gemv(A, B, C, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 4096)
    a = tl.load(A + k).to(tl.float32)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    tl.store(C + n, tl.sum(a[None, :] * b, axis=1))


@triton.jit
def _vector_gemm(A, B, C, M, BN: tl.constexpr, ROWS: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 4096)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    for row in tl.static_range(ROWS):
        a = tl.load(A + row * 4096 + k, row < M, 0).to(tl.float32)
        tl.store(C + row * 2048 + n, tl.sum(a[None, :] * b, axis=1), row < M)


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 64)
    a_ptr = A + rows[:, None] * AM + k[None, :] * AK
    b_ptr = B + cols[:, None] * BN + k[None, :] * BK
    acc = tl.full((32, 64), 0, tl.float32)
    for step in range(4096 // 64):
        a = tl.load(a_ptr + step * 64 * AK, rows[:, None] < M, 0)
        b = tl.load(b_ptr + step * 64 * BK)
        acc = tl.dot(a, b.T, acc)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN,
             acc.to(tl.float16), rows[:, None] < M)


@triton.jit
def _small_gemm(A, B, C, M, BM: tl.constexpr, WEIGHTS_FIRST: tl.constexpr):
    # The batched dot assigns eight disjoint K ranges to work within one CTA.
    # Reduce in FP32 before the sole FP16 store to the destination.
    BN: tl.constexpr = 16
    BK: tl.constexpr = 128
    PARTS: tl.constexpr = 8
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, PARTS)[:, None] * (4096 // PARTS) + tl.arange(0, BK)[None, :]
    a_ptr = A + rows[None, :, None] * 4096 + ks[:, None, :]
    b_ptr = B + cols[None, :, None] * 4096 + ks[:, None, :]
    if WEIGHTS_FIRST:
        acc = tl.full((PARTS, BN, BM), 0, tl.float32)
    else:
        acc = tl.full((PARTS, BM, BN), 0, tl.float32)
    for step in range(4096 // (BK * PARTS)):
        a = tl.load(a_ptr + BK * step, rows[None, :, None] < M, 0)
        b = tl.load(b_ptr + BK * step)
        if WEIGHTS_FIRST:
            acc = tl.dot(b, a.permute(0, 2, 1), acc)
        else:
            acc = tl.dot(a, b.permute(0, 2, 1), acc)
    value = tl.sum(acc, axis=0)
    if WEIGHTS_FIRST:
        value = value.T
    tl.store(C + rows[:, None] * 2048 + cols[None, :],
             value.to(tl.float16), rows[:, None] < M)


def run(A, B, C):
    m = A.shape[0]
    if m == 0:
        return
    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):
        _strided_gemm[(triton.cdiv(m, 32), 2048 // 64)](
            A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
            **_TRITON_CONFIGS["strided"],
        )
    elif m == 1:
        config = _TRITON_CONFIGS[1]
        _gemv[(2048 // config["BN"],)](A, B, C, **config)
    elif m == 2:
        config = _TRITON_CONFIGS[2]
        _vector_gemm[(2048 // config["BN"],)](A, B, C, m, **config)
    elif m <= 32:
        _small_gemm[(1, 2048 // 16)](A, B, C, m, **_TRITON_CONFIGS[16 if m <= 16 else 32])
    else:
        if m <= 192:
            config = _TILED_CONFIGS[192]
        elif m <= 512:
            config = _TILED_CONFIGS[512]
        elif m <= 1024:
            config = _TILED_CONFIGS[1024]
        else:
            config = _TILED_CONFIGS[None]
        bm, bn, bk, group, warps, stages = config
        grid = (triton.cdiv(m, bm) * (2048 // bn),)
        _tiled_gemm[grid](A, B, C, m, bm, bn, bk, group,
                          num_warps=warps, num_stages=stages)
