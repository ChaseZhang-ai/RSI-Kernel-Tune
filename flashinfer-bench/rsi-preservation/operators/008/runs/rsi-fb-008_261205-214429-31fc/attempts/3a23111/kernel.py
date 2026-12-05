"""Triton down-projection GEMM with a caller-provided destination."""

import torch
import triton
import triton.language as tl


_N = 4096
_K = 14336
_SPLITS = 2

# Tile dimensions followed by the launch's warp count and pipeline depth.
_DIRECT = {"wide": (128, 128, 64, 8, 4, 4)}
_SHORT = {
    16: (16, 64, 128, 4, 3),
    32: (32, 64, 128, 4, 3),
    64: (64, 64, 128, 4, 3),
    128: (128, 64, 64, 4, 4),
    256: (256, 64, 64, 4, 3),
}
_MERGE = {"short": (256, 4, 1)}
_VECTOR = {1: (2, 2048, 4, 1)}


@triton.jit
def _direct(
    a, b, c, m,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr, ROW_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // BN
    first_row_tile = pid // (GROUP * tiles_n) * GROUP
    in_group = pid % (GROUP * tiles_n)
    height = tl.minimum(tl.cdiv(m, BM) - first_row_tile, GROUP)
    if height == GROUP:
        tile_m = first_row_tile + in_group % GROUP
        tile_n = in_group // GROUP
    else:
        tile_m = first_row_tile + in_group % height
        tile_n = in_group // height

    row = tile_m * BM + tl.arange(0, BM)
    col = tile_n * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    ap = a + (row * K)[:, None] + inner[None, :]
    bp = b + (col * K)[:, None] + inner[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(K // BK):
        if ROW_TAIL:
            av = tl.load(ap, row[:, None] < m, other=0)
        else:
            av = tl.load(ap)
        bv = tl.load(bp)
        acc = tl.dot(av, bv.T, acc)
        ap += BK
        bp += BK

    cp = c + (row * N)[:, None] + col[None, :]
    if ROW_TAIL:
        tl.store(cp, acc.to(tl.float16), row[:, None] < m)
    else:
        tl.store(cp, acc.to(tl.float16))


@triton.jit
def _split_producer(
    a, b, partial, m,
    N: tl.constexpr, K: tl.constexpr, SPLITS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ROW_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    split = tl.program_id(1)
    tile_m = pid // (N // BN)
    tile_n = pid % (N // BN)
    row = tile_m * BM + tl.arange(0, BM)
    col = tile_n * BN + tl.arange(0, BN)
    split_k: tl.constexpr = K // SPLITS
    inner = split * split_k + tl.arange(0, BK)
    ap = a + (row * K)[:, None] + inner[None, :]
    bp = b + (col * K)[:, None] + inner[None, :]

    # Put the always-full output-column tile on the left of the MMA.
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(split_k // BK):
        if ROW_TAIL:
            av = tl.load(ap, row[:, None] < m, other=0)
        else:
            av = tl.load(ap)
        bv = tl.load(bp)
        acc = tl.dot(bv, av.T, acc)
        ap += BK
        bp += BK

    offsets = ((split * m + row) * N)[:, None] + col[None, :]
    if ROW_TAIL:
        tl.store(partial + offsets, acc.T, row[:, None] < m)
    else:
        tl.store(partial + offsets, acc.T)


@triton.jit
def _split_merge(partial, c, plane_size, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.load(partial + idx)
    hi = tl.load(partial + plane_size + idx)
    tl.store(c + idx, (lo + hi).to(tl.float16))


@triton.jit
def _single_row(
    a, b, c,
    K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    ap = a + inner
    bp = b + (col * K)[:, None] + inner[None, :]
    lane_sum = tl.zeros((BN, BK), dtype=tl.float32)
    for _ in range(K // BK):
        av = tl.load(ap).to(tl.float32)
        bv = tl.load(bp).to(tl.float32)
        lane_sum = tl.fma(bv, av[None, :], lane_sum)
        ap += BK
        bp += BK
    tl.store(c + col, tl.sum(lane_sum, axis=1).to(tl.float16))


def _launch_short(a, b, c, partial, m):
    tile_m = max(16, triton.next_power_of_2(m))
    bm, bn, bk, warps, stages = _SHORT[tile_m]
    grid = (triton.cdiv(m, bm) * (_N // bn), _SPLITS)
    _split_producer[grid](
        a, b, partial, m, N=_N, K=_K, SPLITS=_SPLITS, BM=bm, BN=bn,
        BK=bk, ROW_TAIL=m % bm != 0, num_warps=warps, num_stages=stages,
    )

    block, warps, stages = _MERGE["short"]
    size = m * _N
    _split_merge[(size // block,)](
        partial, c, size, BLOCK=block, num_warps=warps, num_stages=stages,
    )


def run(A, B, C):
    """Write A @ B.T to C on the current stream."""
    m = A.shape[0]
    if m > 256:
        bm, bn, bk, group, warps, stages = _DIRECT["wide"]
        grid = (triton.cdiv(m, bm) * (_N // bn),)
        _direct[grid](
            A, B, C, m, N=_N, K=_K, BM=bm, BN=bn, BK=bk, GROUP=group,
            ROW_TAIL=m % bm != 0, num_warps=warps, num_stages=stages,
        )
    elif m > 1:
        partial = torch.empty((_SPLITS, m, _N), dtype=torch.float32, device=A.device)
        _launch_short(A, B, C, partial, m)
    elif m == 1:
        bn, bk, warps, stages = _VECTOR[m]
        _single_row[(_N // bn,)](
            A, B, C, K=_K, BN=bn, BK=bk, num_warps=warps, num_stages=stages,
        )
