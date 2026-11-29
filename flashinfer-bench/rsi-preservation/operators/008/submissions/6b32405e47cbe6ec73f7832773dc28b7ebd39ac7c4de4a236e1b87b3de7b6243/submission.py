"""Destination-passing FP16 GEMM with FP32 accumulation."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


_N = 4096
_K = 14336

# M ceiling, M/N/K tile, K splits, stages, warps, M group, transpose the MMA.
_GEMM_CONFIGS = (
    (16, 16, 64, 128, 2, 4, 4, 1, True),
    (32, 32, 64, 128, 2, 4, 4, 1, True),
    (64, 64, 32, 256, 1, 3, 4, 1, False),
    (128, 128, 32, 128, 1, 4, 4, 1, False),
    (256, 128, 64, 128, 1, 4, 4, 2, False),
    (float("inf"), 128, 256, 64, 1, 4, 4, 4, False),
)
_GEMV_CONFIG = (2, 2048, 4, 1)
_STRIDED_CONFIG = (32, 64, 64, 4, 3)
_REDUCE_CONFIG = (256, 4, 1)


@triton.jit
def _gemm(A, B, C, M, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          SPLITS: tl.constexpr, GROUP: tl.constexpr, SWAP: tl.constexpr):
    tile = tl.program_id(0)
    split = tl.program_id(1)
    tiles_n: tl.constexpr = N // BN
    if GROUP == 1:
        row = tile // tiles_n * BM
        col = tile % tiles_n * BN
    else:
        tiles_m = tl.cdiv(M, BM)
        first_m = tile // (GROUP * tiles_n) * GROUP
        group_m = tl.minimum(tiles_m - first_m, GROUP)
        in_group = tile % (GROUP * tiles_n)
        row = (first_m + in_group % group_m) * BM
        col = in_group // group_m * BN

    if SWAP:
        acc = tl.full((BN, BM), 0, tl.float32)
    else:
        acc = tl.full((BM, BN), 0, tl.float32)

    k_start = 0
    if SPLITS > 1:
        k_start = split * (K // SPLITS)
    for step in range(K // (BK * SPLITS)):
        k = k_start + step * BK
        a = A.load([row, k])
        b = B.load([col, k])
        if SWAP:
            acc = tl.dot(b, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(b), acc)

    if SWAP:
        acc = tl.trans(acc)
    # The input descriptor zero-fills the row tail. Store only real output rows.
    rows = row + tl.arange(0, BM)
    cols = col + tl.arange(0, BN)
    output = C + rows[:, None] * N + cols[None, :]
    if SPLITS > 1:
        output += split * (M * N)
    tl.store(output, acc, rows[:, None] < M)


@triton.jit
def _gemv(A, B, C, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BN, BK), 0, tl.float32)
    for step in range(K // BK):
        kk = k + step * BK
        a = tl.load(A + kk).to(tl.float32)
        b = tl.load(B + n[:, None] * K + kk[None, :]).to(tl.float32)
        acc = tl.fma(b, a[None, :], acc)
    tl.store(C + n, tl.sum(acc, axis=1))


@triton.jit
def _sum_partials(P, C, size, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    split = tl.arange(0, SPLITS)
    values = tl.load(P + split[:, None] * size + offsets[None, :],
                     offsets[None, :] < size, other=0)
    tl.store(C + offsets, tl.sum(values, axis=0), offsets < size)


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BSN, BSK, CM, CN,
                  K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a_ptr = A + row[:, None] * AM + k[None, :] * AK
    b_ptr = B + col[:, None] * BSN + k[None, :] * BSK
    acc = tl.full((BM, BN), 0, tl.float32)
    for step in range(K // BK):
        a = tl.load(a_ptr + step * BK * AK, row[:, None] < M, 0)
        b = tl.load(b_ptr + step * BK * BSK)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + row[:, None] * CM + col[None, :] * CN, acc, row[:, None] < M)


def run(A, B, C):
    """Write A @ B.T into the caller's FP16 destination on the current stream."""
    m = A.shape[0]
    if m == 0:
        return

    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):
        bm, bn, bk, warps, stages = _STRIDED_CONFIG
        _strided_gemm[(triton.cdiv(m, bm), _N // bn)](
            A, B, C, m, *A.stride(), *B.stride(), *C.stride(), _K, bm, bn, bk,
            num_warps=warps, num_stages=stages,
        )
        return

    if m == 1:
        bn, bk, warps, stages = _GEMV_CONFIG
        _gemv[(_N // bn,)](A, B, C, _K, bn, bk, num_warps=warps, num_stages=stages)
        return

    for limit, bm, bn, bk, splits, stages, warps, group, swap in _GEMM_CONFIGS:
        if m <= limit:
            break

    a = TensorDescriptor.from_tensor(A, [bm, bk])
    b = TensorDescriptor.from_tensor(B, [bn, bk])
    grid = (triton.cdiv(m, bm) * (_N // bn), splits)
    size = m * _N
    output = C
    if splits > 1:
        # Keep one packed FP32 plane per split until the final reduction.
        output = torch.empty((splits, size), dtype=torch.float32, device=A.device)
    _gemm[grid](a, b, output, m, _N, _K, bm, bn, bk, splits, group, swap,
                num_warps=warps, num_stages=stages)
    if splits > 1:
        block, warps, stages = _REDUCE_CONFIG
        _sum_partials[(triton.cdiv(size, block),)](
            output, C, size, splits, block, num_warps=warps, num_stages=stages,
        )
