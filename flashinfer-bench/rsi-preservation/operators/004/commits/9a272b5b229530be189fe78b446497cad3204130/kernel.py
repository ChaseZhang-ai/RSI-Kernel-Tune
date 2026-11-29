"""Destination-passing FP16 GEMM with FP32 accumulation."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


_N = 128
_K = 2048

# The first matching upper bound selects each launch configuration.
_GEMV_CONFIGS = (
    # (max M, rows per CTA, warps, stages)
    (1, 1, 4, 1),
    (8, 2, 4, 1),
)
_SPLIT_CONFIGS = (
    # (max M, block M, block N, block K, splits, warps, stages)
    (64, 8, 8, 64, 8, 8, 1),
    (256, 16, 8, 64, 8, 8, 1),
    (512, 16, 16, 64, 8, 8, 1),
    (2047, 16, 32, 64, 4, 4, 1),
)
_TMA_CONFIGS = (
    # (max M, block M, block K, warps, stages)
    (9216, 64, 128, 4, 3),
    (float("inf"), 128, 128, 4, 3),
)


@triton.jit
def _gemv(
    A, B, C, N: tl.constexpr, K: tl.constexpr,
    ROWS: tl.constexpr, TAIL_ROWS: tl.constexpr,
):
    col = tl.program_id(0)
    row_tile = tl.program_id(1)
    row_offsets = tl.arange(0, ROWS)
    rows = row_tile * ROWS + row_offsets
    k = tl.arange(0, K)
    lhs = A + rows[:, None] * K + k[None, :]
    # A nonzero remainder belongs to the last CTA in each grid column.
    full_tile = TAIL_ROWS == 0 or row_tile + 1 < tl.num_programs(1)
    if full_tile:
        values = tl.load(lhs)
    else:
        values = tl.load(lhs, row_offsets[:, None] < TAIL_ROWS, other=0)
    weights = tl.load(B + col * K + k).to(tl.float32)
    result = tl.sum(values.to(tl.float32) * weights[None, :], axis=1)
    dst = C + rows * N + col
    if full_tile:
        tl.store(dst, result)
    else:
        tl.store(dst, result, row_offsets < TAIL_ROWS)


@triton.jit(do_not_specialize=["M"])
def _split_gemm(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.arange(0, SPLITS)
    k = split[:, None] * (K // SPLITS) + tl.arange(0, BK)[None, :]
    lhs = A + rows[None, :, None] * K + k[:, None, :]
    rhs = B + cols[None, None, :] * K + k[:, :, None]
    acc = tl.zeros((SPLITS, BM, BN), tl.float32)
    for step in range(K // (SPLITS * BK)):
        a = tl.load(lhs + step * BK, rows[None, :, None] < M, other=0)
        b = tl.load(rhs + step * BK)
        acc = tl.dot(a, b, acc)
    result = tl.sum(acc, axis=0)
    tl.store(C + rows[:, None] * N + cols[None, :], result, rows[:, None] < M)


@triton.jit(do_not_specialize=["M"])
def _tma_gemm(A, B, C, M, N: tl.constexpr, K: tl.constexpr,
              BM: tl.constexpr, BK: tl.constexpr):
    first_row = tl.program_id(0) * BM
    acc = tl.zeros((BM, N), tl.float32)
    for step in range(K // BK):
        k = step * BK
        a = A.load([first_row, k])
        b = B.load([0, k])
        acc = tl.dot(a, tl.trans(b), acc)
    rows = first_row + tl.arange(0, BM)
    cols = tl.arange(0, N)
    tl.store(C + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


def run(A, B, C):
    """Write A @ B.T to the caller's FP16 destination."""
    m = A.shape[0]
    if m == 0:
        return
    if m <= _GEMV_CONFIGS[-1][0]:
        _, rows, warps, stages = next(config for config in _GEMV_CONFIGS if m <= config[0])
        _gemv[(_N, triton.cdiv(m, rows))](
            A, B, C, _N, _K, rows, m % rows, num_warps=warps, num_stages=stages)
    elif m <= _SPLIT_CONFIGS[-1][0]:
        _, bm, bn, bk, splits, warps, stages = next(
            config for config in _SPLIT_CONFIGS if m <= config[0])
        _split_gemm[(_N // bn, triton.cdiv(m, bm))](
            A, B, C, m, _N, _K, bm, bn, bk, splits, num_warps=warps, num_stages=stages)
    else:
        _, bm, bk, warps, stages = next(config for config in _TMA_CONFIGS if m <= config[0])
        a = TensorDescriptor.from_tensor(A, [bm, bk])
        b = TensorDescriptor.from_tensor(B, [_N, bk])
        _tma_gemm[(triton.cdiv(m, bm),)](
            a, b, C, m, _N, _K, bm, bk, num_warps=warps, num_stages=stages)
