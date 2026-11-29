"""Destination-passing FP16 GEMM with FP32 accumulators."""

import triton
import triton.language as tl


_N = tl.constexpr(128)
_K = tl.constexpr(2048)

# Maximum M selects a launch preset. M itself stays dynamic in the kernels.
_GEMV = (8, 2, 4)
_SPLIT_K = {
    64: (8, 8, 64, 4, 4, 2),
    2047: (16, 16, 64, 4, 4, 2),
}
_STREAM = (64, 64, 4, 3)


@triton.jit(do_not_specialize=["m"])
def _gemv(A, B, C, m, ROWS: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, _K)
    weights = tl.load(B + col * _K + k).to(tl.float32)
    values = tl.load(
        A + rows[:, None] * _K + k[None, :], rows[:, None] < m, other=0
    ).to(tl.float32)
    result = tl.sum(values * weights[None, :], axis=1)
    tl.store(C + rows * _N + col, result, rows < m)


@triton.jit(do_not_specialize=["m"])
def _split_k(A, B, C, m, ROWS: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, SPLITS: tl.constexpr):
    # Each batch in the dot owns a contiguous, nonoverlapping K partition.
    BM: tl.constexpr = 16
    rows = tl.program_id(1) * ROWS + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.arange(0, SPLITS)
    kk = split[:, None] * (_K // SPLITS) + tl.arange(0, BK)[None, :]
    valid = (tl.arange(0, BM) < ROWS) & (rows < m)
    a_ptrs = A + rows[None, :, None] * _K + kk[:, None, :]
    b_ptrs = B + cols[None, None, :] * _K + kk[:, :, None]

    partial = tl.zeros((SPLITS, BM, BN), tl.float32)
    for step in range(_K // (SPLITS * BK)):
        a = tl.load(a_ptrs + step * BK, valid[None, :, None], other=0)
        b = tl.load(b_ptrs + step * BK)
        partial = tl.dot(a, b, partial)

    result = tl.sum(partial, axis=0)
    tl.store(C + rows[:, None] * _N + cols[None, :], result, valid[:, None])


@triton.jit(do_not_specialize=["m"])
def _stream(A, B, C, m, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, _N)
    kk = tl.arange(0, BK)
    a_ptrs = A + rows[:, None] * _K + kk[None, :]
    b_ptrs = B + cols[:, None] * _K + kk[None, :]
    valid = rows < m

    acc = tl.zeros((BM, _N), tl.float32)
    for step in range(_K // BK):
        a = tl.load(a_ptrs + step * BK, valid[:, None], other=0)
        b = tl.load(b_ptrs + step * BK)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + rows[:, None] * _N + cols[None, :], acc, valid[:, None])


def run(A, B, C):
    """Write A @ B.T into C."""
    m = A.shape[0]
    if m == 0:
        return
    n = B.shape[0]
    tiny_limit, rows, warps = _GEMV
    if m <= tiny_limit:
        _gemv[(n, triton.cdiv(m, rows))](A, B, C, m, rows, num_warps=warps)
    elif m <= 2047:
        rows, bn, bk, splits, warps, stages = _SPLIT_K[64 if m <= 64 else 2047]
        _split_k[(n // bn, triton.cdiv(m, rows))](
            A, B, C, m, rows, bn, bk, splits, num_warps=warps, num_stages=stages)
    else:
        bm, bk, warps, stages = _STREAM
        _stream[(triton.cdiv(m, bm),)](A, B, C, m, bm, bk,
                                     num_warps=warps, num_stages=stages)
