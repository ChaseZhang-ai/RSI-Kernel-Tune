"""Destination-passing FP16 GEMM for N=128 and K=2048."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


# Small-row CTA ownership and weight reuse are adapted from the Apache-2.0
# baseline in prior/submission.py. The Triton tail paths use the probed mapping.
@triton.jit
def _vector_rows(A, C, weights, row_start, col, ROWS: tl.constexpr,
                 VALID_ROWS: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    row = tl.arange(0, ROWS)
    k = tl.arange(0, K)
    a_ptrs = A + (row_start + row[:, None]) * K + k[None, :]
    c_ptrs = C + (row_start + row) * N + col
    if VALID_ROWS == ROWS:
        a = tl.load(a_ptrs)
    else:
        a = tl.load(a_ptrs, row[:, None] < VALID_ROWS, other=0)
    result = tl.sum(a.to(tl.float32) * weights[None, :], axis=1)
    if VALID_ROWS == ROWS:
        tl.store(c_ptrs, result.to(tl.float16))
    else:
        tl.store(c_ptrs, result.to(tl.float16), row < VALID_ROWS)


@triton.jit(do_not_specialize=["m"])
def _vector_gemv(A, B, C, m, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                 TAIL_ROWS: tl.constexpr):
    col = tl.program_id(0)
    tile = tl.program_id(1)
    k = tl.arange(0, K)
    weights = tl.load(B + col * K + k).to(tl.float32)
    if TAIL_ROWS == 0:
        _vector_rows(A, C, weights, tile * ROWS, col, ROWS, ROWS, N, K)
    else:
        if tile == m // ROWS:
            _vector_rows(A, C, weights, tile * ROWS, col, ROWS, TAIL_ROWS, N, K)
        else:
            _vector_rows(A, C, weights, tile * ROWS, col, ROWS, ROWS, N, K)


def _launch_vector(A, B, C, m, bm, bn, bk, splits, warps, stages):
    n = B.shape[0]
    _vector_gemv[(n, triton.cdiv(m, bm))](
        A, B, C, m, n, bk, bm, m % bm, num_warps=warps, num_stages=stages,
    )


# The CTA-local merge follows the split strategy in the Apache-2.0 prior.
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


def _launch_split(A, B, C, m, bm, bn, bk, splits, warps, stages):
    n, k = B.shape
    _split_gemm[(n // bn, triton.cdiv(m, bm))](
        A, B, C, m, n, k, bm, bn, bk, splits,
        num_warps=warps, num_stages=stages,
    )


@triton.jit(do_not_specialize=["m"])
def _descriptor_gemm(a_desc, b_desc, C, m, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr):
    row_start = tl.program_id(0) * BM
    acc = tl.zeros((BM, N), tl.float32)
    for step in range(K // BK):
        k_start = step * BK
        a = a_desc.load([row_start, k_start])
        b = b_desc.load([0, k_start])
        acc = tl.dot(a, tl.trans(b), acc=acc, out_dtype=tl.float32)

    rows = row_start + tl.arange(0, BM)
    cols = tl.arange(0, N)
    c_ptrs = C + rows[:, None] * N + cols[None, :]
    tl.store(c_ptrs, acc.to(tl.float16), rows[:, None] < m)


def _launch_descriptor(A, B, C, m, bm, bn, bk, splits, warps, stages):
    n, k = B.shape
    # Paired K-contiguous tiles adapt the descriptor supply from the Apache-2.0
    # prior. A's logical extent stays at m so TMA zero-fills the last tile.
    a_desc = TensorDescriptor.from_tensor(A, [bm, bk])
    b_desc = TensorDescriptor.from_tensor(B, [bn, bk])
    _descriptor_gemm[(triton.cdiv(m, bm),)](
        a_desc, b_desc, C, m, n, k, bm, bk,
        num_warps=warps, num_stages=stages,
    )


# Inclusive M bound, route, BM, BN, BK, split count, warps, stages.
_PRESETS = (
    (1, _launch_vector, (1, 1, 2048, 1, 4, 1)),
    (8, _launch_vector, (2, 1, 2048, 1, 4, 1)),
    (64, _launch_split, (8, 8, 64, 8, 8, 1)),
    (256, _launch_split, (16, 8, 64, 8, 8, 1)),
    (512, _launch_split, (16, 16, 64, 8, 8, 1)),
    (2047, _launch_split, (16, 32, 64, 4, 4, 1)),
    (9216, _launch_descriptor, (64, 128, 128, 1, 4, 3)),
    (None, _launch_descriptor, (128, 128, 128, 1, 4, 3)),
)


def run(A, B, C):
    """Write the selected contraction to the caller's destination."""
    m = A.shape[0]
    if m == 0:
        return
    for upper_m, launch, preset in _PRESETS:
        if upper_m is None or m <= upper_m:
            launch(A, B, C, m, *preset)
            return
