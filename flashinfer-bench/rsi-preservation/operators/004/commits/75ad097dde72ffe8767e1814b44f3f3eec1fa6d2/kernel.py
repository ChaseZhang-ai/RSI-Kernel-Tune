"""Destination-passing FP16 GEMM for fixed N=128 and K=2048."""

import triton
import triton.language as tl


_N = 128
_K = 2048

# (rows per CTA, warps, stages)
_TINY = {
    1: (1, 4, 1),
    8: (2, 8, 1),
}

# (rows and columns per CTA, K tile, in-CTA K splits, warps, stages)
_MEDIUM = {
    128: (8, 8, 64, 8, 8, 2),
    512: (16, 16, 64, 8, 8, 2),
    2047: (16, 32, 64, 4, 4, 2),
}

# (rows per CTA, K tile, warps, stages)
_LARGE = {
    9216: (64, 64, 4, 3),
    None: (128, 64, 4, 3),
}


@triton.jit(do_not_specialize=["M"])
def _gemv(A, B, C, M, ROWS: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    weights = tl.load(B + col * K + k).to(tl.float32)
    values = tl.load(A + rows[:, None] * K + k[None, :],
                     rows[:, None] < M, other=0).to(tl.float32)
    sums = tl.sum(values * weights[None, :], axis=1)
    tl.store(C + rows * N + col, sums, rows < M)


@triton.jit(do_not_specialize=["M"])
def _split_k_gemm(
    A, B, C, M,
    ROWS: tl.constexpr, COLS: tl.constexpr, BK: tl.constexpr,
    SPLITS: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
):
    BM: tl.constexpr = max(16, ROWS)
    BN: tl.constexpr = max(16, COLS)
    row_lanes = tl.arange(0, BM)
    col_lanes = tl.arange(0, BN)
    rows = tl.program_id(1) * ROWS + row_lanes
    cols = tl.program_id(0) * COLS + col_lanes
    valid_rows = (row_lanes < ROWS) & (rows < M)
    valid_cols = col_lanes < COLS

    # The batch axis of the dot assigns independent K intervals within the CTA.
    split_k = tl.arange(0, SPLITS) * (K // SPLITS)
    k = split_k[:, None] + tl.arange(0, BK)[None, :]
    a_ptr = A + rows[None, :, None] * K + k[:, None, :]
    b_ptr = B + cols[None, :, None] * K + k[:, None, :]
    partials = tl.full((SPLITS, BM, BN), 0, tl.float32)
    for step in range(K // (SPLITS * BK)):
        a = tl.load(a_ptr + step * BK, valid_rows[None, :, None], other=0)
        b = tl.load(b_ptr + step * BK, valid_cols[None, :, None], other=0)
        partials = tl.dot(a, b.permute((0, 2, 1)), partials)

    sums = tl.sum(partials, axis=0)
    tl.store(C + rows[:, None] * N + cols[None, :], sums,
             valid_rows[:, None] & valid_cols[None, :])


@triton.jit(do_not_specialize=["M"])
def _tiled_gemm(
    A, B, C, M,
    BM: tl.constexpr, N: tl.constexpr, BK: tl.constexpr, K: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    k = tl.arange(0, BK)
    a_ptr = A + rows[:, None] * K + k[None, :]
    b_ptr = B + cols[:, None] * K + k[None, :]

    # Form the transposed product so the smaller row tile is the MMA's N axis.
    acc = tl.full((N, BM), 0, tl.float32)
    for step in range(K // BK):
        a = tl.load(a_ptr + step * BK, rows[:, None] < M, other=0)
        b = tl.load(b_ptr + step * BK)
        acc = tl.dot(b, tl.trans(a), acc)

    tl.store(C + rows[:, None] * N + cols[None, :], tl.trans(acc), rows[:, None] < M)


def run(A, B, C):
    """Write the FP32-accumulated product to the caller's FP16 output."""
    m = A.shape[0]
    if m == 0:
        return
    if m <= 8:
        rows, warps, stages = _TINY[1 if m == 1 else 8]
        _gemv[(_N, triton.cdiv(m, rows))](
            A, B, C, m, rows, _K, _N, num_warps=warps, num_stages=stages,
        )
    elif m < 2048:
        bound = 128 if m <= 128 else 512 if m <= 512 else 2047
        rows, cols, bk, splits, warps, stages = _MEDIUM[bound]
        _split_k_gemm[(_N // cols, triton.cdiv(m, rows))](
            A, B, C, m, rows, cols, bk, splits, _K, _N,
            num_warps=warps, num_stages=stages,
        )
    else:
        rows, bk, warps, stages = _LARGE[9216 if m <= 9216 else None]
        _tiled_gemm[(triton.cdiv(m, rows),)](
            A, B, C, m, rows, _N, bk, _K, num_warps=warps, num_stages=stages,
        )
