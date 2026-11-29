"""Destination-passing FP16 GEMM with FP32 accumulation."""

import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


# Upper row bound, tile rows, tile columns, K step, K groups, warps, stages.
_CONFIGS = (
    (2, 1, 1, 2048, 1, 4, 1),
    (8, 2, 1, 2048, 1, 4, 1),
    (128, 8, 8, 64, 8, 8, 2),
    (512, 16, 16, 64, 8, 8, 2),
    (2047, 16, 32, 64, 4, 4, 2),
    (9216, 64, 128, 128, 1, 4, 3),
    (float("inf"), 128, 128, 128, 1, 4, 3),
)

# Keyed by the split-K preset's upper row bound.
# Tile rows, tile columns, K step, warps, stages.
_RAGGED_CONFIGS = {128: (16, 16, 64, 4, 2)}


@triton.jit
def _gemv(A, B, C, m, ROWS: tl.constexpr, K: tl.constexpr, N: tl.constexpr):
    col = tl.program_id(0)
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, K)
    weights = tl.load(B + col * K + k).to(tl.float32)
    values = tl.load(A + rows[:, None] * K + k[None, :], rows[:, None] < m, 0)
    dots = tl.sum(values.to(tl.float32) * weights[None, :], 1)
    tl.store(C + rows * N + col, dots.to(tl.float16), rows < m)


@triton.jit
def _warp_split_gemm(
    A, B, C, m,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUPS: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, GROUPS)[:, None] * (K // GROUPS) + tl.arange(0, BK)[None, :]
    a = A + rows[None, :, None] * K + k[:, None, :]
    b = B + cols[None, :, None] * K + k[:, None, :]
    acc = tl.full((GROUPS, BM, BN), 0, tl.float32)

    for step in range(K // (GROUPS * BK)):
        left = tl.load(a + step * BK, rows[None, :, None] < m, 0)
        right = tl.load(b + step * BK)
        acc = tl.dot(left, tl.permute(right, (0, 2, 1)), acc)

    result = tl.sum(acc, 0)
    offsets = rows[:, None] * N + cols[None, :]
    tl.store(C + offsets, result.to(tl.float16), rows[:, None] < m)


@triton.jit
def _single_group_gemm(
    A, B, C, m,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    K: tl.constexpr, N: tl.constexpr,
):
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = A + rows[:, None] * K + k[None, :]
    b = B + cols[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.float32)

    for step in range(K // BK):
        left = tl.load(a + step * BK, rows[:, None] < m, 0)
        right = tl.load(b + step * BK)
        acc = tl.dot(left, tl.trans(right), acc)

    offsets = rows[:, None] * N + cols[None, :]
    tl.store(C + offsets, acc.to(tl.float16), rows[:, None] < m)


@triton.jit
def _descriptor_gemm(
    A, B, C, m, BM: tl.constexpr, BK: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
):
    first_row = tl.program_id(0) * BM
    # A partial tile reads the last BM valid rows, including rows owned by
    # the preceding CTA. Only the final CTA can have such an overlap.
    last_load_row = m - BM
    load_row = tl.minimum(first_row, last_load_row)
    acc = tl.full((N, BM), 0, tl.float32)

    for step in range(K // BK):
        weights = B.load([0, step * BK])
        rows = A.load([load_row, step * BK])
        acc = tl.dot(weights, tl.trans(rows), acc)

    rows = load_row + tl.arange(0, BM)
    cols = tl.arange(0, N)
    offsets = rows[None, :] * N + cols[:, None]
    result = acc.to(tl.float16)
    if first_row <= last_load_row:
        tl.store(C + offsets, result)
    else:
        tl.store(C + offsets, result, rows[None, :] >= first_row)


def run(A, B, C):
    """Write A @ B.T to the caller's destination."""
    m, k = A.shape
    if m == 0:
        return
    n = B.shape[0]
    for row_bound, bm, bn, bk, groups, warps, stages in _CONFIGS:
        if m <= row_bound:
            break

    if bn == 1:
        _gemv[(n, triton.cdiv(m, bm))](
            A, B, C, m, bm, k, n, num_warps=warps, num_stages=stages
        )
    elif row_bound in _RAGGED_CONFIGS and m % bm:
        bm, bn, bk, warps, stages = _RAGGED_CONFIGS[row_bound]
        _single_group_gemm[(n // bn, triton.cdiv(m, bm))](
            A, B, C, m, bm, bn, bk, k, n, num_warps=warps, num_stages=stages,
        )
    elif groups > 1:
        _warp_split_gemm[(n // bn, triton.cdiv(m, bm))](
            A, B, C, m, bm, bn, bk, groups, k, n,
            num_warps=warps, num_stages=stages,
        )
    else:
        a = TensorDescriptor.from_tensor(A, [bm, bk])
        b = TensorDescriptor.from_tensor(B, [bn, bk])
        _descriptor_gemm[(triton.cdiv(m, bm),)](
            a, b, C, m, bm, bk, k, n, num_warps=warps, num_stages=stages
        )
