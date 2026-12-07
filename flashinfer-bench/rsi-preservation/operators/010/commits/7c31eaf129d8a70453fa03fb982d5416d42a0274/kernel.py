"""Destination-passing FP16 projection with FP32 accumulation."""

import triton
import triton.language as tl


# (output columns, reduction length): (tile M, tile N, tile K, warps, stages)
_CONFIGS = {(6144, 4096): (32, 64, 64, 4, 3)}


@triton.jit
def _projection(
    A, B, C, M,
    STRIDE_AM: tl.constexpr, STRIDE_AK: tl.constexpr,
    STRIDE_BN: tl.constexpr, STRIDE_BK: tl.constexpr,
    STRIDE_CM: tl.constexpr, STRIDE_CN: tl.constexpr,
    K: tl.constexpr, MASK_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)

    a_rows = A + rows.to(tl.int64) * STRIDE_AM
    b_rows = B + cols.to(tl.int64) * STRIDE_BN
    row_mask = (rows < M)[:, None] if MASK_ROWS else None

    # Form the tile in (column, row) order so the dot's leading dimension is 64.
    sums = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    for start in range(0, K, BLOCK_K):
        k = (start + depth).to(tl.int64)
        a_ptrs = a_rows[:, None] + k[None, :] * STRIDE_AK
        b_ptrs = b_rows[:, None] + k[None, :] * STRIDE_BK
        a_slice = tl.load(a_ptrs, mask=row_mask, other=0.0 if MASK_ROWS else None)
        b_slice = tl.load(b_ptrs)
        sums = tl.dot(b_slice, tl.trans(a_slice), sums, out_dtype=tl.float32)

    c_rows = C + rows.to(tl.int64) * STRIDE_CM
    c_ptrs = c_rows[:, None] + cols[None, :].to(tl.int64) * STRIDE_CN
    tl.store(c_ptrs, tl.trans(sums).to(tl.float16), mask=row_mask)


def run(A, B, C):
    m, k = A.shape
    if m == 0:
        return

    n = B.shape[0]
    bm, bn, bk, warps, stages = _CONFIGS[n, k]
    # The fixed output width and reduction length are exact multiples of their tiles.
    grid = (triton.cdiv(m, bm), n // bn)
    _projection[grid](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
        K=k, MASK_ROWS=m % bm != 0,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
