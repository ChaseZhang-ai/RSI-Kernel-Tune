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
    N: tl.constexpr, K: tl.constexpr, MASK_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K).to(tl.int64)

    a_tile = A + rows[:, None].to(tl.int64) * STRIDE_AM + depth[None, :] * STRIDE_AK
    b_tile = B + cols[:, None].to(tl.int64) * STRIDE_BN + depth[None, :] * STRIDE_BK
    valid_rows = (rows < M)[:, None] if MASK_ROWS else None
    valid_cols = (cols < N)[:, None] if N % BLOCK_N else None

    # Form the tile in (column, row) order so the dot's leading dimension is 64.
    sums = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    for step in range(tl.cdiv(K, BLOCK_K)):
        start = step.to(tl.int64) * BLOCK_K
        a_ptrs = a_tile + start * STRIDE_AK
        b_ptrs = b_tile + start * STRIDE_BK
        if K % BLOCK_K:
            valid_depth = (start + depth < K)[None, :]
            a_mask = valid_rows & valid_depth if MASK_ROWS else valid_depth
            b_mask = valid_cols & valid_depth if N % BLOCK_N else valid_depth
        else:
            a_mask = valid_rows
            b_mask = valid_cols
        a_slice = tl.load(a_ptrs, mask=a_mask, other=0.0 if MASK_ROWS or K % BLOCK_K else None)
        b_slice = tl.load(b_ptrs, mask=b_mask, other=0.0 if N % BLOCK_N or K % BLOCK_K else None)
        sums = tl.dot(b_slice, tl.trans(a_slice), sums, out_dtype=tl.float32)

    c_rows = C + rows.to(tl.int64) * STRIDE_CM
    c_ptrs = c_rows[:, None] + cols[None, :].to(tl.int64) * STRIDE_CN
    if N % BLOCK_N:
        col_mask = tl.trans(valid_cols)
        output_mask = valid_rows & col_mask if MASK_ROWS else col_mask
    else:
        output_mask = valid_rows
    tl.store(c_ptrs, tl.trans(sums).to(tl.float16), mask=output_mask)


def run(A, B, C):
    m, k = A.shape
    if m == 0:
        return

    n = B.shape[0]
    bm, bn, bk, warps, stages = _CONFIGS[n, k]
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _projection[grid](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
        N=n, K=k, MASK_ROWS=m % bm != 0,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
