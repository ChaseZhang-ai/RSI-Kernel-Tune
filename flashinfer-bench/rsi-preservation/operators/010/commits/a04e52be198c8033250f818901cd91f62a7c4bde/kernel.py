"""Destination-passing FP16 projection with FP32 accumulation."""

import triton
import triton.language as tl


# (output columns, reduction length): (tile M, tile N, tile K, warps, stages)
_CONFIGS = {(6144, 4096): (32, 64, 64, 4, 3)}


@triton.jit
def _projection(
    A, B, C, M,
    stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
    K: tl.constexpr, MASK_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)

    a_rows = A + rows.to(tl.int64) * stride_am
    b_rows = B + cols.to(tl.int64) * stride_bn
    a_depth = depth.to(tl.int64) * stride_ak
    b_depth = depth.to(tl.int64) * stride_bk
    slice_width = tl.full((), BLOCK_K, tl.int64)
    a_step = slice_width * stride_ak
    b_step = slice_width * stride_bk
    a_slice_offset = tl.full((), 0, tl.int64)
    b_slice_offset = tl.full((), 0, tl.int64)

    row_mask = (rows < M)[:, None] if MASK_ROWS else None
    sums = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(K // BLOCK_K):
        a_ptrs = a_rows[:, None] + (a_depth + a_slice_offset)[None, :]
        b_ptrs = b_rows[None, :] + (b_depth + b_slice_offset)[:, None]
        a_slice = tl.load(a_ptrs, mask=row_mask, other=0.0 if MASK_ROWS else None)
        b_slice = tl.load(b_ptrs)
        sums = tl.dot(a_slice, b_slice, sums, out_dtype=tl.float32)
        a_slice_offset += a_step
        b_slice_offset += b_step

    c_offsets = rows[:, None].to(tl.int64) * stride_cm + cols[None, :].to(tl.int64) * stride_cn
    tl.store(C + c_offsets, sums.to(tl.float16), mask=row_mask)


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
        K=k, MASK_ROWS=m % bm != 0, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
