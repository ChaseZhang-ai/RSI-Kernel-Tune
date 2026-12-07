"""Destination-passing FP16 projection with FP32 accumulation."""

import triton
import triton.language as tl


# (output columns, reduction length): (tile M, tile N, tile K, warps, stages)
_CONFIGS = {(6144, 4096): (32, 64, 64, 4, 3)}


@triton.jit
def _projection(
    A, B, C, M,
    stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
    N: tl.constexpr, K: tl.constexpr, PACKED: tl.constexpr, MASK_ROWS: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)

    a_row_stride = K if PACKED else stride_am
    b_row_stride = K if PACKED else stride_bn
    a_k_stride = 1 if PACKED else stride_ak
    b_k_stride = 1 if PACKED else stride_bk
    c_row_stride = N if PACKED else stride_cm
    c_col_stride = 1 if PACKED else stride_cn

    a_rows = A + rows.to(tl.int64) * a_row_stride
    b_rows = B + cols.to(tl.int64) * b_row_stride
    a_base = a_rows[:, None] + (depth.to(tl.int64) * a_k_stride)[None, :]
    b_base = b_rows[None, :] + (depth.to(tl.int64) * b_k_stride)[:, None]

    row_mask = (rows < M)[:, None] if MASK_ROWS else None
    sums = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for step in range(K // BLOCK_K):
        start = (step * BLOCK_K).to(tl.int64)
        a_slice = tl.load(a_base + start * a_k_stride, mask=row_mask,
                          other=0.0 if MASK_ROWS else None)
        b_slice = tl.load(b_base + start * b_k_stride)
        sums = tl.dot(a_slice, b_slice, sums, out_dtype=tl.float32)

    c_offsets = rows[:, None].to(tl.int64) * c_row_stride + cols[None, :].to(tl.int64) * c_col_stride
    tl.store(C + c_offsets, sums.to(tl.float16), mask=row_mask)


def run(A, B, C):
    m, k = A.shape
    if m == 0:
        return

    n = B.shape[0]
    bm, bn, bk, warps, stages = _CONFIGS[n, k]
    a_strides, b_strides, c_strides = A.stride(), B.stride(), C.stride()
    packed = a_strides == b_strides == (k, 1) and c_strides == (n, 1)
    # The fixed output width and reduction length are exact multiples of their tiles.
    grid = (triton.cdiv(m, bm), n // bn)
    _projection[grid](
        A, B, C, m, *a_strides, *b_strides, *c_strides,
        N=n, K=k, PACKED=packed, MASK_ROWS=m % bm != 0,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
