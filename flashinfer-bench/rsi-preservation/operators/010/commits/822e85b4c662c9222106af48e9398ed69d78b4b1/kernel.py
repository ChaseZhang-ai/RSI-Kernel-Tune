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

    a_base = A + rows[:, None].to(tl.int64) * STRIDE_AM
    a_base += depth[None, :].to(tl.int64) * STRIDE_AK
    b_base = B + cols[None, :].to(tl.int64) * STRIDE_BN
    b_base += depth[:, None].to(tl.int64) * STRIDE_BK

    row_mask = (rows < M)[:, None] if MASK_ROWS else None
    sums = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for step in range(K // BLOCK_K):
        start = (step * BLOCK_K).to(tl.int64)
        a_slice = tl.load(a_base + start * STRIDE_AK, mask=row_mask,
                          other=0.0 if MASK_ROWS else None)
        b_slice = tl.load(b_base + start * STRIDE_BK)
        sums = tl.dot(a_slice, b_slice, sums, out_dtype=tl.float32)

    c_offsets = rows[:, None].to(tl.int64) * STRIDE_CM + cols[None, :].to(tl.int64) * STRIDE_CN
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
        K=k, MASK_ROWS=m % bm != 0,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
