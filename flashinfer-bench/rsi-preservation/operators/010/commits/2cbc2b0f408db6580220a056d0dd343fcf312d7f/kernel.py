"""Destination-passing FP16 projection with FP32 accumulation."""

import triton
import triton.language as tl


# (output columns, reduction length): (tile M, tile N, tile K, warps, stages)
_CONFIGS = {(6144, 4096): (32, 64, 64, 4, 3)}


@triton.jit
def _projection(
    A, B, C, M,
    stride_am, stride_ak, stride_bn, stride_bk, stride_cm, stride_cn,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes_k = tl.arange(0, BLOCK_K)

    row_valid = rows < M
    col_valid = cols < N
    a_tile = A + rows[:, None].to(tl.int64) * stride_am
    a_tile = a_tile + lanes_k[None, :].to(tl.int64) * stride_ak
    b_tile = B + cols[None, :].to(tl.int64) * stride_bn
    b_tile = b_tile + lanes_k[:, None].to(tl.int64) * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for slice_id in range(tl.cdiv(K, BLOCK_K)):
        start_k = slice_id * BLOCK_K
        k_valid = (start_k + lanes_k < K) | (K % BLOCK_K == 0)
        left = tl.load(
            a_tile + start_k.to(tl.int64) * stride_ak,
            row_valid[:, None] & k_valid[None, :],
            other=0.0,
        )
        right = tl.load(
            b_tile + start_k.to(tl.int64) * stride_bk,
            k_valid[:, None] & col_valid[None, :],
            other=0.0,
        )
        acc = tl.dot(left, right, acc, out_dtype=tl.float32)

    out = C + rows[:, None].to(tl.int64) * stride_cm + cols[None, :].to(tl.int64) * stride_cn
    tl.store(out, acc.to(tl.float16), row_valid[:, None] & col_valid[None, :])


def run(A, B, C):
    m, k = A.shape
    if m == 0:
        return

    n = B.shape[0]
    bm, bn, bk, warps, stages = _CONFIGS[n, k]
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _projection[grid](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
        N=n, K=k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=warps, num_stages=stages,
    )
