# SPDX-License-Identifier: Apache-2.0
"""Single-launch FP16 GEMM with FP32 accumulation and a caller-owned output."""

import os

import torch
import triton
import triton.language as tl


# Last row count in the regime -> (tile_m, tile_n, tile_k, warps, stages).
_CONFIGS = {
    1: (1, 2, 8192, 8, 1),
    128: (16, 16, 64, 4, 3),
    1024: (32, 64, 128, 4, 3),
    None: (128, 128, 64, 4, 3),
}


@triton.jit
def _gemv(
    A, B, C, N: tl.constexpr, K: tl.constexpr,
    AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CN: tl.constexpr,
    TN: tl.constexpr, TK: tl.constexpr,
):
    tl.static_assert(K <= TK)
    cols = tl.program_id(0) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    a = tl.load(A + k * AK, k < K, other=0).to(tl.float32)
    b = tl.load(
        B + cols[:, None] * BN + k[None, :] * BK,
        (cols[:, None] < N) & (k[None, :] < K),
        other=0,
    ).to(tl.float32)
    result = tl.sum(a[None, :] * b, axis=1)
    tl.store(C + cols * CN, result.to(tl.float16), cols < N)


@triton.jit
def _write_tile(
    A, B, C, m, row_tile, col_tile, N: tl.constexpr, K: tl.constexpr,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    CM: tl.constexpr, CN: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
):
    rows = row_tile * TM + tl.arange(0, TM)
    cols = col_tile * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    a_ptrs = A + rows[:, None] * AM + k[None, :] * AK
    b_ptrs = B + cols[:, None] * BN + k[None, :] * BK
    valid_rows = rows < m
    valid_cols = cols < N

    acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(tl.cdiv(K, TK)):
        if K % TK == 0:
            a = tl.load(a_ptrs, valid_rows[:, None], other=0)
            b = tl.load(b_ptrs, valid_cols[:, None], other=0)
        else:
            valid_k = step * TK + k < K
            a = tl.load(a_ptrs, valid_rows[:, None] & valid_k[None, :], other=0)
            b = tl.load(b_ptrs, valid_cols[:, None] & valid_k[None, :], other=0)
        acc = tl.dot(a, tl.trans(b), acc)
        a_ptrs += TK * AK
        b_ptrs += TK * BK

    tl.store(
        C + rows[:, None] * CM + cols[None, :] * CN,
        acc.to(tl.float16),
        valid_rows[:, None] & valid_cols[None, :],
    )


@triton.jit
def _gemm(
    A, B, C, m, N: tl.constexpr, K: tl.constexpr,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    CM: tl.constexpr, CN: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
):
    _write_tile(
        A, B, C, m, tl.program_id(1), tl.program_id(0), N, K,
        AM, AK, BN, BK, CM, CN, TM, TN, TK,
    )


@triton.jit
def _persistent_gemm(
    A, B, C, m, N: tl.constexpr, K: tl.constexpr,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    CM: tl.constexpr, CN: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
):
    tiles_n: tl.constexpr = tl.cdiv(N, TN)
    tiles = tl.cdiv(m, TM) * tiles_n
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        _write_tile(
            A, B, C, m, tile // tiles_n, tile % tiles_n, N, K,
            AM, AK, BN, BK, CM, CN, TM, TN, TK,
        )


def run(A, B, C):
    m, k = A.shape
    n = B.shape[0]
    if m == 0 or n == 0:
        return

    if m == 1:
        _, tn, tk, warps, stages = _CONFIGS[1]
        _gemv[(triton.cdiv(n, tn),)](
            A, B, C, n, k, A.stride(1), *B.stride(), C.stride(1), tn, tk,
            num_warps=warps, num_stages=stages,
        )
        return

    regime = 128 if m <= 128 else 1024 if m <= 1024 else None
    tm, tn, tk, warps, stages = _CONFIGS[regime]
    tiles_n = triton.cdiv(n, tn)
    tiles_m = triton.cdiv(m, tm)
    if regime is None:
        sm_count = torch.cuda.get_device_properties(A.device).multi_processor_count
        sm_limit = int(os.environ.get("FK_TARGET_SMS", sm_count))
        grid = (min(tiles_n * tiles_m, sm_limit, sm_count),)
        kernel = _persistent_gemm
    else:
        grid = (tiles_n, tiles_m)
        kernel = _gemm
    kernel[grid](
        A, B, C, m, n, k, *A.stride(), *B.stride(), *C.stride(), tm, tn, tk,
        num_warps=warps, num_stages=stages,
    )
