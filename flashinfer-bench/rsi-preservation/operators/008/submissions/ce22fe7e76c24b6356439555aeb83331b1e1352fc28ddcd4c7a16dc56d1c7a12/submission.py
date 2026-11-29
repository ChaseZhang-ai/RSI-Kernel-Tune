"""Destination-passing FP16 GEMM with FP32 accumulation."""

import torch
import triton
import triton.language as tl


_N = 4096
_K = 14336

# Upper M bound and (M tile, N tile, K tile, splits, stages, warps, M group).
# The split path maps B to the left MMA operand to keep small M on tensor cores.
_GEMM_CONFIGS = (
    (16, (16, 64, 128, 2, 3, 4, 1)),
    (32, (32, 64, 128, 2, 3, 4, 1)),
    (64, (64, 64, 128, 2, 3, 4, 1)),
    (128, (128, 64, 64, 2, 4, 4, 1)),
    (256, (256, 64, 64, 2, 3, 4, 1)),
)
_LARGE_GEMM = (128, 128, 64, 1, 4, 4, 8)
_GEMV_CONFIG = (2, 2048, 1, 4)
# Upper M bound and (M tile, N tile, stages, warps) for the split-K merge.
_REDUCE_CONFIGS = (
    (64, (16, 32, 1, 4)),
    (256, (32, 32, 1, 4)),
)


@triton.jit
def _gemm(
    A, B, Out, M,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    OM: tl.constexpr, ON: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    SPLITS: tl.constexpr, GROUP_M: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles_n: tl.constexpr = N // TN
    if GROUP_M == 1:
        tile_m = tile // tiles_n
        tile_n = tile % tiles_n
    else:
        group_width: tl.constexpr = GROUP_M * tiles_n
        first_m = tile // group_width * GROUP_M
        group_m = tl.minimum(tl.cdiv(M, TM) - first_m, GROUP_M)
        tile_m = first_m + (tile % group_width) % group_m
        tile_n = (tile % group_width) // group_m

    rows = tile_m * TM + tl.arange(0, TM)
    cols = tile_n * TN + tl.arange(0, TN)
    k = tl.arange(0, TK) + tl.program_id(1) * (K // SPLITS)
    a_ptr = A + rows[:, None] * AM + k[None, :] * AK
    b_ptr = B + cols[:, None] * BN + k[None, :] * BK

    if SPLITS > 1:
        acc = tl.full((TN, TM), 0, tl.float32)
    else:
        acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(K // (SPLITS * TK)):
        a = tl.load(a_ptr + step * TK * AK, rows[:, None] < M, other=0)
        b = tl.load(b_ptr + step * TK * BK)
        if SPLITS > 1:
            acc = tl.dot(b, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(b), acc)

    if SPLITS > 1:
        # Match the accumulator's contiguous M axis and keep full-width stores.
        plane = Out + tl.program_id(1) * N * ON
        tl.store(plane + cols[:, None] * ON + rows[None, :] * OM, acc)
    else:
        tl.store(Out + rows[:, None] * OM + cols[None, :] * ON, acc, rows[:, None] < M)


@triton.jit
def _gemv(
    A, B, C,
    AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, CN: tl.constexpr,
    K: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
):
    cols = tl.program_id(0) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    acc = tl.full((TN, TK), 0, tl.float32)
    for step in range(K // TK):
        kk = k + step * TK
        a = tl.load(A + kk * AK).to(tl.float32)
        b = tl.load(B + cols[:, None] * BN + kk[None, :] * BK).to(tl.float32)
        acc = tl.fma(b, a[None, :], acc)
    tl.store(C + cols * CN, tl.sum(acc, axis=1))


@triton.jit
def _sum_partials(
    Partials, C, M,
    CM: tl.constexpr, CN: tl.constexpr, N: tl.constexpr, PM: tl.constexpr,
    RM: tl.constexpr, RN: tl.constexpr,
):
    cols = tl.program_id(0) * RN + tl.arange(0, RN)
    rows = tl.program_id(1) * RM + tl.arange(0, RM)
    offsets = cols[:, None] * PM + rows[None, :]
    first = tl.load(Partials + offsets)
    second = tl.load(Partials + N * PM + offsets)
    result = (first + second).to(tl.float16)
    dest = C + rows[None, :] * CM + cols[:, None] * CN
    tl.store(dest, result, rows[None, :] < M)


def run(A, B, C):
    """Write A @ B.T into C on the current stream."""
    m = A.shape[0]
    if m == 0:
        return

    if m == 1:
        tn, tk, stages, warps = _GEMV_CONFIG
        _gemv[(_N // tn,)](
            A, B, C, A.stride(1), *B.stride(), C.stride(1),
            _K, tn, tk, num_warps=warps, num_stages=stages,
        )
        return

    tm, tn, tk, splits, stages, warps, group = next(
        (config for limit, config in _GEMM_CONFIGS if m <= limit), _LARGE_GEMM
    )
    tiles_m = triton.cdiv(m, tm)
    if splits > 1:
        padded_m = tiles_m * tm
        out = torch.empty((splits, _N, padded_m), device=A.device, dtype=torch.float32)
        out_strides = (1, padded_m)
    else:
        out = C
        out_strides = C.stride()

    grid = (tiles_m * (_N // tn), splits)
    _gemm[grid](
        A, B, out, m, *A.stride(), *B.stride(), *out_strides,
        _N, _K, tm, tn, tk, splits, group, num_warps=warps, num_stages=stages,
    )
    if splits > 1:
        rm, rn, stages, warps = next(config for limit, config in _REDUCE_CONFIGS if m <= limit)
        _sum_partials[(_N // rn, triton.cdiv(m, rm))](
            out, C, m, *C.stride(), _N, padded_m, rm, rn,
            num_warps=warps, num_stages=stages,
        )
