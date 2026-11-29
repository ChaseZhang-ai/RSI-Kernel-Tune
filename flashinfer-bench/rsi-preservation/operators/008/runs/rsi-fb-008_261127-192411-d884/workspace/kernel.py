"""Destination-passing FP16 GEMM with FP32 accumulation."""

import triton
import triton.language as tl


_N = 4096
_K = 14336

# Upper M bound and (M tile, N tile, K tile, stages, warps, M group).
# Narrow N tiles provide enough independent full-K CTAs even for a single M tile.
_GEMM_CONFIGS = (
    (16, (16, 16, 256, 3, 2, 1)),
    (32, (32, 16, 256, 3, 2, 1)),
    (64, (64, 16, 128, 3, 4, 1)),
    (128, (128, 16, 128, 3, 4, 1)),
    # Pair M tiles for each B tile, with two pipeline stages to fit two CTAs per SM.
    (256, (128, 32, 128, 2, 4, 2)),
)
_LARGE_GEMM = (128, 128, 64, 4, 4, 8)
_GEMV_CONFIG = (2, 2048, 1, 4)


@triton.jit
def _gemm(
    A, B, Out, M,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    OM: tl.constexpr, ON: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    GROUP_M: tl.constexpr,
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
    k = tl.arange(0, TK)
    a_ptr = A + rows[:, None] * AM + k[None, :] * AK
    b_ptr = B + cols[:, None] * BN + k[None, :] * BK

    acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(K // TK):
        a = tl.load(a_ptr + step * TK * AK, rows[:, None] < M, other=0)
        b = tl.load(b_ptr + step * TK * BK)
        acc = tl.dot(a, tl.trans(b), acc)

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

    tm, tn, tk, stages, warps, group = next(
        (config for limit, config in _GEMM_CONFIGS if m <= limit), _LARGE_GEMM
    )
    grid = (triton.cdiv(m, tm) * (_N // tn),)
    _gemm[grid](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
        _N, _K, tm, tn, tk, group, num_warps=warps, num_stages=stages,
    )
