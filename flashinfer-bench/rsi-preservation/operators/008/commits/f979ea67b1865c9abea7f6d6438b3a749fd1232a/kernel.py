"""Destination-passing FP16 GEMM with FP32 accumulation."""

import os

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
_UPPER_GEMM = (256, 64, 64, 3, 2, 4, 1)
_LARGE_GEMM = (128, 128, 64, 1, 4, 4, 8)
_GEMV_CONFIG = (2, 2048, 1, 4)
_REDUCE_CONFIGS = {2: (256, 1, 4), 3: (1024, 1, 4)}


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
    split = tl.program_id(1)
    split_tiles: tl.constexpr = K // (SPLITS * TK)
    extra_tiles: tl.constexpr = (K // TK) % SPLITS
    if extra_tiles:
        first_k = (split * split_tiles + tl.minimum(split, extra_tiles)) * TK
        steps = split_tiles + (split < extra_tiles).to(tl.int32)
    else:
        first_k = split * (K // SPLITS)
        steps = split_tiles
    k = first_k + tl.arange(0, TK)
    a_ptr = A + rows[:, None] * AM + k[None, :] * AK
    b_ptr = B + cols[:, None] * BN + k[None, :] * BK

    if SPLITS > 1:
        acc = tl.full((TN, TM), 0, tl.float32)
    else:
        acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(steps):
        a = tl.load(a_ptr + step * TK * AK, rows[:, None] < M, other=0)
        b = tl.load(b_ptr + step * TK * BK)
        if SPLITS > 1:
            acc = tl.dot(b, tl.trans(a), acc)
        else:
            acc = tl.dot(a, tl.trans(b), acc)

    if SPLITS > 1:
        plane = Out + split * M * N
        tl.store(plane + cols[:, None] + rows[None, :] * N, acc, rows[None, :] < M)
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
    CM: tl.constexpr, CN: tl.constexpr, N: tl.constexpr,
    SPLITS: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.load(Partials + offsets)
    for split in tl.static_range(1, SPLITS):
        total += tl.load(Partials + split * M * N + offsets)
    dest = C + (offsets // N) * CM + (offsets % N) * CN
    tl.store(dest, total)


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

    config = next((cfg for limit, cfg in _GEMM_CONFIGS if m <= limit), _LARGE_GEMM)
    if 128 < m <= 256:
        tm, tn, _, splits, _, _, _ = config
        device_sms = torch.cuda.get_device_properties(A.device).multi_processor_count
        try:
            target_sms = int(os.environ.get("FK_TARGET_SMS", device_sms))
        except ValueError:
            target_sms = device_sms
        target_sms = min(target_sms, device_sms) if target_sms > 0 else device_sms
        if triton.cdiv(m, tm) * (_N // tn) * splits < target_sms:
            config = _UPPER_GEMM
    tm, tn, tk, splits, stages, warps, group = config
    if splits > 1:
        out = torch.empty((splits, m, _N), device=A.device, dtype=torch.float32)
        out_strides = (_N, 1)
    else:
        out = C
        out_strides = C.stride()

    grid = (triton.cdiv(m, tm) * (_N // tn), splits)
    _gemm[grid](
        A, B, out, m, *A.stride(), *B.stride(), *out_strides,
        _N, _K, tm, tn, tk, splits, group, num_warps=warps, num_stages=stages,
    )
    if splits > 1:
        block, stages, warps = _REDUCE_CONFIGS[splits]
        _sum_partials[(m * (_N // block),)](
            out, C, m, *C.stride(), _N, splits, block, num_warps=warps, num_stages=stages,
        )
