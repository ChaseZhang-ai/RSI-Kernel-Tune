"""Destination-passing FP16 GEMM with FP32 accumulation."""

import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


_N = 4096
_K = 14336

# Upper M bound and (M tile, N tile, K tile, splits, operand stages,
# accumulator slots, launch warps, M group, store width).
_DESCRIPTOR_CONFIGS = (
    (16, (16, 64, 256, 2, 5, 1, 4, 1, 64)),
    (32, (32, 64, 256, 2, 4, 1, 4, 1, 64)),
    (64, (32, 64, 256, 1, 4, 1, 4, 4, 64)),
    (128, (128, 64, 128, 2, 4, 1, 4, 1, 64)),
    (256, (64, 128, 128, 1, 4, 1, 4, 1, 128)),
)
_LARGE_DESCRIPTOR = (128, 256, 64, 1, 4, 2, 4, 4, 64)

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
_REDUCE_CONFIG = (256, 1, 4)


@triton.jit
def _tile_origin(tile, tiles_m, TILES_N: tl.constexpr, GROUP: tl.constexpr):
    if GROUP == 1:
        return tile // TILES_N, tile % TILES_N
    group_size: tl.constexpr = GROUP * TILES_N
    first_m = tile // group_size * GROUP
    live_m = tl.minimum(tiles_m - first_m, GROUP)
    within_group = tile % group_size
    return first_m + within_group % live_m, within_group // live_m


@triton.jit
def _descriptor_gemm(
    A, B, D, M,
    N: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    SPLITS: tl.constexpr, STAGES: tl.constexpr, SLOTS: tl.constexpr,
    GROUP: tl.constexpr, EN: tl.constexpr, SWAP: tl.constexpr,
):
    tiles_m = tl.cdiv(M, TM)
    tiles_n: tl.constexpr = N // TN
    worker = tl.program_id(0)
    workers = tl.num_programs(0)
    if SPLITS > 1:
        row_base = tl.program_id(1) * tiles_m * TM
        k_base = tl.program_id(1) * (K // SPLITS)
    else:
        row_base = 0
        k_base = 0

    # Track the drain tile separately so the warp-specialized loop can
    # advance operand supply independently of the output exchange.
    store_tile = worker - workers
    for tile in tl.range(
        worker, tiles_m * tiles_n, workers, flatten=True,
        warp_specialize=True, disallow_acc_multi_buffer=SLOTS == 1,
    ):
        tile_m, tile_n = _tile_origin(tile, tiles_m, tiles_n, GROUP)
        if SWAP:
            acc = tl.full((TN, TM), 0, tl.float32)
        else:
            acc = tl.full((TM, TN), 0, tl.float32)
        for beat in tl.range(K // (SPLITS * TK), num_stages=STAGES):
            k = k_base + beat * TK
            a = A.load([tile_m * TM, k])
            b = B.load([tile_n * TN, k])
            if SWAP:
                acc = tl.dot(b, a.T, acc)
            else:
                acc = tl.dot(a, b.T, acc)

        store_tile += workers
        out_m, out_n = _tile_origin(store_tile, tiles_m, tiles_n, GROUP)
        row = out_m * TM + row_base
        col = out_n * TN
        if SWAP:
            acc_out = acc.T
        else:
            acc_out = acc

        if EN == TN:
            D.store([row, col], acc_out.to(D.dtype))
        else:
            # Divide the wide accumulator into four consecutive column fragments.
            halves = acc_out.reshape((TM, 2, 2 * EN)).permute((0, 2, 1))
            first, second = tl.split(halves)
            frag_0, frag_1 = tl.split(first.reshape((TM, 2, EN)).permute((0, 2, 1)))
            frag_2, frag_3 = tl.split(second.reshape((TM, 2, EN)).permute((0, 2, 1)))
            D.store([row, col], frag_0.to(D.dtype))
            D.store([row, col + EN], frag_1.to(D.dtype))
            D.store([row, col + 2 * EN], frag_2.to(D.dtype))
            D.store([row, col + 3 * EN], frag_3.to(D.dtype))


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
        plane = Out + tl.program_id(1) * M * N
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
    Partials, C, ROW_PITCH,
    CM: tl.constexpr, CN: tl.constexpr, N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    first = tl.load(Partials + offsets)
    second = tl.load(Partials + ROW_PITCH * N + offsets)
    dest = C + (offsets // N) * CM + (offsets % N) * CN
    tl.store(dest, first + second)


def _launch_descriptor_gemm(A, B, C, m):
    tm, tn, tk, splits, stages, slots, warps, group, en = next(
        (config for limit, config in _DESCRIPTOR_CONFIGS if m <= limit), _LARGE_DESCRIPTOR
    )
    sms = torch.cuda.get_device_properties(A.device).multi_processor_count
    try:
        cap = int(os.environ.get("FK_TARGET_SMS") or 0)
    except ValueError:
        cap = 0
    if cap > 0:
        sms = min(sms, cap)

    tiles_m = triton.cdiv(m, tm)
    row_pitch = tiles_m * tm
    workers = min(tiles_m * (_N // tn), max(1, sms // splits))
    if splits > 1:
        # A full-tile store on the last logical row tile stays inside its plane.
        out = torch.empty((splits * row_pitch, _N), device=C.device, dtype=torch.float32)
    else:
        out = C

    _descriptor_gemm[(workers, splits)](
        TensorDescriptor.from_tensor(A, [tm, tk]),
        TensorDescriptor.from_tensor(B, [tn, tk]),
        TensorDescriptor.from_tensor(out, [tm, en]),
        m, _N, _K, tm, tn, tk, splits, stages, slots, group, en, m <= 128,
        num_warps=warps, num_stages=stages,
    )
    if splits > 1:
        block, stages, warps = _REDUCE_CONFIG
        _sum_partials[(m * (_N // block),)](
            out, C, row_pitch, *C.stride(), _N, block, num_warps=warps, num_stages=stages,
        )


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

    if all(tensor.is_contiguous() and tensor.data_ptr() % 16 == 0 for tensor in (A, B, C)):
        _launch_descriptor_gemm(A, B, C, m)
        return

    tm, tn, tk, splits, stages, warps, group = next(
        (config for limit, config in _GEMM_CONFIGS if m <= limit), _LARGE_GEMM
    )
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
        block, stages, warps = _REDUCE_CONFIG
        _sum_partials[(m * (_N // block),)](
            out, C, m, *C.stride(), _N, block, num_warps=warps, num_stages=stages,
        )
