"""Destination-passing FP16 GEMM with FP32 accumulation."""

import os
from functools import partial
from threading import RLock

import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir, passes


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
_MID_M_FOUR_SPLITS = (256, 64, 64, 4, 2, 4, 1)
_K_UNROLL_BY_M_TILE = {256: 2}
_GEMV_CONFIG = (2, 2048, 1, 4)
_REDUCE_CONFIGS = {2: (256, 1, 4), 4: (1024, 1, 4)}
_PAIRED_GEMM = "_gemm_upper_paired"
_GEMM_COMPILE_LOCK = RLock()


def _gemm_symbol(specialization):
    if specialization.constants.get("K_UNROLL") == 2:
        return _PAIRED_GEMM
    return "_gemm"


def _unroll_after_pipeline(previous_hook, backend, stages, options, language, capability):
    if previous_hook is not None:
        previous_hook(backend, stages, options, language, capability)
    lower = stages["ttgir"]

    def lower_paired_loop(src, metadata):
        module = lower(src, metadata)
        if module.get_entry_func_name() != _PAIRED_GEMM:
            return module

        # Unroll the scheduled loop so both beats share the existing operand ring.
        factor = ir.builder(module.context).get_int32_attr(2)

        def mark_loop(op):
            if op.get_name() == "scf.for":
                op.get_result(0).set_attr("tt.loop_unroll_factor", factor)

        module.walk(mark_loop)
        pm = ir.pass_manager(module.context)
        passes.ttir.add_loop_unroll(pm)
        passes.common.add_cse(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(module, "unroll_scheduled_gemm_loop")
        return module

    stages["ttgir"] = lower_paired_loop


def _launch_paired_gemm(grid, args, warps, stages, unroll):
    with _GEMM_COMPILE_LOCK:
        runtime = triton.knobs.runtime
        previous_hook = runtime.add_stages_inspection_hook
        runtime.add_stages_inspection_hook = partial(_unroll_after_pipeline, previous_hook)
        try:
            _gemm[grid](*args, unroll, num_warps=warps, num_stages=stages)
        finally:
            runtime.add_stages_inspection_hook = previous_hook


@triton.jit(repr=_gemm_symbol)
def _gemm(
    A, B, Out, M,
    AM: tl.constexpr, AK: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    OM: tl.constexpr, ON: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr,
    SPLITS: tl.constexpr, GROUP_M: tl.constexpr, K_UNROLL: tl.constexpr,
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
        if K_UNROLL == 2:
            # Keep address generation local to each beat of the unrolled loop.
            step = tl.inline_asm_elementwise(
                "mov.u32 $0, $1;", constraints="=r,r", args=[step],
                dtype=tl.int32, is_pure=True, pack=1,
            )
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
    Partials, C, M,
    CM: tl.constexpr, CN: tl.constexpr, N: tl.constexpr,
    BLOCK: tl.constexpr, SPLITS: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane_size = M * N
    first = tl.load(Partials + offsets)
    second = tl.load(Partials + plane_size + offsets)
    total = first + second
    if SPLITS == 4:
        third = tl.load(Partials + 2 * plane_size + offsets)
        fourth = tl.load(Partials + 3 * plane_size + offsets)
        total += third + fourth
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

    tm, tn, tk, splits, stages, warps, group = next(
        (config for limit, config in _GEMM_CONFIGS if m <= limit), _LARGE_GEMM
    )
    if 128 < m <= 256:
        sms = torch.cuda.get_device_properties(A.device).multi_processor_count
        target_sms = int(os.environ.get("FK_TARGET_SMS") or sms)
        if (_N // tn) * splits < min(sms, target_sms):
            tm, tn, tk, splits, stages, warps, group = _MID_M_FOUR_SPLITS

    if splits > 1:
        out = torch.empty((splits, m, _N), device=A.device, dtype=torch.float32)
        out_strides = (_N, 1)
    else:
        out = C
        out_strides = C.stride()

    grid = (triton.cdiv(m, tm) * (_N // tn), splits)
    gemm_args = (
        A, B, out, m, *A.stride(), *B.stride(), *out_strides,
        _N, _K, tm, tn, tk, splits, group,
    )
    unroll = _K_UNROLL_BY_M_TILE.get(tm, 1) if _K // (splits * tk) >= 2 else 1
    if unroll == 2:
        _launch_paired_gemm(grid, gemm_args, warps, stages, unroll)
    else:
        _gemm[grid](*gemm_args, unroll, num_warps=warps, num_stages=stages)
    if splits > 1:
        block, stages, warps = _REDUCE_CONFIGS[splits]
        _sum_partials[(m * (_N // block),)](
            out, C, m, *C.stride(), _N, block, splits,
            num_warps=warps, num_stages=stages,
        )
