"""Destination-passing FP16 GEMM using Blackwell tensor cores."""

import os
from bisect import bisect_left

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    get_tmem_reg_layout,
    tcgen05_commit,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


_STRIDED_CONFIG = (32, 64, 64, 4, 3)
_SINGLE_ROW_CONFIG = (4, 8, 3)
_PERSISTENT_WARPS = 4
_PERSISTENT_COMPILER_STAGES = 3

# Upper bounds on M, followed by the open-ended regime in the config table.
# Each config is (TM, TN, TK, operand slots, swap operands, accumulator slots).
_PERSISTENT_M_BOUNDS = (16, 32, 64, 128, 192, 2048, 2560, 4095)
_REGULAR_TILE = (128, 128, 128, 3, False, 2)
_WIDE_TILE = (128, 256, 64, 3, False, 2)
_PERSISTENT_CONFIGS = (
    (16, 64, 256, 3, True, 1),
    (32, 64, 256, 3, True, 1),
    (64, 64, 256, 3, True, 1),
    (128, 64, 128, 4, True, 1),
    (64, 128, 128, 4, False, 2),
    _REGULAR_TILE,
    _WIDE_TILE,
    _REGULAR_TILE,
    _WIDE_TILE,
)


# The producer/MMA/epilogue partitioning follows the Triton Gluon tutorial.
# https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py
# Swapped operands for small M follow QianQu and the CompoundingKernel Explorer.
# https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/010_gemm_n6144_k4096
# Tile residency and staging draw on RSI-Kernel-Tune's H100 GEMM.
# https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/blob/main/kernels/gemm/gemm_fp16/h100/kernel.py

# Keep the operand beat counter across output tiles. For either ring, wait on
# the current generation for ready and the opposite parity for the previous
# consumer's release. Initialization admits the first use of every free slot.


@gluon.jit
def _read_tiles(a, b, a_ring, b_ring, load_free, load_ready,
                TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                STAGES: gl.constexpr, WORKERS: gl.constexpr):
    tiles_n: gl.constexpr = 6144 // TN
    total = gl.cdiv(a.shape[0], TM) * tiles_n
    step = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        row = tile // tiles_n * TM
        col = tile % tiles_n * TN
        for k in range(4096 // TK):
            index = step % STAGES
            phase = step // STAGES & 1
            mbarrier.wait(load_free.index(index), phase ^ 1)
            ready = load_ready.index(index)
            mbarrier.expect(ready, (TM + TN) * TK * 2)
            tma.async_copy_global_to_shared(a, [row, k * TK], ready, a_ring.index(index))
            tma.async_copy_global_to_shared(b, [col, k * TK], ready, b_ring.index(index))
            step += 1


@gluon.jit
def _multiply_tiles(m, a_ring, b_ring, load_free, load_ready, acc, acc_free, acc_ready,
                    TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                    STAGES: gl.constexpr, WORKERS: gl.constexpr, SWAP: gl.constexpr,
                    ACC_STAGES: gl.constexpr):
    total = gl.cdiv(m, TM) * (6144 // TN)
    step = 0
    wave = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_free.index(acc_index), acc_phase ^ 1)
        out = acc.index(acc_index)
        for k in range(4096 // TK):
            index = step % STAGES
            phase = step // STAGES & 1
            mbarrier.wait(load_ready.index(index), phase)
            operand_a = a_ring.index(index)
            operand_b = b_ring.index(index)
            if SWAP:
                tcgen05_mma(operand_b, operand_a.permute((1, 0)), out, use_acc=k != 0)
            else:
                tcgen05_mma(operand_a, operand_b.permute((1, 0)), out, use_acc=k != 0)
            # Release each operand slot after its MMA retires.
            tcgen05_commit(load_free.index(index))
            step += 1
        # Publish the accumulator only after the final MMA retires.
        tcgen05_commit(acc_ready.index(acc_index))
        wave += 1


@gluon.jit
def _write_tiles(c, acc, acc_free, acc_ready, TM: gl.constexpr, TN: gl.constexpr,
                 WORKERS: gl.constexpr, SWAP: gl.constexpr, ACC_STAGES: gl.constexpr):
    tiles_n: gl.constexpr = 6144 // TN
    total = gl.cdiv(c.shape[0], TM) * tiles_n
    mm: gl.constexpr = TN if SWAP else TM
    nn: gl.constexpr = TM if SWAP else TN
    register_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32, [mm, nn], acc.layout, gl.num_warps()
    )
    temp = gl.allocate_shared_memory(gl.float16, [TM, TN], c.layout)
    wave = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        row = tile // tiles_n * TM
        col = tile % tiles_n * TN
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_ready.index(acc_index), acc_phase)
        # Reload and convert before waiting for the previous TMA store. That
        # wait guards the single shared store face, which is overwritten below.
        values = acc.index(acc_index).load(register_layout).to(gl.float16)
        tma.store_wait(pendings=0)
        if SWAP:
            temp.store(values.permute((1, 0)))
        else:
            temp.store(values)
        # The staged FP16 tile owns the store payload. MMA can reuse TMEM now.
        mbarrier.arrive(acc_free.index(acc_index), count=1)
        fence_async_shared()
        tma.async_copy_shared_to_global(c, [row, col], temp)
        wave += 1
    # Keep the shared store face valid until the final store finishes reading it.
    tma.store_wait(pendings=0)


@gluon.jit
def _matmul(a, b, c, TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
            STAGES: gl.constexpr, WORKERS: gl.constexpr, SWAP: gl.constexpr,
            ACC_STAGES: gl.constexpr):
    a_ring = gl.allocate_shared_memory(gl.float16, [STAGES, TM, TK], a.layout)
    b_ring = gl.allocate_shared_memory(gl.float16, [STAGES, TN, TK], b.layout)
    load_free = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    load_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    acc_free = gl.allocate_shared_memory(gl.int64, [ACC_STAGES, 1], mbarrier.MBarrierLayout())
    acc_ready = gl.allocate_shared_memory(gl.int64, [ACC_STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(load_free.index(i), count=1)
        mbarrier.init(load_ready.index(i), count=1)
    for i in gl.static_range(ACC_STAGES):
        mbarrier.init(acc_free.index(i), count=1)
        mbarrier.init(acc_ready.index(i), count=1)
    mm: gl.constexpr = TN if SWAP else TM
    nn: gl.constexpr = TM if SWAP else TN
    layout: gl.constexpr = TensorMemoryLayout([mm, nn], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [ACC_STAGES, mm, nn], layout)
    gl.warp_specialize([
        (_write_tiles, (c, acc, acc_free, acc_ready, TM, TN, WORKERS, SWAP, ACC_STAGES)),
        (_read_tiles, (a, b, a_ring, b_ring, load_free, load_ready, TM, TN, TK, STAGES, WORKERS)),
        (_multiply_tiles, (a.shape[0], a_ring, b_ring, load_free, load_ready,
                           acc, acc_free, acc_ready, TM, TN, TK, STAGES, WORKERS, SWAP, ACC_STAGES)),
    ], [1, 1], [24, 32])


def _desc(tensor, rows, cols):
    shape = [rows, cols]
    layout = gl.NVMMASharedLayout.get_default_for(shape, gl.float16)
    return TensorDescriptor.from_tensor(tensor, shape, layout)


def _launch(A, B, C, tm, tn, tk, stages, swap, acc_stages):
    effective_sms = torch.cuda.get_device_properties(A.device).multi_processor_count
    try:
        target_sms = int(os.getenv("FK_TARGET_SMS", "0"))
    except ValueError:
        target_sms = 0
    if target_sms > 0:
        effective_sms = min(effective_sms, target_sms)
    tiles = triton.cdiv(A.shape[0], tm) * (6144 // tn)
    workers = min(tiles, effective_sms)
    _matmul[(workers,)](_desc(A, tm, tk), _desc(B, tn, tk), _desc(C, tm, tn),
                       tm, tn, tk, stages, workers, swap, acc_stages,
                       num_warps=_PERSISTENT_WARPS, num_stages=_PERSISTENT_COMPILER_STAGES)


@triton.jit
def _gemv(A, B, C, TN: tl.constexpr):
    n = tl.program_id(0) * TN + tl.arange(0, TN)
    k = tl.arange(0, 4096)
    a = tl.load(A + k).to(tl.float32)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    tl.store(C + n, tl.sum(a[None, :] * b, axis=1))


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN,
                  TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    rows = tl.program_id(0) * TM + tl.arange(0, TM)
    cols = tl.program_id(1) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    a = A + rows[:, None] * AM + k[None, :] * AK
    b = B + cols[:, None] * BN + k[None, :] * BK
    acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(4096 // TK):
        av = tl.load(a + step * TK * AK, rows[:, None] < M, 0)
        bv = tl.load(b + step * TK * BK)
        acc = tl.dot(av, tl.trans(bv), acc)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN, acc, rows[:, None] < M)


def run(A, B, C):
    m = A.shape[0]
    if m == 0:
        return
    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):
        tm, tn, tk, warps, stages = _STRIDED_CONFIG
        _strided_gemm[(triton.cdiv(m, tm), 6144 // tn)](
            A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
            tm, tn, tk, num_warps=warps, num_stages=stages,
        )
        return
    if m == 1:
        tn, warps, stages = _SINGLE_ROW_CONFIG
        _gemv[(6144 // tn,)](A, B, C, tn, num_warps=warps, num_stages=stages)
        return

    config = _PERSISTENT_CONFIGS[bisect_left(_PERSISTENT_M_BOUNDS, m)]
    _launch(A, B, C, *config)
