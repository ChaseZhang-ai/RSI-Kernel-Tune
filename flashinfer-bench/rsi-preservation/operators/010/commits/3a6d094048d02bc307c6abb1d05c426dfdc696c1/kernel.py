"""Destination-passing FP16 GEMM using Blackwell tensor cores."""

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


# Dense launch settings keyed by (tile M, tile N, tile K).
# Values are (operand stages, swap operands, accumulator slots, epilogue warps).
_DENSE_CONFIGS = {
    (16, 64, 256): (3, True, 1, 4),
    (32, 64, 256): (3, True, 1, 4),
    (64, 64, 256): (3, True, 1, 4),
    (128, 64, 128): (4, True, 1, 4),
    (64, 128, 128): (4, False, 2, 4),
    (128, 128, 128): (3, False, 2, 4),
    (128, 256, 64): (3, False, 2, 4),
}
_STRIDED_CONFIG = tl.constexpr((32, 64, 64, 4, 3))
_GEMV_CONFIG = tl.constexpr((4, 8))


# The producer/MMA/epilogue partitioning follows the Triton Gluon tutorial.
# https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py
# Swapped operands for small M follow QianQu and the CompoundingKernel Explorer.
# https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/010_gemm_n6144_k4096
# Tile residency and staging draw on RSI-Kernel-Tune's H100 GEMM.
# https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/blob/main/kernels/gemm/gemm_fp16/h100/kernel.py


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
            tcgen05_commit(load_free.index(index))
            step += 1
        tcgen05_commit(acc_ready.index(acc_index))
        wave += 1


@gluon.jit
def _write_tiles(c, acc, acc_free, acc_ready, TM: gl.constexpr, TN: gl.constexpr,
                 WORKERS: gl.constexpr, SWAP: gl.constexpr, ACC_STAGES: gl.constexpr):
    tiles_n: gl.constexpr = 6144 // TN
    total = gl.cdiv(c.shape[0], TM) * tiles_n
    temp = gl.allocate_shared_memory(gl.float16, [TM, TN], c.layout)
    wave = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        row = tile // tiles_n * TM
        col = tile % tiles_n * TN
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_ready.index(acc_index), acc_phase)
        fragment = acc.index(acc_index)
        reg_layout: gl.constexpr = get_tmem_reg_layout(
            gl.float32, fragment.shape, fragment.layout, gl.num_warps(),
        )
        values = fragment.load(reg_layout).to(gl.float16)
        tma.store_wait(pendings=0)
        if SWAP:
            temp.store(values.permute((1, 0)))
        else:
            temp.store(values)
        mbarrier.arrive(acc_free.index(acc_index), count=1)
        fence_async_shared()
        tma.async_copy_shared_to_global(c, [row, col], temp)
        wave += 1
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


def _launch(A, B, C, tm, tn, tk):
    stages, swap, acc_stages, num_warps = _DENSE_CONFIGS[tm, tn, tk]
    properties = torch.cuda.get_device_properties(A.device)
    tiles = triton.cdiv(A.shape[0], tm) * (6144 // tn)
    workers = min(tiles, getattr(properties, "multi_processor_count", tiles))
    _matmul[(workers,)](_desc(A, tm, tk), _desc(B, tn, tk), _desc(C, tm, tn),
                       tm, tn, tk, stages, workers, swap, acc_stages, num_warps=num_warps)


@triton.jit
def _gemv(A, B, C):
    columns: tl.constexpr = _GEMV_CONFIG[0]
    n = tl.program_id(0) * columns + tl.arange(0, columns)
    k = tl.arange(0, 4096)
    a = tl.load(A + k).to(tl.float32)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    tl.store(C + n, tl.sum(a[None, :] * b, axis=1))


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN):
    tm: tl.constexpr = _STRIDED_CONFIG[0]
    tn: tl.constexpr = _STRIDED_CONFIG[1]
    tk: tl.constexpr = _STRIDED_CONFIG[2]
    rows = tl.program_id(0) * tm + tl.arange(0, tm)
    cols = tl.program_id(1) * tn + tl.arange(0, tn)
    k = tl.arange(0, tk)
    a = A + rows[:, None] * AM + k[None, :] * AK
    b = B + cols[:, None] * BN + k[None, :] * BK
    acc = tl.full((tm, tn), 0, tl.float32)
    for step in range(4096 // tk):
        av = tl.load(a + step * tk * AK, rows[:, None] < M, 0)
        bv = tl.load(b + step * tk * BK)
        acc = tl.dot(av, tl.trans(bv), acc)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN, acc, rows[:, None] < M)


def run(A, B, C):
    m = A.shape[0]
    if m == 0:
        return
    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):
        tm, tn, _, num_warps, num_stages = _STRIDED_CONFIG.value
        _strided_gemm[(triton.cdiv(m, tm), 6144 // tn)](
            A, B, C, m, *A.stride(), *B.stride(), *C.stride(),
            num_warps=num_warps, num_stages=num_stages,
        )
        return
    if m == 1:
        columns, num_warps = _GEMV_CONFIG.value
        _gemv[(6144 // columns,)](A, B, C, num_warps=num_warps)
        return

    if m <= 64:
        tm = max(16, triton.next_power_of_2(m))
        _launch(A, B, C, tm, 64, 256)
    elif m <= 128:
        _launch(A, B, C, 128, 64, 128)
    elif m <= 192:
        _launch(A, B, C, 64, 128, 128)
    elif 2048 < m <= 2560 or m >= 4096:
        _launch(A, B, C, 128, 256, 64)
    else:
        _launch(A, B, C, 128, 128, 128)
