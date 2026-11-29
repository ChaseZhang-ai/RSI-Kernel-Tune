"""Destination-passing FP16 GEMM using Blackwell tensor cores."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


_EXPLICIT_TMEM_LAYOUT = gl.constexpr(hasattr(blackwell, "get_tmem_reg_layout"))

# Tile M/N/K, warps, stages.
_STRIDED_CONFIG = (32, 64, 64, 4, 3)

# Exact M -> (columns per CTA, warps).
_VECTOR_CONFIGS = {1: (4, 8), 2: (2, 4)}

# Maximum M -> (tile M/N/K, K partitions, warps, stages).
_SMALL_CONFIGS = {
    16: (16, 16, 128, 8, 4, 3),
    32: (32, 16, 128, 8, 8, 3),
}

# M regime -> (tile M/N/K, operand stages, accumulator slots, write-back warps,
#              persistent grid, row group, epilogue width).
_WIDE_CONFIGS = {
    192: (64, 64, 128, 5, 1, 4, False, 1, 64),
    512: (128, 64, 128, 4, 2, 4, True, 1, 64),
    1024: (128, 128, 64, 6, 2, 4, True, 1, 128),
    None: (128, 256, 64, 4, 2, 4, True, 8, 32),
}


# The producer, MMA consumer, and store warps adapt this repository's FlashInfer
# 010 GEMM. The grouped schedule and sliced epilogue draw on FlashInfer 011.
# Tile residency and staged barriers follow the repository's H100 GEMM.
# https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/blob/main/kernels/gemm/gemm_fp16/h100/kernel.py
# The small-M split-K experiments draw on QianQu's CompoundingKernel Explorer.
# https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/006_gemm_n2048_k4096


@gluon.jit
def _coordinates(tile, tiles_m, TILES_N: gl.constexpr, GROUP: gl.constexpr):
    if GROUP == 1:
        return tile // TILES_N, tile % TILES_N
    group_begin = tile // (GROUP * TILES_N) * GROUP
    group_size = gl.minimum(tiles_m - group_begin, GROUP)
    within = tile % (GROUP * TILES_N)
    return group_begin + within % group_size, within // group_size


@gluon.jit
def _read_tiles(a, b, a_ring, b_ring, load_free, load_ready,
                TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                STAGES: gl.constexpr, GROUP: gl.constexpr):
    tiles_n: gl.constexpr = 2048 // TN
    tiles_m = gl.cdiv(a.shape[0], TM)
    total = tiles_m * tiles_n
    step = 0
    for tile in range(gl.program_id(0), total, gl.num_programs(0)):
        row, col = _coordinates(tile, tiles_m, tiles_n, GROUP)
        row *= TM
        col *= TN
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
                    STAGES: gl.constexpr, GROUP: gl.constexpr, ACC_STAGES: gl.constexpr):
    tiles_n: gl.constexpr = 2048 // TN
    tiles_m = gl.cdiv(m, TM)
    total = tiles_m * tiles_n
    step = 0
    wave = 0
    for tile in range(gl.program_id(0), total, gl.num_programs(0)):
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
            tcgen05_mma(operand_a, operand_b.permute((1, 0)), out, use_acc=k != 0)
            tcgen05_commit(load_free.index(index))
            step += 1
        tcgen05_commit(acc_ready.index(acc_index))
        wave += 1


@gluon.jit
def _load_fp16(acc, REGISTER_LAYOUT: gl.constexpr):
    if _EXPLICIT_TMEM_LAYOUT:
        values = acc.load(REGISTER_LAYOUT)
    else:
        values = acc.load()
    return values.to(gl.float16)


@gluon.jit
def _write_tiles(c, acc, acc_free, acc_ready, TM: gl.constexpr, TN: gl.constexpr,
                 GROUP: gl.constexpr, ACC_STAGES: gl.constexpr,
                 EPILOGUE: gl.constexpr, REGISTER_LAYOUT: gl.constexpr):
    tiles_n: gl.constexpr = 2048 // TN
    tiles_m = gl.cdiv(c.shape[0], TM)
    total = tiles_m * tiles_n
    temp = gl.allocate_shared_memory(gl.float16, [TM, EPILOGUE], c.layout)
    wave = 0
    for tile in range(gl.program_id(0), total, gl.num_programs(0)):
        row, col = _coordinates(tile, tiles_m, tiles_n, GROUP)
        row *= TM
        col *= TN
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_ready.index(acc_index), acc_phase)
        output = acc.index(acc_index)
        if EPILOGUE == TN:
            values = _load_fp16(output, REGISTER_LAYOUT)
            tma.store_wait(pendings=0)
            temp.store(values)
            mbarrier.arrive(acc_free.index(acc_index), count=1)
            fence_async_shared()
            tma.async_copy_shared_to_global(c, [row, col], temp)
        else:
            for part in gl.static_range(TN // EPILOGUE):
                values = _load_fp16(output.slice(part * EPILOGUE, EPILOGUE), REGISTER_LAYOUT)
                tma.store_wait(pendings=0)
                temp.store(values)
                fence_async_shared()
                tma.async_copy_shared_to_global(c, [row, col + part * EPILOGUE], temp)
            mbarrier.arrive(acc_free.index(acc_index), count=1)
        wave += 1
    tma.store_wait(pendings=0)


@gluon.jit
def _matmul(a, b, c, TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
            STAGES: gl.constexpr, GROUP: gl.constexpr, ACC_STAGES: gl.constexpr, EPILOGUE: gl.constexpr, REGISTER_LAYOUT: gl.constexpr):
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
    layout: gl.constexpr = TensorMemoryLayout([TM, TN], col_stride=1)
    acc = allocate_tensor_memory(gl.float32, [ACC_STAGES, TM, TN], layout)
    gl.warp_specialize([
        (_write_tiles, (c, acc, acc_free, acc_ready, TM, TN, GROUP, ACC_STAGES, EPILOGUE, REGISTER_LAYOUT)),
        (_read_tiles, (a, b, a_ring, b_ring, load_free, load_ready, TM, TN, TK, STAGES, GROUP)),
        (_multiply_tiles, (a.shape[0], a_ring, b_ring, load_free, load_ready,
                           acc, acc_free, acc_ready, TM, TN, TK, STAGES, GROUP, ACC_STAGES)),
    ], [1, 1], [24, 32])


def _desc(tensor, rows, cols):
    shape = [rows, cols]
    layout = gl.NVMMASharedLayout.get_default_for(shape, gl.float16)
    return TensorDescriptor.from_tensor(tensor, shape, layout)


def _launch_tma(A, B, C, config, device_properties):
    tm, tn, tk, stages, acc_stages, warps, persistent, group, part = config
    tiles = triton.cdiv(A.shape[0], tm) * (2048 // tn)
    workers = tiles
    if persistent:
        workers = min(tiles, device_properties.multi_processor_count or tiles)
    register_layout = None
    # Triton 3.6 requires an explicit layout for accumulator loads.
    if hasattr(blackwell, "get_tmem_reg_layout"):
        register_layout = blackwell.get_tmem_reg_layout(
            gl.float32, [tm, part], TensorMemoryLayout([tm, part], col_stride=1), warps,
        )
    _matmul[(workers,)](_desc(A, tm, tk), _desc(B, tn, tk), _desc(C, tm, part),
                       tm, tn, tk, stages, group, acc_stages, part, register_layout, num_warps=warps)


@triton.jit
def _gemv(A, B, C, BN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 4096)
    a = tl.load(A + k).to(tl.float32)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    tl.store(C + n, tl.sum(a[None, :] * b, axis=1))


@triton.jit
def _vector_gemm(A, B, C, M, BN: tl.constexpr, ROWS: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, 4096)
    b = tl.load(B + n[:, None] * 4096 + k[None, :]).to(tl.float32)
    for row in tl.static_range(ROWS):
        a = tl.load(A + row * 4096 + k, row < M, 0).to(tl.float32)
        tl.store(C + row * 2048 + n, tl.sum(a[None, :] * b, axis=1), row < M)


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN,
                  TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    rows = tl.program_id(0) * TM + tl.arange(0, TM)
    cols = tl.program_id(1) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    a_ptr = A + rows[:, None] * AM + k[None, :] * AK
    b_ptr = B + cols[:, None] * BN + k[None, :] * BK
    acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(4096 // TK):
        a = tl.load(a_ptr + step * TK * AK, rows[:, None] < M, 0)
        b = tl.load(b_ptr + step * TK * BK)
        acc = tl.dot(a, b.T, acc)
    tl.store(C + rows[:, None] * CM + cols[None, :] * CN,
             acc.to(tl.float16), rows[:, None] < M)


@triton.jit
def _small_gemm(A, B, C, M, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                PARTS: tl.constexpr, WEIGHTS_FIRST: tl.constexpr):
    # The batched dot assigns eight disjoint K ranges to work within one CTA.
    # Reduce in FP32 before the sole FP16 store to the destination.
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, PARTS)[:, None] * (4096 // PARTS) + tl.arange(0, BK)[None, :]
    a_ptr = A + rows[None, :, None] * 4096 + ks[:, None, :]
    b_ptr = B + cols[None, :, None] * 4096 + ks[:, None, :]
    if WEIGHTS_FIRST:
        acc = tl.full((PARTS, BN, BM), 0, tl.float32)
    else:
        acc = tl.full((PARTS, BM, BN), 0, tl.float32)
    for step in range(4096 // (BK * PARTS)):
        a = tl.load(a_ptr + BK * step, rows[None, :, None] < M, 0)
        b = tl.load(b_ptr + BK * step)
        if WEIGHTS_FIRST:
            acc = tl.dot(b, a.permute(0, 2, 1), acc)
        else:
            acc = tl.dot(a, b.permute(0, 2, 1), acc)
    value = tl.sum(acc, axis=0)
    if WEIGHTS_FIRST:
        value = value.T
    tl.store(C + rows[:, None] * 2048 + cols[None, :],
             value.to(tl.float16), rows[:, None] < M)


def _launch_strided(A, B, C, m):
    tm, tn, tk, warps, stages = _STRIDED_CONFIG
    _strided_gemm[(triton.cdiv(m, tm), 2048 // tn)](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(), tm, tn, tk,
        num_warps=warps, num_stages=stages,
    )


def run(A, B, C):
    m = A.shape[0]
    if m == 0:
        return
    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):
        _launch_strided(A, B, C, m)
    elif m == 1:
        columns, warps = _VECTOR_CONFIGS[m]
        _gemv[(2048 // columns,)](A, B, C, columns, num_warps=warps)
    elif m == 2:
        columns, warps = _VECTOR_CONFIGS[m]
        _vector_gemm[(2048 // columns,)](A, B, C, m, columns, m, num_warps=warps)
    elif m <= 32:
        weights_first = m <= 16
        tm, tn, tk, parts, warps, stages = _SMALL_CONFIGS[16 if weights_first else 32]
        _small_gemm[(1, 2048 // tn)](
            A, B, C, m, tm, tn, tk, parts, weights_first, num_warps=warps, num_stages=stages,
        )
    else:
        properties = torch.cuda.get_device_properties(A.device)
        if properties.major < 10:
            _launch_strided(A, B, C, m)
        else:
            regime = 192 if m <= 192 else 512 if m <= 512 else 1024 if m <= 1024 else None
            _launch_tma(A, B, C, _WIDE_CONFIGS[regime], properties)
