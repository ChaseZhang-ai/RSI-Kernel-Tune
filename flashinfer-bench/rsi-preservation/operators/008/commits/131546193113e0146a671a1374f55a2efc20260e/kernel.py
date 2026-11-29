"""Destination-passing FP16 GEMM using Blackwell tensor cores."""

from bisect import bisect_left

import torch
import triton
import triton.language as tl

try:
    from triton.experimental.gluon import jit as _native_jit, language as gl
    from triton.experimental.gluon.language import NVMMASharedLayout, warp_specialize
    from triton.experimental.gluon.language.nvidia.blackwell import (
        TensorMemoryLayout,
        allocate_tensor_memory,
        tcgen05_commit,
        tcgen05_mma,
    )
    from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
except ImportError:
    _NATIVE_AVAILABLE = False
    gl = tl

    def _native_jit(fn):
        return fn
else:
    _NATIVE_AVAILABLE = True

    try:
        from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
    except ImportError:
        get_tmem_reg_layout = None

    _EXPLICIT_TMEM_LAYOUT = gl.constexpr(get_tmem_reg_layout is not None)


_NATIVE_M_LIMITS = (16, 32, 64, 128, 256)
# TM, TN, TK, supply stages, swapped, accumulator slots, row group, splits, epilogue width.
_NATIVE_CONFIGS = (
    (16, 64, 256, 5, True, 1, 1, 2, 64),
    (32, 64, 256, 4, True, 1, 1, 2, 64),
    (32, 64, 256, 4, True, 1, 4, 1, 64),
    (128, 64, 128, 4, True, 1, 1, 2, 64),
    (64, 128, 128, 4, False, 1, 1, 1, 128),
    (128, 256, 64, 4, False, 2, 4, 1, 64),
)
_NATIVE_LAUNCH = {"num_warps": 4, "num_stages": 3}
_GEMV_CONFIG = (2, 2048, 4, 3)  # TN, TK, warps, stages.
_STRIDED_CONFIG = (32, 64, 64, 4, 3)  # TM, TN, TK, warps, stages.
_REDUCE_CONFIG = (256, 4, 3)  # Block size, warps, stages.
_NATIVE_SHARED_BYTES = {}


# The explicit pipeline is adapted from RSI-Kernel-Tune’s neighboring 010 GEMM.
# It follows the producer/MMA/epilogue partitioning in the Triton Gluon tutorial.
# https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py
# The large GEMM drains the tensor-memory epilogue in subtiles as in Triton's example.
# https://github.com/triton-lang/triton/blob/main/python/examples/gluon/03-matmul-multicta.py
# Swapped operands for small M follow QianQu and the CompoundingKernel Explorer.
# https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/008_gemm_n4096_k14336
# Tile residency and staging draw on RSI-Kernel-Tune's H100 GEMM.
# https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/blob/main/kernels/gemm/gemm_fp16/h100/kernel.py


@_native_jit
def _tile_origin(tile, m, TM: gl.constexpr, TN: gl.constexpr, GROUP: gl.constexpr):
    tiles_n: gl.constexpr = 4096 // TN
    if GROUP == 1:
        return tile // tiles_n * TM, tile % tiles_n * TN
    first = tile // (GROUP * tiles_n) * GROUP
    span = gl.minimum(GROUP, gl.cdiv(m, TM) - first)
    local = tile % (GROUP * tiles_n)
    return (first + local % span) * TM, local // span * TN


@_native_jit
def _read_tiles(a, b, a_ring, b_ring, load_free, load_ready,
                TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                STAGES: gl.constexpr, WORKERS, GROUP: gl.constexpr,
                SPLITS: gl.constexpr):
    tiles_n: gl.constexpr = 4096 // TN
    total = gl.cdiv(a.shape[0], TM) * tiles_n
    step = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        row, col = _tile_origin(tile, a.shape[0], TM, TN, GROUP)
        for k in range(14336 // (TK * SPLITS)):
            index = step % STAGES
            phase = step // STAGES & 1
            mbarrier.wait(load_free.index(index), phase ^ 1)
            ready = load_ready.index(index)
            # Each TMA copy fills its whole FP16 tile, including padded rows.
            mbarrier.expect(ready, (TM + TN) * TK * 2)
            k_offset = (gl.program_id(1) * (14336 // SPLITS)) + k * TK
            tma.async_copy_global_to_shared(a, [row, k_offset], ready, a_ring.index(index))
            tma.async_copy_global_to_shared(b, [col, k_offset], ready, b_ring.index(index))
            step += 1


@_native_jit
def _multiply_tiles(m, a_ring, b_ring, load_free, load_ready, acc, acc_free, acc_ready,
                    TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                    STAGES: gl.constexpr, WORKERS, SWAP: gl.constexpr,
                    ACC_STAGES: gl.constexpr, SPLITS: gl.constexpr):
    total = gl.cdiv(m, TM) * (4096 // TN)
    step = 0
    wave = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_free.index(acc_index), acc_phase ^ 1)
        out = acc.index(acc_index)
        for k in range(14336 // (TK * SPLITS)):
            index = step % STAGES
            phase = step // STAGES & 1
            mbarrier.wait(load_ready.index(index), phase)
            operand_a = a_ring.index(index)
            operand_b = b_ring.index(index)
            if SWAP:
                lhs, rhs = operand_b, operand_a.permute((1, 0))
            else:
                lhs, rhs = operand_a, operand_b.permute((1, 0))
            tcgen05_mma(lhs, rhs, out, use_acc=k != 0, mbarriers=[load_free.index(index)])
            step += 1
        tcgen05_commit(acc_ready.index(acc_index))
        wave += 1


@_native_jit
def _load_accumulator(slot):
    if _EXPLICIT_TMEM_LAYOUT:
        # Triton 3.6 requires the epilogue's tensor-memory load layout explicitly.
        layout: gl.constexpr = get_tmem_reg_layout(gl.float32, slot.shape, slot.layout, 4)
        return slot.load(layout)
    else:
        return slot.load()


@_native_jit
def _write_tiles(c, m, acc, acc_free, acc_ready, TM: gl.constexpr, TN: gl.constexpr,
                 WORKERS, SWAP: gl.constexpr, ACC_STAGES: gl.constexpr,
                 GROUP: gl.constexpr, SPLITS: gl.constexpr, EN: gl.constexpr):
    total = gl.cdiv(m, TM) * (4096 // TN)
    temp = gl.allocate_shared_memory(c.dtype, [TM, EN], c.layout)
    wave = 0
    for tile in range(gl.program_id(0), total, WORKERS):
        row, col = _tile_origin(tile, m, TM, TN, GROUP)
        if SPLITS > 1:
            row += gl.program_id(1) * (gl.cdiv(m, TM) * TM)
        acc_index = wave % ACC_STAGES
        acc_phase = wave // ACC_STAGES & 1
        mbarrier.wait(acc_ready.index(acc_index), acc_phase)
        slot = acc.index(acc_index)
        if SWAP:
            values = _load_accumulator(slot).to(c.dtype)
            tma.store_wait(pendings=0)
            temp.store(values.permute((1, 0)))
            fence_async_shared()
            tma.async_copy_shared_to_global(c, [row, col], temp)
        else:
            for sub in gl.static_range(TN // EN):
                values = _load_accumulator(slot.slice(sub * EN, EN)).to(c.dtype)
                tma.store_wait(pendings=0)
                temp.store(values)
                fence_async_shared()
                tma.async_copy_shared_to_global(c, [row, col + sub * EN], temp)
        mbarrier.arrive(acc_free.index(acc_index))
        wave += 1
    tma.store_wait(pendings=0)


@_native_jit
def _matmul(a, b, c, TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
            STAGES: gl.constexpr, SWAP: gl.constexpr,
            ACC_STAGES: gl.constexpr, GROUP: gl.constexpr, SPLITS: gl.constexpr,
            EN: gl.constexpr):
    workers = gl.num_programs(0)
    a_ring = gl.allocate_shared_memory(gl.float16, [STAGES, TM, TK], a.layout)
    b_ring = gl.allocate_shared_memory(gl.float16, [STAGES, TN, TK], b.layout)
    # One CTA owns each ring, so every barrier occupies one local 64-bit slot.
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    load_free = gl.allocate_shared_memory(gl.int64, [STAGES, 1], barrier_layout)
    load_ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], barrier_layout)
    acc_free = gl.allocate_shared_memory(gl.int64, [ACC_STAGES, 1], barrier_layout)
    acc_ready = gl.allocate_shared_memory(gl.int64, [ACC_STAGES, 1], barrier_layout)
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
    warp_specialize([
        (_write_tiles, (c, a.shape[0], acc, acc_free, acc_ready, TM, TN, workers, SWAP,
                        ACC_STAGES, GROUP, SPLITS, EN)),
        (_read_tiles, (a, b, a_ring, b_ring, load_free, load_ready, TM, TN, TK,
                       STAGES, workers, GROUP, SPLITS)),
        (_multiply_tiles, (a.shape[0], a_ring, b_ring, load_free, load_ready, acc, acc_free,
                           acc_ready, TM, TN, TK, STAGES, workers, SWAP, ACC_STAGES,
                           SPLITS)),
    ], [1, 1], [24, 32])


def _desc(tensor, rows, cols, dtype=gl.float16):
    shape = [rows, cols]
    layout = NVMMASharedLayout.get_default_for(shape, dtype)
    return TensorDescriptor.from_tensor(tensor, shape, layout)


def _launch(A, B, C, props, config):
    tm, tn, tk, _, _, _, _, splits, en = config
    m = A.shape[0]
    tiles_m = triton.cdiv(m, tm)
    tiles = tiles_m * (4096 // tn)
    sms = getattr(props, "multi_processor_count", tiles * splits)
    workers = min(tiles, max(1, sms // splits))
    grid = (workers, splits)
    shared_limit = getattr(props, "shared_memory_per_block_optin", None)
    if shared_limit is None:
        shared_limit = triton.runtime.driver.active.utils.get_device_properties(A.device.index)["max_shared_mem"]
    key = (A.device, config)
    shared_bytes = _NATIVE_SHARED_BYTES.get(key)
    if shared_bytes is not None and shared_bytes > shared_limit:
        return False

    if splits == 1:
        desc_c = _desc(C, tm, en)
    else:
        # Pad each partial plane independently so that the TMA store can write
        # the last full tile without stepping into the next split.
        padded_m = tiles_m * tm
        partials = torch.empty((splits * padded_m, 4096), device=A.device, dtype=torch.float32)
        desc_c = _desc(partials, tm, en, gl.float32)
    args = (_desc(A, tm, tk), _desc(B, tn, tk), desc_c, *config)
    if shared_bytes is None:
        # Descriptor types and compiler options are fixed for this configuration.
        # Cache the footprint, while constructing each launch's descriptors from its tensors.
        compiled = _matmul.warmup(*args, grid=grid, **_NATIVE_LAUNCH)
        shared_bytes = compiled.metadata.shared
        _NATIVE_SHARED_BYTES[key] = shared_bytes
        if shared_bytes > shared_limit:
            return False

    _matmul[grid](*args, **_NATIVE_LAUNCH)
    if splits > 1:
        block, warps, stages = _REDUCE_CONFIG
        _sum_partials[(m * (4096 // block),)](
            partials, C, padded_m, splits, block, num_warps=warps, num_stages=stages,
        )
    return True


@triton.jit
def _gemv(A, B, C, TN: tl.constexpr, TK: tl.constexpr):
    n = tl.program_id(0) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    vector = tl.full((TN, TK), 0, tl.float32)
    for step in range(tl.cdiv(14336, TK)):
        kk = k + step * TK
        a = tl.load(A + kk, kk < 14336, 0).to(tl.float32)
        b = tl.load(B + n[:, None] * 14336 + kk[None, :], kk[None, :] < 14336, 0)
        vector = tl.fma(b.to(tl.float32), a[None, :], vector)
    tl.store(C + n, tl.sum(vector, axis=1))


@triton.jit
def _sum_partials(P, C, M, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    partials = tl.load(P + tl.arange(0, SPLITS)[:, None] * (M * 4096) + offsets[None, :])
    tl.store(C + offsets, tl.sum(partials, axis=0))


@triton.jit
def _strided_gemm(A, B, C, M, AM, AK, BN, BK, CM, CN,
                  TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr):
    row = tl.program_id(0) * TM + tl.arange(0, TM)
    col = tl.program_id(1) * TN + tl.arange(0, TN)
    k = tl.arange(0, TK)
    a_ptr = A + row[:, None] * AM + k[None, :] * AK
    b_ptr = B + col[:, None] * BN + k[None, :] * BK
    acc = tl.full((TM, TN), 0, tl.float32)
    for step in range(14336 // TK):
        a = tl.load(a_ptr + step * TK * AK, row[:, None] < M, 0)
        b = tl.load(b_ptr + step * TK * BK)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + row[:, None] * CM + col[None, :] * CN, acc, row[:, None] < M)


def run(A, B, C):
    """Write A @ B.T into the caller's FP16 destination on the current stream."""
    m = A.shape[0]
    if m == 0:
        return
    if _NATIVE_AVAILABLE and torch.version.cuda is not None and all(
        tensor.is_contiguous() and tensor.data_ptr() % 16 == 0 for tensor in (A, B, C)
    ):
        props = torch.cuda.get_device_properties(A.device)
        if props.major == 10:
            if m == 1:
                tn, tk, warps, stages = _GEMV_CONFIG
                _gemv[(4096 // tn,)](A, B, C, tn, tk, num_warps=warps, num_stages=stages)
                return
            config = _NATIVE_CONFIGS[bisect_left(_NATIVE_M_LIMITS, m)]
            if _launch(A, B, C, props, config):
                return

    tm, tn, tk, warps, stages = _STRIDED_CONFIG
    _strided_gemm[(triton.cdiv(m, tm), 4096 // tn)](
        A, B, C, m, *A.stride(), *B.stride(), *C.stride(), tm, tn, tk,
        num_warps=warps, num_stages=stages,
    )
