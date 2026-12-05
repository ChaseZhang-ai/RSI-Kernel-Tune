"""Destination-passing FP16 GEMM for N=128 and K=2048.

The persistent Gluon pipeline and register-fed MMA schedule are adapted from
the FlashInfer 004 submission distributed in prior/submission.py (Apache-2.0).
"""

import inspect
import os

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia import blackwell as bw
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonDescriptor


# Inclusive M limits and (row tile, column tile, warps) for the short routes.
_MIDDLE_PRESETS = {
    64: (8, 8, 16),
    128: (16, 8, 16),
    512: (16, 16, 16),
    2047: (16, 32, 8),
}
_GEMV_PRESETS = {2: (1, 8), "default": (2, 8)}
# (M tile, K tile, operand ring depth, drain warps)
_LARGE_PRESETS = {9216: (64, 128, 4, 4), "default": (128, 64, 6, 4)}


@triton.jit
def _gemv(A, B, C, M, ROWS: tl.constexpr):
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col = tl.program_id(0)
    k = tl.arange(0, 2048)
    weights = tl.load(B + col * 2048 + k).to(tl.float32)
    values = tl.load(A + rows[:, None] * 2048 + k[None, :],
                     rows[:, None] < M, other=0).to(tl.float32)
    result = tl.sum(values * weights[None, :], axis=1)
    tl.store(C + rows * 128 + col, result.to(tl.float16), rows < M)


@gluon.jit
def _load_eight(ptr, valid, ALIGNED: gl.constexpr):
    if ALIGNED:
        return gl.inline_asm_elementwise(
            """{
                .reg .pred p;
                setp.ne.u32 p, $5, 0;
                @p ld.global.nc.L2::256B.v4.u32 {$0, $1, $2, $3}, [$4];
                @!p mov.u32 $0, 0;
                @!p mov.u32 $1, 0;
                @!p mov.u32 $2, 0;
                @!p mov.u32 $3, 0;
            }""",
            constraints="=r,=r,=r,=r,l,r",
            args=[ptr, valid.to(gl.int32)],
            dtype=(gl.uint32, gl.uint32, gl.uint32, gl.uint32),
            is_pure=True,
            pack=1,
        )
    else:
        return (_load_pair(ptr, valid), _load_pair(ptr + 2, valid),
                _load_pair(ptr + 4, valid), _load_pair(ptr + 6, valid))


@gluon.jit
def _load_pair(ptr, valid):
    low = gl.load(ptr, valid, other=0).to(gl.uint16, bitcast=True).to(gl.uint32)
    high = gl.load(ptr + 1, valid, other=0).to(gl.uint16, bitcast=True).to(gl.uint32)
    return low | (high << 16)


@gluon.jit
def _warp_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return gl.inline_asm_elementwise(
        """mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
            {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};""",
        constraints="=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        args=[a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _split_k(A, B, C, M, BM: gl.constexpr, BN: gl.constexpr,
             W: gl.constexpr, VEC_A: gl.constexpr, VEC_B: gl.constexpr):
    F: gl.constexpr = BN // 8
    # Each warp owns a contiguous K partition. A thread holds the same
    # lane's register fragment for every eight-column output fragment.
    linear: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    ids = gl.arange(0, F * W * 32, layout=linear).reshape((F, W, 32))
    lane = ids % 32
    split = (ids // 32) % W
    fragment = ids // (W * 32)
    row = gl.program_id(1) * BM + lane // 4
    col = gl.program_id(0) * BN + fragment * 8 + lane // 4
    k = split * (2048 // W) + (lane % 4) * 8

    zero = gl.full((F, W, 32), 0, gl.float32, ids.type.layout)
    c0, c1, c2, c3 = zero, zero, zero, zero
    for step in gl.static_range(64 // W):
        a = _load_eight(A + row * 2048 + k + step * 32, row < M, VEC_A)
        if BM == 16:
            upper = _load_eight(A + (row + 8) * 2048 + k + step * 32, row + 8 < M, VEC_A)
        else:
            zeros = gl.full((F, W, 32), 0, gl.uint32, ids.type.layout)
            upper = (zeros, zeros, zeros, zeros)
        b = _load_eight(B + col * 2048 + k + step * 32, col < 128, VEC_B)
        # A and B use the same K permutation. Each MMA consumes one
        # half of the lane's eight consecutive values from both operands.
        c0, c1, c2, c3 = _warp_mma(a[0], upper[0], a[1], upper[1], b[0], b[1], c0, c1, c2, c3)
        c0, c1, c2, c3 = _warp_mma(a[2], upper[2], a[3], upper[3], b[2], b[3], c0, c1, c2, c3)

    if BM == 8:
        # Four peer lanes share each narrow output pair's K merge.
        partials = gl.join(c0, c1)
        merge: gl.constexpr = gl.BlockedLayout([1, 1, 1, 4], [1, 4, 8, 1],
                                               [1, 1, W, 1], [1, 2, 0, 3])
    else:
        # One finishing warp owns each eight-column fragment.
        partials = gl.join(gl.join(c0, c2), gl.join(c1, c3)).reshape((F, W, 32, 4))
        merge: gl.constexpr = gl.BlockedLayout([1, 1, 1, 4], [1, 1, 32, 1],
                                               [W, 1, 1, 1], [2, 0, 1, 3])
    scratch = gl.allocate_shared_memory(
        gl.float32, [F, W, 32, BM // 4],
        gl.SwizzledSharedLayout(1, 1, 1, [3, 2, 1, 0]), partials)
    totals = gl.sum(scratch.load(merge), axis=1)
    result_layout: gl.constexpr = gl.SliceLayout(1, merge)
    out_fragment = gl.arange(
        0, F, layout=gl.SliceLayout(1, gl.SliceLayout(2, result_layout)))
    out_lane = gl.arange(
        0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, result_layout)))
    field = gl.arange(
        0, BM // 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, result_layout)))
    out_row = gl.program_id(1) * BM + (out_lane[None, :, None] // 4) + (field[None, None, :] // 2) * 8
    out_col = (gl.program_id(0) * BN + out_fragment[:, None, None] * 8
               + (out_lane[None, :, None] % 4) * 2 + field[None, None, :] % 2)
    gl.store(C + out_row * 128 + out_col, totals.to(gl.float16), out_row < M)


_LIST_WS = gl.constexpr("functions_and_args" in inspect.signature(gl.warp_specialize).parameters)
_STRIDED_TMEM = gl.constexpr("col_stride" in inspect.signature(bw.TensorMemoryLayout).parameters)


@gluon.jit
def _load(state):
    a, b, c, sa, sb, filled, freed, acc, done, released, M = state
    BM: gl.constexpr = a.block_type.shape[0]
    BK: gl.constexpr = a.block_type.shape[1]
    STAGES: gl.constexpr = sa.shape[0]
    sequence = 0
    for tile in range(gl.program_id(0), gl.cdiv(M, BM), gl.num_programs(0)):
        for step in range(2048 // BK):
            slot = sequence % STAGES
            phase = (sequence // STAGES) & 1
            mbarrier.wait(freed.index(slot), phase ^ 1)
            bar = filled.index(slot)
            mbarrier.expect(bar, (BM + 128) * BK * 2)
            # Spread simultaneous TMA requests across K sectors.
            k_step = (step + tile * 5) % (2048 // BK)
            tma.async_copy_global_to_shared(a, [tile * BM, k_step * BK], bar, sa.index(slot))
            tma.async_copy_global_to_shared(b, [0, k_step * BK], bar, sb.index(slot))
            sequence += 1


@gluon.jit
def _multiply(state):
    a, b, c, sa, sb, filled, freed, acc, done, released, M = state
    BM: gl.constexpr = a.block_type.shape[0]
    BK: gl.constexpr = a.block_type.shape[1]
    STAGES: gl.constexpr = sa.shape[0]
    sequence = 0
    ordinal = 0
    for tile in range(gl.program_id(0), gl.cdiv(M, BM), gl.num_programs(0)):
        output_slot = ordinal % 2
        output_phase = (ordinal // 2) & 1
        mbarrier.wait(released.index(output_slot), output_phase ^ 1)
        for step in range(2048 // BK):
            slot = sequence % STAGES
            phase = (sequence // STAGES) & 1
            mbarrier.wait(filled.index(slot), phase)
            bw.tcgen05_mma(sb.index(slot), sa.index(slot).permute((1, 0)),
                           acc.index(output_slot), use_acc=step != 0)
            bw.tcgen05_commit(freed.index(slot))
            sequence += 1
        bw.tcgen05_commit(done.index(output_slot))
        ordinal += 1


@gluon.jit
def _store(state):
    a, b, c, sa, sb, filled, freed, acc, done, released, M = state
    BM: gl.constexpr = a.block_type.shape[0]
    layout: gl.constexpr = gl.BlockedLayout([1, 2], [32, 1], [4, 1], [0, 1])
    n = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
    m = gl.arange(0, BM, layout=gl.SliceLayout(0, layout))
    ordinal = 0
    for tile in range(gl.program_id(0), gl.cdiv(M, BM), gl.num_programs(0)):
        slot = ordinal % 2
        phase = (ordinal // 2) & 1
        mbarrier.wait(done.index(slot), phase)
        result = acc.index(slot).load(layout).to(gl.float16)
        mbarrier.arrive(released.index(slot), count=1)
        rows = tile * BM + m
        gl.store(c + rows[None, :] * 128 + n[:, None], result, rows[None, :] < M)
        ordinal += 1


@gluon.jit
def _barriers(COUNT: gl.constexpr):
    bars = gl.allocate_shared_memory(gl.int64, [COUNT, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(COUNT):
        mbarrier.init(bars.index(i), count=1)
    return bars


@gluon.jit
def _staged(a, b, c, M, STAGES: gl.constexpr):
    BM: gl.constexpr = a.block_type.shape[0]
    BK: gl.constexpr = a.block_type.shape[1]
    sa = gl.allocate_shared_memory(gl.float16, [STAGES, BM, BK], a.layout)
    sb = gl.allocate_shared_memory(gl.float16, [STAGES, 128, BK], b.layout)
    if _STRIDED_TMEM:
        layout: gl.constexpr = bw.TensorMemoryLayout([128, BM], col_stride=1)
    else:
        layout: gl.constexpr = bw.TensorMemoryLayout([128, BM], unpacked=True)
    acc = bw.allocate_tensor_memory(gl.float32, [2, 128, BM], layout)
    args = ((a, b, c, sa, sb, _barriers(STAGES), _barriers(STAGES),
             acc, _barriers(2), _barriers(2), M),)
    if _LIST_WS:
        gl.warp_specialize([(_store, args), (_load, args), (_multiply, args)], [1, 1], [24, 24])
    else:
        gl.warp_specialize(default_args=args, default_partition=_store, worker_args=args,
                           worker_partitions=[_load, _multiply], worker_num_warps=[1, 1],
                           worker_num_regs=[24, 24])


def _staged_launch(A, B, C, preset):
    def descriptor(tensor, shape):
        layout = gl.NVMMASharedLayout.get_default_for(shape, gl.float16)
        return GluonDescriptor.from_tensor(tensor, shape, layout)

    m = A.shape[0]
    bm, bk, stages, warps = preset
    tiles = triton.cdiv(m, bm)
    sm_count = torch.cuda.get_device_properties(A.device).multi_processor_count
    sm_limit = os.environ.get("FK_TARGET_SMS")
    if sm_limit:
        sm_count = min(sm_count, max(1, int(sm_limit)))
    _staged[(min(sm_count, tiles),)](
        descriptor(A, [bm, bk]), descriptor(B, [128, bk]), C, m, stages, num_warps=warps)


def run(A, B, C):
    """Write the FP32-accumulated GEMM to the caller's FP16 destination."""
    m = A.shape[0]
    if m == 0:
        return
    if m <= 8:
        rows, warps = _GEMV_PRESETS.get(m, _GEMV_PRESETS["default"])
        _gemv[(128, triton.cdiv(m, rows))](A, B, C, m, rows, num_warps=warps)
    elif m < 2048:
        for limit, (bm, bn, warps) in _MIDDLE_PRESETS.items():
            if m <= limit:
                break
        _split_k[(128 // bn, triton.cdiv(m, bm))](
            A, B, C, m, bm, bn, warps, A.data_ptr() % 16 == 0, B.data_ptr() % 16 == 0,
            num_warps=warps,
        )
    else:
        preset = _LARGE_PRESETS[9216 if m <= 9216 else "default"]
        _staged_launch(A, B, C, preset)
