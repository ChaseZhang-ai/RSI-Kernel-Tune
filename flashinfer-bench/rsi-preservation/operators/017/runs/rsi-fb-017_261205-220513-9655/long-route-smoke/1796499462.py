"""Compile and launch the long route at the three card specializations."""

import math
import sys
from inspect import signature
from pathlib import Path

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import (
    _long_descriptors,
    _long_operand_tiles,
    _long_supply,
    _query_tile_upper_bound,
)

_LEGACY_WARP_SPECIALIZE = "worker_args" in signature(gl.warp_specialize).parameters


@gluon.jit
def _add(left, right):
    return left + right


@gluon.jit
def _matrix_role(q_tile, k_ring, v_ring, q_ready, ready, released,
                 handoffs, scores, probability, numerator, beats, SLOTS: gl.constexpr):
    score_ready = handoffs.index(0)
    score_read = handoffs.index(1)
    probability_ready = handoffs.index(2)
    output_ready = handoffs.index(3)
    mbarrier.wait(q_ready, 0, deps=[q_tile])
    q = q_tile.reshape([128, 128])
    for beat in range(beats):
        slot = beat % SLOTS
        mbarrier.wait(ready.index(slot), (beat // SLOTS) & 1, deps=[k_ring, v_ring])
        if beat > 0:
            mbarrier.wait(score_read, (beat - 1) & 1)
        k = k_ring.index(slot).reshape([128, 128]).permute([1, 0])
        tcgen05_mma(q, k, scores, use_acc=False, mbarriers=[score_ready])
        if beat > 0:
            prev = beat - 1
            mbarrier.wait(probability_ready, prev & 1)
            v = v_ring.index(prev % SLOTS).reshape([128, 128])
            tcgen05_mma(probability, v, numerator, use_acc=prev > 0, mbarriers=[output_ready])
            tcgen05_commit(released.index(prev % SLOTS))

    last = beats - 1
    mbarrier.wait(probability_ready, last & 1)
    v = v_ring.index(last % SLOTS).reshape([128, 128])
    tcgen05_mma(probability, v, numerator, use_acc=last > 0, mbarriers=[output_ready])


@gluon.jit
def _retire_tmem(WAIT: gl.constexpr):
    # Complete each warp's TMEM operation before the softmax role signals the matrix warp.
    gl.inline_asm_elementwise(
        WAIT + "\nbar.sync 14, 128;\nmov.u32 $0, 0;",
        constraints="=r", args=[], dtype=gl.int32, is_pure=False, pack=1,
    )


@gluon.jit
def _write_long(O, L, out, lse, qt, sibling, d, qe, group):
    head = group * 4 + sibling
    row_offset = qt * 32 + head
    live = qt < qe
    gl.store(O + row_offset[:, None] * 128 + d[None, :], out, live[:, None])
    gl.store(L + row_offset, lse, live)


@gluon.jit
def _softmax_role(O, L, handoffs, scores, probability, numerator,
                  row0, qe, ks, ke, group, beats, scale2, MARGIN: gl.constexpr):
    score_ready = handoffs.index(0)
    score_read = handoffs.index(1)
    probability_ready = handoffs.index(2)
    output_ready = handoffs.index(3)

    # The native TMEM layout assigns one row to each lane and matches the
    # register width to the descriptor view, including the 64-column slices.
    layout: gl.constexpr = gl.BlockedLayout([1, 128], [32, 1], [4, 1], [0, 1])
    fragment_layout: gl.constexpr = gl.BlockedLayout([1, 64], [32, 1], [4, 1], [0, 1])
    row_layout: gl.constexpr = gl.SliceLayout(1, layout)
    row = gl.arange(0, 128, layout=row_layout)
    column = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    qt = row0 + row // 4
    visible = qt - qe + ke - ks + 1
    origin = gl.full((128,), -3.4028234663852886e38, gl.float32, row_layout)
    denom = gl.full((128,), 0.0, gl.float32, row_layout)

    for beat in range(beats):
        mbarrier.wait(score_ready, beat & 1)
        score = scores.load(layout)
        _retire_tmem("tcgen05.wait::ld.sync.aligned;")
        mbarrier.arrive(score_read)

        live = (beat * 128 + column[None, :] < visible[:, None]) & (qt < qe)[:, None]
        score = gl.where(live, score * scale2, -float("inf"))
        tile_max = gl.max(score, 1)
        advance = tile_max > origin
        next_origin = gl.where(advance, tile_max + MARGIN, origin)
        alpha = gl.exp2(origin - next_origin)
        weights = gl.exp2(score - next_origin[:, None])
        denom = denom * alpha + gl.sum(weights, 1)
        packed = weights.to(gl.bfloat16)
        origin = next_origin

        if beat > 0:
            mbarrier.wait(output_ready, (beat - 1) & 1)
            if gl.max(advance.to(gl.int32), 0) != 0:
                # Keep no more than one 64-channel numerator fragment live during P packing.
                for start in gl.static_range(0, 128, 64):
                    fragment = numerator.slice(start, 64)
                    values = fragment.load(fragment_layout)
                    fragment_alpha = gl.convert_layout(alpha, gl.SliceLayout(1, fragment_layout))
                    fragment.store(values * fragment_alpha[:, None])
                    gl.inline_asm_elementwise("tcgen05.wait::st.sync.aligned;\nmov.u32 $0, 0;",
                                              constraints="=r", args=[], dtype=gl.int32,
                                              is_pure=False, pack=1)
        probability.store(packed)
        _retire_tmem("tcgen05.wait::st.sync.aligned;")
        mbarrier.arrive(probability_ready)

    mbarrier.wait(output_ready, (beats - 1) & 1)
    valid = denom > 0.0
    out = numerator.load(layout) / gl.where(valid, denom, 1.0)[:, None]
    out = gl.where(valid[:, None], out, float("nan")).to(gl.bfloat16)
    _write_long(O, L, out, origin + gl.log2(denom), qt, row % 4, column, qe, group)


@gluon.jit
def _supply_from_shared_args(supply_args, matrix_args):
    _long_supply(*supply_args)


@gluon.jit
def _matrix_from_shared_args(supply_args, matrix_args):
    _matrix_role(*matrix_args)


@gluon.jit
def _long(q_desc, k_desc, v_desc, QP, KP, O, L, scale2,
          BATCH: gl.constexpr, PADDED_BATCH: gl.constexpr, SLOTS: gl.constexpr,
          MARGIN: gl.constexpr, LEGACY_WARP_SPECIALIZE: gl.constexpr):
    work = gl.program_id(0)
    tile = work // 8
    group = work % 8
    seq = gl.arange(0, PADDED_BATCH, layout=gl.BlockedLayout([1], [32], [4], [0]))
    starts = gl.load(QP + seq, seq < BATCH, 0)
    ends = gl.load(QP + seq + 1, seq < BATCH, 0)
    counts = gl.cdiv(ends - starts, 32)
    cumulative = gl.associative_scan(counts, 0, _add)
    owns = (cumulative - counts <= tile) & (tile < cumulative)
    if tile < gl.sum(counts, 0):
        request = gl.sum(gl.where(owns, seq, 0), 0)
        qs = gl.sum(gl.where(owns, starts, 0), 0)
        qe = gl.sum(gl.where(owns, ends, 0), 0)
        local = gl.sum(gl.where(owns, cumulative, 0), 0) - 1 - tile
        row0 = qs + local * 32
        ks = gl.load(KP + request)
        ke = gl.load(KP + request + 1)
        visible = gl.minimum(row0 + 32, qe) - qe + ke - ks
        if visible > 0:
            beats = gl.cdiv(visible, 128)
            q_tile, k_ring, v_ring, q_ready, ready, released = _long_operand_tiles(
                q_desc, k_desc, v_desc, SLOTS,
            )
            handoffs = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
            for index in gl.static_range(4):
                mbarrier.init(handoffs.index(index), count=1)
            layout: gl.constexpr = TensorMemoryLayout([128, 128], 1)
            scores = allocate_tensor_memory(gl.float32, (128, 128), layout)
            probability = allocate_tensor_memory(gl.bfloat16, (128, 128), layout)
            numerator = allocate_tensor_memory(gl.float32, (128, 128), layout)
            softmax_args = (O, L, handoffs, scores, probability, numerator,
                            row0, qe, ks, ke, group, beats, scale2, MARGIN)
            supply_args = (q_desc, k_desc, v_desc, q_tile, k_ring, v_ring,
                           q_ready, ready, released, row0, ks, beats, group, SLOTS)
            matrix_args = (q_tile, k_ring, v_ring, q_ready, ready, released,
                           handoffs, scores, probability, numerator, beats, SLOTS)
            if LEGACY_WARP_SPECIALIZE:
                gl.warp_specialize(
                    softmax_args, _softmax_role, (supply_args, matrix_args),
                    [_supply_from_shared_args, _matrix_from_shared_args], [1, 1], [24, 24],
                )
            else:
                gl.warp_specialize(
                    [(_softmax_role, softmax_args), (_long_supply, supply_args),
                     (_matrix_role, matrix_args)],
                    [1, 1],
                )
            for index in gl.static_range(4):
                mbarrier.invalidate(handoffs.index(index))
            mbarrier.invalidate(q_ready)
            for slot in gl.static_range(SLOTS):
                mbarrier.invalidate(ready.index(slot))
                mbarrier.invalidate(released.index(slot))
        else:
            layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
            row_layout: gl.constexpr = gl.SliceLayout(1, layout)
            row = gl.arange(0, 128, layout=row_layout)
            column = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
            out = gl.full((128, 128), 0.0, gl.bfloat16, layout)
            out = gl.where(ke > ks, float("nan"), out).to(gl.bfloat16)
            lse = gl.full((128,), -float("inf"), gl.float32, row_layout)
            _write_long(O, L, out, lse, row0 + row // 4, row % 4, column, qe, group)


def main():
    for tokens, batch in ((13557, 25), (12845, 36), (12571, 10)):
        # Both tensors have the card's global extent. Shift their first request boundary
        # to exercise zero-beat launches as well as one-beat, multi-beat, and odd tails.
        offsets = [index * tokens // batch for index in range(batch + 1)]
        kv_offsets = offsets.copy()
        kv_offsets[1] = 1
        qp = torch.tensor(offsets, device="cuda", dtype=torch.int32)
        kp = torch.tensor(kv_offsets, device="cuda", dtype=torch.int32)
        q = torch.randn((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((tokens, 8, 128), device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        # Force the second beat of one request to raise the base-2 origin.
        start, end = offsets[2:4]
        q[start:end].zero_()
        q[start:end, :, 0] = 1
        k[start:end].zero_()
        k[start + 128:start + 256, :, 0] = 128
        out = torch.empty_like(q)
        lse = torch.empty((tokens, 32), device="cuda", dtype=torch.float32)

        q_desc, k_desc, v_desc, slots = _long_descriptors(q, k, v)
        grid = (8 * _query_tile_upper_bound(tokens, batch, 32),)
        _long[grid](
            q_desc, k_desc, v_desc, qp, kp, out, lse, math.log2(math.e) / math.sqrt(128),
            batch, triton.next_power_of_2(batch), slots, 8.0, _LEGACY_WARP_SPECIALIZE,
            num_warps=4, num_stages=1,
        )
        torch.cuda.synchronize()
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
