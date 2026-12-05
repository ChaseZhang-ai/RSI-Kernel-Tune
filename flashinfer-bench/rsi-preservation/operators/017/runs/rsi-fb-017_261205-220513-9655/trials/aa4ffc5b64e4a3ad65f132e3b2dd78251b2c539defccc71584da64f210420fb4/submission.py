# SPDX-License-Identifier: Apache-2.0
"""Fused destination-passing ragged causal GQA for FlashInfer-Bench 017.

The four-head packing and heavy-first tile order draw on CompoundingKernel
Explorer's FlashInfer 017 archive. The prefix and diagonal online softmax
follows the repository's dense H100 causal GQA reference.
"""

from inspect import signature

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    tcgen05_commit,
    tcgen05_mma,
)
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


_DIRECT_LAUNCH = {
    "single": (1, 1),
    "simt_short": (1, 1),
}
_SHORT_LAUNCH = {
    # Padded key length: (MMA rows, single-sequence query tokens, warps, stages).
    16: (16, 4, 2, 1),
    32: (16, 2, 2, 1),
    64: (16, 2, 2, 1),
    128: (16, 4, 4, 1),
}
_RAGGED_LAUNCH = {
    # Mean key length >= 256: (MMA rows, prefix width, diagonal width, warps, stages).
    False: (64, 64, 32, 4, 2),
    True: (64, 128, 64, 4, 1),
}
_LONG_LAUNCH = {
    # (Query heads, KV heads, channels): (supply tile and ring, softmax and launch).
    # Supply: (query tokens, key tokens, slots, swizzle bytes).
    # Softmax and launch: (base-2 margin, warps, stages).
    (32, 8, 128): ((32, 128, 2, 128), (8.0, 4, 1)),
}
_tma_load = getattr(tma, "async_load", None) or tma.async_copy_global_to_shared
_LEGACY_WARP_SPECIALIZE = "worker_args" in signature(gl.warp_specialize).parameters


def _query_tile_upper_bound(nq, batch, tokens):
    # Each request contributes at most tokens - 1 padding rows.
    return (nq + (tokens - 1) * batch) // tokens


def _long_descriptors(q, k, v):
    nq, heads, channels = q.shape
    groups = k.shape[1]
    siblings = heads // groups
    (query_tokens, key_tokens, slots, swizzle), _ = _LONG_LAUNCH[heads, groups, channels]
    q_layout = gl.NVMMASharedLayout(swizzle, 16, rank=4)
    kv_layout = gl.NVMMASharedLayout(swizzle, 16, rank=3)
    q_desc = TensorDescriptor(
        q, [nq, groups, siblings, channels],
        [heads * channels, siblings * channels, channels, 1],
        [query_tokens, 1, siblings, channels], q_layout,
    )
    kv_block = [key_tokens, 1, channels]
    k_desc = TensorDescriptor.from_tensor(k, kv_block, kv_layout)
    v_desc = TensorDescriptor.from_tensor(v, kv_block, kv_layout)
    return q_desc, k_desc, v_desc, slots


@gluon.jit
def _long_operand_tiles(q_desc, k_desc, v_desc, SLOTS: gl.constexpr):
    q_tile = gl.allocate_shared_memory(gl.bfloat16, q_desc.block_shape, q_desc.layout)
    k_ring = gl.allocate_shared_memory(gl.bfloat16, [SLOTS] + k_desc.block_shape, k_desc.layout)
    v_ring = gl.allocate_shared_memory(gl.bfloat16, [SLOTS] + v_desc.block_shape, v_desc.layout)
    barrier_layout: gl.constexpr = mbarrier.MBarrierLayout()
    q_ready = gl.allocate_shared_memory(gl.int64, [1], barrier_layout)
    ready = gl.allocate_shared_memory(gl.int64, [SLOTS, 1], barrier_layout)
    released = gl.allocate_shared_memory(gl.int64, [SLOTS, 1], barrier_layout)
    mbarrier.init(q_ready, count=1)
    for slot in gl.static_range(SLOTS):
        mbarrier.init(ready.index(slot), count=1)
        mbarrier.init(released.index(slot), count=1)
    return q_tile, k_ring, v_ring, q_ready, ready, released


@gluon.jit
def _long_supply(q_desc, k_desc, v_desc, q_tile, k_ring, v_ring, q_ready, ready, released,
                 query_start, key_start, beats, group, SLOTS: gl.constexpr):
    Q_BYTES: gl.constexpr = q_desc.block_shape[0] * q_desc.block_shape[2] * q_desc.block_shape[3] * 2
    KEY_TOKENS: gl.constexpr = k_desc.block_shape[0]
    PAIR_BYTES: gl.constexpr = KEY_TOKENS * k_desc.block_shape[2] * 4
    mbarrier.expect(q_ready, Q_BYTES)
    _tma_load(q_desc, [query_start, group, 0, 0], q_ready, q_tile)
    for beat in range(beats):
        slot = beat % SLOTS
        if beat >= SLOTS:
            # PV of the previous occupant completes the release barrier.
            previous_phase = (beat // SLOTS - 1) & 1
            mbarrier.wait(released.index(slot), previous_phase, deps=[k_ring, v_ring])
        key = key_start + beat * KEY_TOKENS
        pair_ready = ready.index(slot)
        mbarrier.expect(pair_ready, PAIR_BYTES)
        _tma_load(k_desc, [key, group, 0], pair_ready, k_ring.index(slot))
        _tma_load(v_desc, [key, group, 0], pair_ready, v_ring.index(slot))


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
            # QK for this beat is in flight while softmax publishes the preceding P tile.
            prev = beat - 1
            mbarrier.wait(probability_ready, prev & 1)
            v = v_ring.index(prev % SLOTS).reshape([128, 128])
            tcgen05_mma(probability, v, numerator, use_acc=prev > 0, mbarriers=[output_ready])
            tcgen05_commit(released.index(prev % SLOTS))

    # Drain the final PV without returning a ring slot to the producer.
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
            # The previous PV completes before either rescaling or publishing the next P.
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


@triton.jit
def _single(Q, K, V, O, L, scale, QS: tl.constexpr, KS: tl.constexpr,
            VS: tl.constexpr, OS: tl.constexpr, LS: tl.constexpr):
    head = tl.program_id(0)
    kv_head = head // 4
    d = tl.arange(0, 128)
    if tl.program_id(1) == 0:
        q = tl.load(Q + head * QS[1] + d * QS[2]).to(tl.float32)
        k = tl.load(K + kv_head * KS[1] + d * KS[2]).to(tl.float32)
        tl.store(L + head * LS[1], tl.sum(q * k, 0) * (scale * 1.4426950408889634))
    else:
        # The only visible key has softmax weight one.
        v = tl.load(V + kv_head * VS[1] + d * VS[2])
        tl.store(O + head * OS[1] + d * OS[2], v)


@triton.jit
def _short(Q, K, V, QP, KP, O, L, scale,
           QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
           OS: tl.constexpr, LS: tl.constexpr, PS: tl.constexpr,
           NQ: tl.constexpr, NK: tl.constexpr, BATCH: tl.constexpr,
           B: tl.constexpr, M: tl.constexpr, N: tl.constexpr, GROUP: tl.constexpr,
           TOKENS: tl.constexpr):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    if BATCH == 1:
        qs, qe, ks, ke = 0, NQ, 0, NK
        local = tile
    else:
        seq = tl.arange(0, B)
        starts = tl.load(QP + seq * PS[0], seq < BATCH, 0)
        ends = tl.load(QP + (seq + 1) * PS[0], seq < BATCH, 0)
        counts = tl.cdiv(ends - starts, TOKENS)
        cumulative = tl.cumsum(counts)
        owns = (cumulative - counts <= tile) & (tile < cumulative)
        b = tl.sum(tl.where(owns, seq, 0), 0)
        qs = tl.sum(tl.where(owns, starts, 0), 0)
        qe = tl.sum(tl.where(owns, ends, 0), 0)
        if qs == qe:
            return
        ks = tl.load(KP + b * PS[1])
        ke = tl.load(KP + (b + 1) * PS[1])
        local = tile - tl.sum(tl.where(owns, cumulative - counts, 0), 0)
    rows = tl.arange(0, M)
    qt = qs + local * TOKENS + rows // GROUP
    active = (qt < qe) & (rows < TOKENS * GROUP)
    qh = group * GROUP + rows % GROUP
    h = group // (4 // GROUP)
    d = tl.arange(0, 128)
    n = tl.arange(0, N)
    kt = ks + n
    key_end = tl.minimum(ke, qs + (local + 1) * TOKENS - qe + ke)
    q = tl.load(Q + qt[:, None] * QS[0] + qh[:, None] * QS[1] + d[None, :] * QS[2],
                active[:, None], 0)
    k = tl.load(K + kt[:, None] * KS[0] + h * KS[1] + d[None, :] * KS[2],
                (kt < key_end)[:, None], 0)
    v = tl.load(V + kt[:, None] * VS[0] + h * VS[1] + d[None, :] * VS[2],
                (kt < key_end)[:, None], 0)
    end = qt - qe + ke + 1
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * (scale * 1.4426950408889634)
    scores = tl.where(kt[None, :] < end[:, None], scores, -float("inf"))
    LIVE_ROWS: tl.constexpr = TOKENS * GROUP
    if LIVE_ROWS == M // 2:
        # The lower half contains both query tokens and their four heads.
        score_halves = tl.reshape(scores, (2, LIVE_ROWS, N))
        scores, _ = tl.split(tl.permute(score_halves, (1, 2, 0)))
    maximum = tl.maximum(tl.max(scores, 1), -3.4028234663852886e38)
    weights = tl.exp2(scores - maximum[:, None])
    denom = tl.sum(weights, 1)
    weights = weights.to(tl.bfloat16)
    if LIVE_ROWS == M // 2:
        padding = tl.zeros((LIVE_ROWS, N), tl.bfloat16)
        weight_halves = tl.permute(tl.join(weights, padding), (2, 0, 1))
        weights = tl.reshape(weight_halves, (M, N))
    acc = tl.dot(weights, v, out_dtype=tl.float32)
    if LIVE_ROWS == M // 2:
        # The output store mask excludes the copied statistics for padding rows.
        maximum = tl.reshape(tl.trans(tl.join(maximum, maximum)), (M,))
        denom = tl.reshape(tl.trans(tl.join(denom, denom)), (M,))
    valid = denom > 0
    safe_denom = tl.where(valid, denom, 1.0)
    if TOKENS * GROUP == M // 2:
        # Only the lower half of the MMA rows writes outputs.
        live_denom, _ = tl.split(tl.trans(tl.reshape(safe_denom, (2, M // 2))))
        reciprocal = tl.inline_asm_elementwise(
            "rcp.approx.f32 $0, $1;", "=f,f", (live_denom,),
            dtype=tl.float32, is_pure=True, pack=1,
        )
        reciprocal = tl.reshape(tl.trans(tl.join(reciprocal, reciprocal)), (M,))
        normalized = acc * reciprocal[:, None]
    else:
        normalized = acc / safe_denom[:, None]
    out = tl.where(valid[:, None], normalized,
                   tl.where(ke > ks, float("nan"), 0.0))
    tl.store(O + qt[:, None] * OS[0] + qh[:, None] * OS[1] + d[None, :] * OS[2],
             out, active[:, None])
    tl.store(L + qt * LS[0] + qh * LS[1], maximum + tl.log2(denom), active)


@triton.jit
def _step(K, V, q, ks, ke, h, n0, end, d, scale, m, l, acc,
          KS: tl.constexpr, VS: tl.constexpr, N: tl.constexpr, MASK: tl.constexpr):
    kt = ks + n0 + tl.arange(0, N)
    k_ptr = K + kt[:, None] * KS[0] + h * KS[1] + d[None, :] * KS[2]
    v_ptr = V + kt[:, None] * VS[0] + h * VS[1] + d[None, :] * VS[2]
    if MASK:
        k = tl.load(k_ptr, (kt < ke)[:, None], 0)
        v = tl.load(v_ptr, (kt < ke)[:, None], 0)
    else:
        k = tl.load(k_ptr)
        v = tl.load(v_ptr)
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
    if MASK:
        scores = tl.where(kt[None, :] < end[:, None], scores, -float("inf"))
    m_new = tl.maximum(m, tl.max(scores, 1))
    alpha = tl.exp2(m - m_new)
    weights = tl.exp2(scores - m_new[:, None])
    l = l * alpha + tl.sum(weights, 1)
    acc = tl.dot(weights.to(tl.bfloat16), v, acc * alpha[:, None], out_dtype=tl.float32)
    return m_new, l, acc


@triton.jit
def _ragged(Q, K, V, QP, KP, O, L, scale,
            QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
            OS: tl.constexpr, LS: tl.constexpr, PS: tl.constexpr,
            BATCH: tl.constexpr, B: tl.constexpr, M: tl.constexpr,
            FULL_N: tl.constexpr, DIAG_N: tl.constexpr, GROUP: tl.constexpr):
    seq = tl.arange(0, B)
    ends = tl.load(QP + (seq + 1) * PS[0], seq < BATCH, 0)
    starts = tl.load(QP + seq * PS[0], seq < BATCH, 0)
    tiles = tl.cdiv(ends - starts, M // GROUP)
    cumulative = tl.cumsum(tiles)
    groups: tl.constexpr = 32 // GROUP
    work = tl.program_id(0)
    tile = work // groups
    group = work % groups
    scale2 = scale * 1.4426950408889634
    if tile < tl.sum(tiles, 0):
        b = tl.sum(((cumulative <= tile) & (seq < BATCH)).to(tl.int32), 0)
        # Start with the larger causal windows within each request.
        local = tl.sum(tl.where(seq == b, cumulative, 0), 0) - 1 - tile
        qs = tl.sum(tl.where(seq == b, starts, 0), 0)
        qe = tl.sum(tl.where(seq == b, ends, 0), 0)
        ks = tl.load(KP + b * PS[1])
        ke = tl.load(KP + (b + 1) * PS[1])
        row0 = qs + local * (M // GROUP)
        r = tl.arange(0, M)
        d = tl.arange(0, 128)
        qt = row0 + r // GROUP
        qh = group * GROUP + r % GROUP
        h = group // (4 // GROUP)
        active = qt < qe
        q = tl.load(Q + qt[:, None] * QS[0] + qh[:, None] * QS[1] + d[None, :] * QS[2],
                    active[:, None], 0)
        end = qt - qe + ke + 1
        fully_visible = tl.maximum(row0 - qe + ke - ks + 1, 0)
        prefix = fully_visible // FULL_N * FULL_N
        hi = tl.maximum(tl.minimum(row0 + M // GROUP, qe) - qe + ke - ks, 0)
        m = tl.full((M,), -3.4028234663852886e38, tl.float32)
        l = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, 128), tl.float32)
        for n0 in tl.range(0, prefix, FULL_N):
            m, l, acc = _step(K, V, q, ks, ke, h, n0, end, d, scale2, m, l, acc,
                              KS, VS, FULL_N, False)
        for n0 in range(prefix, hi, DIAG_N):
            m, l, acc = _step(K, V, q, ks, ks + hi, h, n0, end, d, scale2, m, l, acc,
                              KS, VS, DIAG_N, True)
        valid = l > 0
        out = tl.where(valid[:, None], acc / tl.where(valid, l, 1.0)[:, None],
                       tl.where(ke > ks, float("nan"), 0.0))
        tl.store(O + qt[:, None] * OS[0] + qh[:, None] * OS[1] + d[None, :] * OS[2],
                 out, active[:, None])
        tl.store(L + qt * LS[0] + qh * LS[1], m + tl.log2(l), active)


@triton.jit
def _simt_short(Q, K, V, O, L, scale, QS: tl.constexpr, KS: tl.constexpr,
                VS: tl.constexpr, OS: tl.constexpr, LS: tl.constexpr,
                NQ: tl.constexpr, NK: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    h = head // 4
    key = tl.arange(0, N)
    d = tl.arange(0, 128)
    # The last live query has right-aligned key index NK - 1.
    valid = key <= row + NK - NQ
    q = tl.load(Q + row * QS[0] + head * QS[1] + d * QS[2]).to(tl.float32)
    k = tl.load(K + key[:, None] * KS[0] + h * KS[1] + d[None, :] * KS[2],
                valid[:, None], 0).to(tl.float32)
    v = tl.load(V + key[:, None] * VS[0] + h * VS[1] + d[None, :] * VS[2],
                valid[:, None], 0).to(tl.float32)
    score = tl.where(valid, tl.sum(k * q[None, :], 1) * (scale * 1.4426950408889634),
                     -float("inf"))
    maximum = tl.maximum(tl.max(score, 0), -3.4028234663852886e38)
    p = tl.exp2(score - maximum)
    denom = tl.sum(p, 0)
    numerator = tl.sum(v * p[:, None], 0)
    if NQ > NK:
        # With a nonempty KV request, leading fully masked rows produce NaN O.
        has_keys = row + NK >= NQ
        out = tl.where(has_keys, numerator / tl.where(has_keys, denom, 1.0),
                       float("nan"))
    else:
        out = numerator / denom
    tl.store(O + row * OS[0] + head * OS[1] + d * OS[2], out)
    tl.store(L + row * LS[0] + head * LS[1], maximum + tl.log2(denom))


def run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse):
    """Write BF16 attention output and FP32 base-2 log-sum-exp."""
    nq, nk = q.shape[0], k.shape[0]
    if nq == 0:
        return

    batch = qo_indptr.numel() - 1
    if nq == nk == batch == 1:
        strides = (q.stride(), k.stride(), v.stride(), output.stride(), lse.stride())
        warps, stages = _DIRECT_LAUNCH["single"]
        _single[(q.shape[1], 2)](
            q, k, v, output, lse, sm_scale, *strides, num_warps=warps, num_stages=stages,
        )
        return

    if batch == 1 and nq <= 35 and 0 < nk <= 8:
        strides = (q.stride(), k.stride(), v.stride(), output.stride(), lse.stride())
        warps, stages = _DIRECT_LAUNCH["simt_short"]
        _simt_short[(nq, 32)](
            q, k, v, output, lse, sm_scale, *strides, nq, nk,
            triton.next_power_of_2(nk), num_warps=warps, num_stages=stages,
        )
        return

    if nq >= 4096 and nk > 0 and all(
        tensor.is_contiguous() for tensor in (q, k, v, qo_indptr, kv_indptr, output, lse)
    ):
        groups = k.shape[1]
        (tokens, _, _, _), (margin, warps, stages) = _LONG_LAUNCH[q.shape[1], groups, q.shape[2]]
        q_desc, k_desc, v_desc, slots = _long_descriptors(q, k, v)
        upper = _query_tile_upper_bound(nq, batch, tokens)
        _long[(upper * groups,)](
            q_desc, k_desc, v_desc, qo_indptr, kv_indptr, output, lse,
            sm_scale * 1.4426950408889634,
            batch, triton.next_power_of_2(batch), slots, margin, _LEGACY_WARP_SPECIALIZE,
            num_warps=warps, num_stages=stages,
        )
        return

    strides = (q.stride(), k.stride(), v.stride(), output.stride(), lse.stride())
    indptr_strides = (qo_indptr.stride(0), kv_indptr.stride(0))
    args = (q, k, v, qo_indptr, kv_indptr, output, lse, sm_scale, *strides, indptr_strides)
    b = triton.next_power_of_2(batch)
    group = 4
    if nq <= 128 and 0 < nk <= 128:
        n = max(16, triton.next_power_of_2(nk))
        m, single_tokens, warps, stages = _SHORT_LAUNCH[n]
        tokens = single_tokens if batch == 1 else m // group
        upper = _query_tile_upper_bound(nq, batch, tokens)
        _short[(upper, 32 // group)](
            *args, nq, nk, batch, b, m, n, group, tokens,
            num_warps=warps, num_stages=stages,
        )
        return

    m, full_n, diag_n, warps, stages = _RAGGED_LAUNCH[nk >= 256 * batch]
    tokens = m // group
    upper = _query_tile_upper_bound(nq, batch, tokens)
    _ragged[(upper * (32 // group),)](
        *args, batch, b, m, full_n, diag_n, group, num_warps=warps, num_stages=stages,
    )
