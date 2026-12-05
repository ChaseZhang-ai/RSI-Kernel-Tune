# SPDX-License-Identifier: Apache-2.0
# Packed GQA and the one-key reduction follow Tencent Hyra submission 25891.
# Short/long dispatch is informed by CompoundingKernel Explorer's FlashInfer 016.
from inspect import Parameter, signature

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout, allocate_tensor_memory, tcgen05_mma,
)
try:
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    get_tmem_reg_layout = None

from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor as GluonTensorDescriptor


def _supports_tmem_col_stride():
    try:
        parameter = signature(TensorMemoryLayout).parameters.get("col_stride")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    )


_HAS_TMEM_COL_STRIDE = _supports_tmem_col_stride()


# Single-sequence query tile, warps and compiler stages by padded KV length.
_TINY_KEY_TILE = (0, 1, 2, 4, 4, 8, 8, 8, 8)
_SHORT_CONFIGS = {
    1: (1, 1, 3),
    2: (1, 1, 3),
    4: (1, 1, 3),
    8: (1, 1, 3),
    16: (16, 4, 1),
    32: (16, 4, 1),
    64: (16, 4, 1),
}
_WARP_SHORT_CONFIGS = {
    16: (16, 1, 1),
    32: (16, 1, 1),
    64: (16, 1, 1),
}
_WARP_SHORT_STRIDES = (4096, 128, 1, 512, 128, 1, 512, 128, 1, 4096, 128, 1, 32, 1)

# Query-length buckets select tile, pipeline and warp settings.
# Long: query tile, key tile, ring stages, warps, reverse grid, softmax margin.
_LONG_CONFIGS = {
    512: (16, 64, 2, 4, True, 8.0),
    4096: (16, 128, 2, 4, False, 8.0),
}
# Packed: query tile, key tile, compiler stages, warps, reverse grid, split mask.
_PACKED_CONFIGS = {
    0: (2, 64, 1, 4, False, False),
    512: (8, 64, 3, 4, False, True),
    4096: (16, 64, 2, 4, True, True),
}


@triton.jit
def _one_key(Q, K, V, O, L, scale, S: tl.constexpr):
    head = tl.program_id(0)
    group = head // 8
    d = tl.arange(0, 128)
    q = tl.load(Q + head * S[1] + d * S[2]).to(tl.float32)
    k = tl.load(K + group * S[4] + d * S[5]).to(tl.float32)
    v = tl.load(V + group * S[7] + d * S[8])
    tl.store(O + head * S[10] + d * S[11], v)
    tl.store(L + head * S[13], tl.sum(q * k, 0) * scale)


@triton.jit
def _tiny(Q, K, V, O, L, scale, S: tl.constexpr, NQ: tl.constexpr,
          NK: tl.constexpr, BN: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    group = head // 8
    key = tl.arange(0, BN)
    d = tl.arange(0, 128)
    valid = (key < NK) & (key <= token + NK - NQ)
    q = tl.load(Q + token * S[0] + head * S[1] + d * S[2]).to(tl.float32)
    k = tl.load(K + key[:, None] * S[3] + group * S[4] + d[None, :] * S[5],
                valid[:, None], 0).to(tl.float32)
    v = tl.load(V + key[:, None] * S[6] + group * S[7] + d[None, :] * S[8],
                valid[:, None], 0).to(tl.float32)
    score = tl.where(valid, tl.sum(k * q[None, :], 1) * scale, -float("inf"))
    active = token + NK >= NQ
    m = tl.where(active, tl.max(score, 0), 0.0)
    p = tl.exp2(score - m)
    z = tl.sum(p, 0)
    out = tl.sum(v * p[:, None], 0) / z
    tl.store(O + token * S[9] + head * S[10] + d * S[11], out)
    tl.store(L + token * S[12] + head * S[13], m + tl.log2(z))


@triton.jit
def _single_sequence(Q, K, V, O, L, scale, S: tl.constexpr, NQ: tl.constexpr,
                     NK: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    first = tl.program_id(0) * M
    row = first + tl.arange(0, M)
    head = tl.program_id(1)
    FIRST_END: tl.constexpr = M if M < NQ else NQ
    FIRST_UPPER: tl.constexpr = FIRST_END + NK - NQ
    if N == 64 and FIRST_UPPER <= 32:
        # Exclusive KV bound of the last valid query row in this tile.
        upper = tl.minimum(first + M, NQ) + NK - NQ
        if FIRST_UPPER <= 16 and upper <= 16:
            _single_sequence_tile(Q, K, V, O, L, scale, row, head, S, NQ, NK, 16)
        elif upper <= 32:
            _single_sequence_tile(Q, K, V, O, L, scale, row, head, S, NQ, NK, 32)
        else:
            _single_sequence_tile(Q, K, V, O, L, scale, row, head, S, NQ, NK, 64)
    else:
        _single_sequence_tile(Q, K, V, O, L, scale, row, head, S, NQ, NK, N)


@triton.jit
def _single_sequence_tile(Q, K, V, O, L, scale, row, head, S: tl.constexpr,
                          NQ: tl.constexpr, NK: tl.constexpr, N: tl.constexpr):
    group = head // 8
    col = tl.arange(0, N)
    d = tl.arange(0, 128)
    q = tl.load(Q + row[:, None] * S[0] + head * S[1] + d[None, :] * S[2],
                row[:, None] < NQ, 0)
    k = tl.load(K + col[:, None] * S[3] + group * S[4] + d[None, :] * S[5],
                col[:, None] < NK, 0)
    v = tl.load(V + col[:, None] * S[6] + group * S[7] + d[None, :] * S[8],
                col[:, None] < NK, 0)
    x = tl.dot(q, tl.trans(k)) * scale
    x = tl.where((col[None, :] < NK) & (col[None, :] <= row[:, None] + NK - NQ),
                 x, -float("inf"))
    m = tl.where(row + NK >= NQ, tl.max(x, 1), 0.0)
    p = tl.exp2(x - m[:, None])
    z = tl.sum(p, 1)
    out = tl.dot(p.to(tl.bfloat16), v) / z[:, None]
    tl.store(O + row[:, None] * S[9] + head * S[10] + d[None, :] * S[11],
             out, row[:, None] < NQ)
    tl.store(L + row * S[12] + head * S[13], m + tl.log2(z), row < NQ)


@triton.jit
def _warp_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    return tl.inline_asm_elementwise(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        [a0, a1, a2, a3, b0, b1, c0, c1, c2, c3],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
    )


@triton.jit
def _bf16_pair(lo, hi):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [lo, hi],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _shuffle_xor(x, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,n",
        [x.to(tl.uint32, bitcast=True), delta], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(x.dtype, bitcast=True)


@triton.jit
def _value_pair(V, key, channel_pair, parity, NK: tl.constexpr):
    # Two adjacent lane groups read adjacent keys at the same channel pair.
    # Exchange those words and select this group's channel from both keys.
    word = tl.load(V + key * 256 + channel_pair, key < NK, 0)
    peer = _shuffle_xor(word, 4)
    selector = tl.where(parity == 0, 0x5410, 0x3276)
    return tl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", [word, peer, selector],
        dtype=tl.uint32, is_pure=True, pack=1,
    )


@triton.jit
def _warp_short_tile(Q, K, V, O, L, scale, first, head,
                     NQ: tl.constexpr, NK: tl.constexpr, N: tl.constexpr):
    lane = tl.arange(0, 32)
    group = lane // 4
    pair = lane % 4
    row0 = first + group
    row1 = row0 + 8
    limit0 = row0 + NK - NQ
    limit1 = row1 + NK - NQ
    q_words = Q.to(tl.pointer_type(tl.uint32))
    k_words = K.to(tl.pointer_type(tl.uint32))
    v_words = V.to(tl.pointer_type(tl.uint32))
    o_words = O.to(tl.pointer_type(tl.uint32))
    q0 = q_words + row0 * 2048 + head * 64 + pair
    q1 = q_words + row1 * 2048 + head * 64 + pair
    k0 = k_words + group * 256 + (head // 8) * 64 + pair
    zero = tl.full((32,), 0.0, tl.float32)

    # QK outputs two adjacent keys for each of two rows in each lane.
    scores = ()
    for panel in tl.static_range(N // 8):
        scores += ((zero, zero, zero, zero),)
    for d in tl.static_range(0, 64, 8):
        a0 = tl.load(q0 + d, row0 < NQ, 0)
        a1 = tl.load(q1 + d, row1 < NQ, 0)
        a2 = tl.load(q0 + d + 4, row0 < NQ, 0)
        a3 = tl.load(q1 + d + 4, row1 < NQ, 0)
        updated = ()
        for panel in tl.static_range(N // 8):
            key = panel * 8 + group
            k = k0 + panel * 8 * 256 + d
            b0 = tl.load(k, key < NK, 0)
            b1 = tl.load(k + 4, key < NK, 0)
            c0, c1, c2, c3 = scores[panel]
            updated += (_warp_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),)
        scores = updated

    masked = ()
    m0 = tl.full((32,), -float("inf"), tl.float32)
    m1 = m0
    for panel in tl.static_range(N // 8):
        key = panel * 8 + 2 * pair
        x0, x1, x2, x3 = scores[panel]
        x0 = tl.where((key < NK) & (key <= limit0), x0 * scale, -float("inf"))
        x1 = tl.where((key + 1 < NK) & (key + 1 <= limit0), x1 * scale, -float("inf"))
        x2 = tl.where((key < NK) & (key <= limit1), x2 * scale, -float("inf"))
        x3 = tl.where((key + 1 < NK) & (key + 1 <= limit1), x3 * scale, -float("inf"))
        masked += ((x0, x1, x2, x3),)
        m0 = tl.maximum(m0, tl.maximum(x0, x1))
        m1 = tl.maximum(m1, tl.maximum(x2, x3))
    m0 = tl.maximum(m0, _shuffle_xor(m0, 1))
    m0 = tl.maximum(m0, _shuffle_xor(m0, 2))
    m1 = tl.maximum(m1, _shuffle_xor(m1, 1))
    m1 = tl.maximum(m1, _shuffle_xor(m1, 2))
    m0 = tl.where(limit0 >= 0, m0, 0.0)
    m1 = tl.where(limit1 >= 0, m1, 0.0)

    probs = ()
    z0 = zero
    z1 = zero
    for panel in tl.static_range(N // 8):
        x0, x1, x2, x3 = masked[panel]
        p0 = tl.exp2(x0 - m0)
        p1 = tl.exp2(x1 - m0)
        p2 = tl.exp2(x2 - m1)
        p3 = tl.exp2(x3 - m1)
        z0 += p0 + p1
        z1 += p2 + p3
        # The QK accumulator's two keys in each lane become one PV A word.
        probs += ((_bf16_pair(p0, p1), _bf16_pair(p2, p3)),)
    z0 += _shuffle_xor(z0, 1)
    z0 += _shuffle_xor(z0, 2)
    z1 += _shuffle_xor(z1, 1)
    z1 += _shuffle_xor(z1, 2)
    inv_z0 = tl.div_rn(1.0, z0)
    inv_z1 = tl.div_rn(1.0, z1)

    v_head = v_words + (head // 8) * 64
    o0 = o_words + row0 * 2048 + head * 64 + pair
    o1 = o_words + row1 * 2048 + head * 64 + pair
    parity = group % 2
    for channel in tl.range(0, 64, 4, loop_unroll_factor=4):
        c0, c1, c2, c3 = zero, zero, zero, zero
        for block in tl.static_range(N // 16):
            key = block * 16 + 2 * pair + parity
            v_channel = channel + group // 2
            b0 = _value_pair(v_head, key, v_channel, parity, NK)
            b1 = _value_pair(v_head, key + 8, v_channel, parity, NK)
            a0, a1 = probs[2 * block]
            a2, a3 = probs[2 * block + 1]
            c0, c1, c2, c3 = _warp_mma(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
        tl.store(o0 + channel, _bf16_pair(c0 * inv_z0, c1 * inv_z0), row0 < NQ)
        tl.store(o1 + channel, _bf16_pair(c2 * inv_z1, c3 * inv_z1), row1 < NQ)

    tl.store(L + row0 * 32 + head, m0 + tl.log2(z0), (pair == 0) & (row0 < NQ))
    tl.store(L + row1 * 32 + head, m1 + tl.log2(z1), (pair == 0) & (row1 < NQ))


@triton.jit
def _warp_single_sequence(Q, K, V, O, L, scale, NQ: tl.constexpr,
                          NK: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    first = tl.program_id(0) * M
    head = tl.program_id(1)
    FIRST_END: tl.constexpr = M if M < NQ else NQ
    FIRST_UPPER: tl.constexpr = FIRST_END + NK - NQ
    if N == 64 and FIRST_UPPER <= 32:
        upper = tl.minimum(first + M, NQ) + NK - NQ
        if FIRST_UPPER <= 16 and upper <= 16:
            _warp_short_tile(Q, K, V, O, L, scale, first, head, NQ, NK, 16)
        elif upper <= 32:
            _warp_short_tile(Q, K, V, O, L, scale, first, head, NQ, NK, 32)
        else:
            _warp_short_tile(Q, K, V, O, L, scale, first, head, NQ, NK, 64)
    else:
        _warp_short_tile(Q, K, V, O, L, scale, first, head, NQ, NK, N)


@triton.jit
def _attention_step(Q, K, V, ks, col, group, d, limit, key_len, scale, m, z, a,
                    S: tl.constexpr, MASKED: tl.constexpr):
    kth = ks + col
    if MASKED:
        key_ok = col < key_len
        k = tl.load(K + kth[:, None] * S[3] + group * S[4] + d[None, :] * S[5],
                    key_ok[:, None], 0)
        v = tl.load(V + kth[:, None] * S[6] + group * S[7] + d[None, :] * S[8],
                    key_ok[:, None], 0)
    else:
        k = tl.load(K + kth[:, None] * S[3] + group * S[4] + d[None, :] * S[5])
        v = tl.load(V + kth[:, None] * S[6] + group * S[7] + d[None, :] * S[8])
    score = tl.dot(Q, tl.trans(k)) * scale
    if MASKED:
        visible = (col[None, :] < limit[:, None]) & (col[None, :] < key_len)
        score = tl.where(visible, score, -float("inf"))
    new_m = tl.maximum(m, tl.max(score, 1))
    base = tl.where(new_m == -float("inf"), 0.0, new_m)
    p = tl.exp2(score - base[:, None])
    correction = tl.exp2(m - base)
    z = z * correction + tl.sum(p, 1)
    a = tl.dot(p.to(tl.bfloat16), v, a * correction[:, None])
    return new_m, z, a


@triton.jit
def _packed(Q, K, V, QO, KO, O, L, scale, S: tl.constexpr, BATCH: tl.constexpr,
            MT: tl.constexpr, BN: tl.constexpr,
            REVERSE: tl.constexpr, SPLIT_MASK: tl.constexpr):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    if REVERSE:
        tile = tl.num_programs(0) - 1 - tile
    if BATCH == 1:
        seq = 0
        qs = tl.load(QO)
        qe = tl.load(QO + S[14])
        first = qs + tile * MT
    else:
        request = tl.arange(0, triton.next_power_of_2(BATCH))
        qb = tl.load(QO + request * S[14], request < BATCH, 0)
        qn = tl.load(QO + (request + 1) * S[14], request < BATCH, 0)
        count = tl.cdiv(qn - qb, MT)
        end = tl.cumsum(count)
        owns = (tile < end) & (end - count <= tile)
        seq = tl.sum(tl.where(owns, request, 0), 0)
        qs = tl.sum(tl.where(owns, qb, 0), 0)
        qe = tl.sum(tl.where(owns, qn, 0), 0)
        first = qs + (tile - tl.sum(tl.where(owns, end - count, 0), 0)) * MT

    if first < qe:
        ks = tl.load(KO + seq * S[15])
        ke = tl.load(KO + (seq + 1) * S[15])
        key_len = ke - ks
        x = tl.arange(0, MT * 8)
        row = first + x // 8
        head = group * 8 + x % 8
        d = tl.arange(0, 128)
        col = tl.arange(0, BN)
        active_row = (row >= qs) & (row < qe)
        limit = row + 1 + key_len - qe
        high = tl.maximum(0, tl.minimum(first + MT, qe) + key_len - qe)
        q = tl.load(Q + row[:, None] * S[0] + head[:, None] * S[1] + d[None, :] * S[2],
                    active_row[:, None] & (limit[:, None] > 0), 0)
        m = tl.full((MT * 8,), -float("inf"), tl.float32)
        z = tl.zeros((MT * 8,), tl.float32)
        a = tl.zeros((MT * 8, 128), tl.float32)
        split = 0
        if SPLIT_MASK:
            split = tl.maximum(0, first + 1 + key_len - qe) // BN * BN
            for start in range(0, split, BN):
                m, z, a = _attention_step(
                    q, K, V, ks, start + col, group, d, limit, key_len, scale, m, z, a, S, False,
                )
        for start in range(split, high, BN):
            m, z, a = _attention_step(
                q, K, V, ks, start + col, group, d, limit, key_len, scale, m, z, a, S, True,
            )
        # torch.softmax returns NaN for an all-masked, nonempty KV slice.
        # The reference leaves the zero-initialized output for empty KV slices.
        out = tl.where(key_len == 0, 0.0, a / z[:, None])
        tl.store(O + row[:, None] * S[9] + head[:, None] * S[10] + d[None, :] * S[11],
                 out, active_row[:, None])
        tl.store(L + row * S[12] + head * S[13], m + tl.log2(z), active_row)


# The producer-ring and Tensor Core barriers follow the Triton Gluon tutorial
# on warp specialization (triton-lang/triton, MIT).
@gluon.jit
def _load_tiles(Q, K, V, qbuf, kbuf, vbuf, qready, ready, free, first, ks, group,
                blocks, BN: gl.constexpr, STAGES: gl.constexpr):
    mbarrier.expect(qready, Q.block_type.nbytes)
    tma.async_copy_global_to_shared(Q, [first, group, 0, 0], qready, qbuf)
    for i in range(blocks):
        slot = i % STAGES
        if i >= STAGES:
            mbarrier.wait(free.index(slot), (i // STAGES - 1) & 1)
        barrier = ready.index(slot)
        mbarrier.expect(barrier, K.block_type.nbytes + V.block_type.nbytes)
        tma.async_copy_global_to_shared(K, [ks + i * BN, group, 0], barrier, kbuf.index(slot))
        tma.async_copy_global_to_shared(V, [ks + i * BN, group, 0], barrier, vbuf.index(slot))


@gluon.jit
def _matrix_pipeline(qbuf, kbuf, vbuf, qready, ready, free, score_ready,
                     score_read, prob_ready, out_ready, scores, probs, accum, blocks,
                     MT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr):
    mbarrier.wait(qready, 0)
    for i in range(blocks):
        slot = i % STAGES
        mbarrier.wait(ready.index(slot), (i // STAGES) & 1)
        if i > 0:
            mbarrier.wait(score_read, (i - 1) & 1)
        keys = kbuf.index(slot).reshape((BN, 128)).permute((1, 0))
        tcgen05_mma(qbuf.reshape((MT * 8, 128)), keys, scores, use_acc=False,
                    mbarriers=[score_ready])
        if i > 0:
            prev = i - 1
            mbarrier.wait(prob_ready, prev & 1)
            vals = vbuf.index(prev % STAGES).reshape((BN, 128))
            tcgen05_mma(probs, vals, accum, use_acc=prev > 0,
                        mbarriers=[out_ready, free.index(prev % STAGES)])
    if blocks > 0:
        last = blocks - 1
        mbarrier.wait(prob_ready, last & 1)
        vals = vbuf.index(last % STAGES).reshape((BN, 128))
        tcgen05_mma(probs, vals, accum, use_acc=last > 0, mbarriers=[out_ready])


@gluon.jit
def _softmax_pipeline(O, L, score_ready, score_read, prob_ready, out_ready,
                      scores, probs, accum, first, qe, group, key_len, blocks, scale,
                      MT: gl.constexpr, BN: gl.constexpr, MARGIN: gl.constexpr,
                      SCORE_LAYOUT: gl.constexpr, PROB_LAYOUT: gl.constexpr, OUT_LAYOUT: gl.constexpr):
    r = gl.arange(0, MT * 8, layout=gl.SliceLayout(1, SCORE_LAYOUT))
    c = gl.arange(0, BN, layout=gl.SliceLayout(0, SCORE_LAYOUT))
    limit = first + r // 8 + 1 + key_len - qe
    m = gl.full((MT * 8,), -float("inf"), gl.float32, layout=gl.SliceLayout(1, SCORE_LAYOUT))
    sums = gl.full((MT * 8,), 0.0, gl.float32, layout=gl.SliceLayout(1, SCORE_LAYOUT))
    for i in range(blocks):
        mbarrier.wait(score_ready, i & 1)
        score = scores.load(SCORE_LAYOUT)
        # Only the four softmax warps share this barrier. All TMEM score
        # reads must finish before the matrix warp reuses the buffer.
        gate = gl.inline_asm_elementwise("bar.sync 7, 128; mov.b32 $0, $1;", "=r,r", [i],
                                         dtype=gl.int32, is_pure=False, pack=1)
        mbarrier.arrive(score_read, pred=gate >= 0)
        score = gl.where(i * BN + c[None, :] < limit[:, None],
                         score * scale, -float("inf"))
        tile_max = gl.max(score, 1)
        new_m = gl.where(tile_max > m, tile_max + MARGIN, m)
        base = gl.where(new_m == -float("inf"), 0.0, new_m)
        p = gl.exp2(score - base[:, None])
        alpha = gl.exp2(m - base)
        sums = sums * alpha + gl.sum(p, 1)
        if i > 0:
            mbarrier.wait(out_ready, (i - 1) & 1)
            if gl.max((new_m != m).to(gl.int32), 0) != 0:
                a = accum.load(OUT_LAYOUT)
                correction = gl.convert_layout(alpha, gl.SliceLayout(1, OUT_LAYOUT))
                accum.store(a * correction[:, None])
        m = new_m
        probs.store(gl.convert_layout(p.to(gl.bfloat16), PROB_LAYOUT))
        gate = gl.inline_asm_elementwise("bar.sync 7, 128; mov.b32 $0, $1;", "=r,r", [i],
                                         dtype=gl.int32, is_pure=False, pack=1)
        mbarrier.arrive(prob_ready, pred=gate >= 0)

    den = gl.convert_layout(sums, gl.SliceLayout(1, OUT_LAYOUT))
    if blocks > 0:
        mbarrier.wait(out_ready, (blocks - 1) & 1)
        out = accum.load(OUT_LAYOUT) / den[:, None]
    else:
        zero_or_nan = gl.where(key_len == 0, 0.0, float("nan"))
        out = gl.full((MT * 8, 128), 0.0, gl.float32, OUT_LAYOUT) + zero_or_nan
    x = gl.arange(0, MT * 8, layout=gl.SliceLayout(1, OUT_LAYOUT))
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, OUT_LAYOUT))
    row = first + x // 8
    head = group * 8 + x % 8
    gl.store(O + row[:, None] * 4096 + head[:, None] * 128 + d[None, :], out,
             row[:, None] < qe)
    logz = gl.convert_layout(m + gl.log2(sums), gl.SliceLayout(1, OUT_LAYOUT))
    gl.store(L + row * 32 + head, logz, row < qe)


@gluon.jit
def _gluon_long(Q, K, V, QO, KO, O, L, scale, BATCH: gl.constexpr,
                MT: gl.constexpr, BN: gl.constexpr, STAGES: gl.constexpr,
                BUCKET_REVERSE: gl.constexpr, MARGIN: gl.constexpr, LEGACY_TMEM: gl.constexpr):
    tile = gl.program_id(0) // 4
    group = gl.program_id(0) % 4
    if BUCKET_REVERSE:
        tile = gl.num_programs(0) // 4 - 1 - tile
    req = gl.arange(0, triton.next_power_of_2(BATCH), layout=gl.BlockedLayout([1], [32], [4], [0]))
    if LEGACY_TMEM:
        qb = gl.load(QO + req, req < BATCH, 0)
        qn = gl.load(QO + req + 1, req < BATCH, 0)
    else:
        # Preserve the distributed layout of the offset vector on Gluon builds
        # whose generic load returns an undistributed block type.
        qb, qn = gl.inline_asm_elementwise(
            """
            {
                .reg .pred valid;
                setp.ne.b32 valid, $4, 0;
                mov.b32 $0, 0;
                mov.b32 $1, 0;
                @valid ld.global.b32 $0, [$2];
                @valid ld.global.b32 $1, [$3];
            }
            """,
            "=r,=r,l,l,r", [QO + req, QO + req + 1, (req < BATCH).to(gl.int32)],
            dtype=(gl.int32, gl.int32), is_pure=True, pack=1,
        )
    count = (qn - qb + MT - 1) // MT
    end = gl.associative_scan(count, 0, _add_counts)
    owns = (tile < end) & (end - count <= tile)
    seq = gl.sum(gl.where(owns, req, 0), 0)
    qs = gl.sum(gl.where(owns, qb, 0), 0)
    qe = gl.sum(gl.where(owns, qn, 0), 0)
    # Start at the last tile of each request, where the causal window is largest.
    first = qs + gl.sum(gl.where(owns, end - 1 - tile, 0), 0) * MT
    if first < qe:
        ks = gl.load(KO + seq)
        ke = gl.load(KO + seq + 1)
        key_len = ke - ks
        high = gl.maximum(0, gl.minimum(first + MT, qe) + key_len - qe)
        blocks = (high + BN - 1) // BN
        qbuf = gl.allocate_shared_memory(gl.bfloat16, Q.block_type.shape, Q.layout)
        kbuf = gl.allocate_shared_memory(gl.bfloat16, [STAGES] + K.block_type.shape, K.layout)
        vbuf = gl.allocate_shared_memory(gl.bfloat16, [STAGES] + V.block_type.shape, V.layout)
        qready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        handoff = gl.allocate_shared_memory(gl.int64, [4, 1], mbarrier.MBarrierLayout())
        for i in gl.static_range(4):
            mbarrier.init(handoff.index(i), count=1)
        score_ready = handoff.index(0)
        score_read = handoff.index(1)
        prob_ready = handoff.index(2)
        out_ready = handoff.index(3)
        ready = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
        free = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
        mbarrier.init(qready, count=1)
        for slot in gl.static_range(STAGES):
            mbarrier.init(ready.index(slot), count=1)
            mbarrier.init(free.index(slot), count=1)
        score_t: gl.constexpr = TensorMemoryLayout([MT * 8, BN], col_stride=1)
        prob_t: gl.constexpr = TensorMemoryLayout([MT * 8, BN], col_stride=1)
        out_t: gl.constexpr = TensorMemoryLayout([MT * 8, 128], col_stride=1)
        scores = allocate_tensor_memory(gl.float32, [MT * 8, BN], score_t)
        probs = allocate_tensor_memory(gl.bfloat16, [MT * 8, BN], prob_t)
        accum = allocate_tensor_memory(gl.float32, [MT * 8, 128], out_t)
        if LEGACY_TMEM:
            score_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (MT * 8, BN), score_t, 4)
            prob_layout: gl.constexpr = get_tmem_reg_layout(gl.bfloat16, (MT * 8, BN), prob_t, 4)
            out_layout: gl.constexpr = get_tmem_reg_layout(gl.float32, (MT * 8, 128), out_t, 4)
        else:
            score_layout: gl.constexpr = scores.get_reg_layout(4)
            prob_layout: gl.constexpr = probs.get_reg_layout(4)
            out_layout: gl.constexpr = accum.get_reg_layout(4)
        gl.warp_specialize([
            (_softmax_pipeline, (O, L, score_ready, score_read, prob_ready, out_ready,
                                  scores, probs, accum, first, qe, group, key_len,
                                  blocks, scale, MT, BN, MARGIN, score_layout, prob_layout, out_layout)),
            (_load_tiles, (Q, K, V, qbuf, kbuf, vbuf, qready, ready, free, first, ks, group,
                           blocks, BN, STAGES)),
            (_matrix_pipeline, (qbuf, kbuf, vbuf, qready, ready, free, score_ready, score_read,
                                prob_ready, out_ready, scores, probs, accum, blocks, MT, BN, STAGES)),
        ], [1, 1], [24, 24])
        mbarrier.invalidate(qready)
        for i in gl.static_range(4):
            mbarrier.invalidate(handoff.index(i))
        for slot in gl.static_range(STAGES):
            mbarrier.invalidate(ready.index(slot))
            mbarrier.invalidate(free.index(slot))


@gluon.jit
def _add_counts(a, b):
    return a + b


def _descriptor_eligible(q, k, v, qo, ko, out, lse):
    if not _HAS_TMEM_COL_STRIDE or not all(t.is_contiguous() for t in (q, k, v, qo, ko, out, lse)):
        return False
    # Tensor maps require 16-byte base alignment even for contiguous views.
    if (q.data_ptr() | k.data_ptr() | v.data_ptr()) & 15:
        return False
    # The wide tile compiled to 164156 bytes of shared memory. Round up to KiB.
    # Both tiles use datacenter Blackwell tensor-memory instructions.
    properties = torch.cuda.get_device_properties(q.device)
    return properties.major == 10 and properties.shared_memory_per_block_optin >= 161 * 1024


def _launch_gluon(q, k, v, qo, ko, out, lse, scale, batch, config):
    mt, bn, stages, warps, bucket_reverse, margin = config
    nq = q.shape[0]
    q_desc = GluonTensorDescriptor(q, [nq, 4, 8, 128], [4096, 1024, 128, 1],
                                   [mt, 1, 8, 128], gl.NVMMASharedLayout(128, 16, rank=4))
    # A contiguous tensor can have an arbitrary stride along a size-one axis.
    k_desc = GluonTensorDescriptor(k, list(k.shape), [512, 128, 1], [bn, 1, 128],
                                   gl.NVMMASharedLayout(128, 16, rank=3))
    v_desc = GluonTensorDescriptor(v, list(v.shape), [512, 128, 1], [bn, 1, 128],
                                   gl.NVMMASharedLayout(128, 16, rank=3))
    tiles = (nq + (mt - 1) * batch) // mt
    _gluon_long[(tiles * 4,)](q_desc, k_desc, v_desc, qo, ko, out, lse, scale,
                              batch, mt, bn, stages, bucket_reverse, margin, get_tmem_reg_layout is not None,
                              num_warps=warps)


def run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse):
    """Write bottom-right causal GQA and base-2 log-sum-exp to supplied tensors."""
    nq, nk, batch = q.shape[0], k.shape[0], qo_indptr.shape[0] - 1
    if nq == 0:
        return
    scale = sm_scale * 1.4426950408889634
    if nq >= 512 and nk > 0 and _descriptor_eligible(q, k, v, qo_indptr, kv_indptr, output, lse):
        config = _LONG_CONFIGS[4096 if nq >= 4096 else 512]
        _launch_gluon(q, k, v, qo_indptr, kv_indptr, output, lse, scale, batch, config)
        return

    strides = (*q.stride(), *k.stride(), *v.stride(), *output.stride(), *lse.stride())
    if nq == nk == batch == 1:
        _, warps, stages = _SHORT_CONFIGS[1]
        _one_key[(32,)](q, k, v, output, lse, scale, strides, num_warps=warps, num_stages=stages)
    elif batch == 1 and nq <= 64 and 0 < nk <= 8:
        key_tile = _TINY_KEY_TILE[nk]
        _, warps, stages = _SHORT_CONFIGS[key_tile]
        _tiny[(nq, 32)](
            q, k, v, output, lse, scale, strides, nq, nk,
            key_tile, num_warps=warps, num_stages=stages,
        )
    elif batch == 1 and nq <= 64 and 0 < nk <= 64:
        key_tile = 16 if nk <= 16 else 32 if nk <= 32 else 64
        if strides == _WARP_SHORT_STRIDES and not (
            (q.data_ptr() | k.data_ptr() | v.data_ptr() | output.data_ptr()) & 3
        ):
            mt, warps, stages = _WARP_SHORT_CONFIGS[key_tile]
            _warp_single_sequence[(triton.cdiv(nq, mt), 32)](
                q, k, v, output, lse, scale, nq, nk, mt, key_tile,
                num_warps=warps, num_stages=stages,
            )
        else:
            mt, warps, stages = _SHORT_CONFIGS[key_tile]
            _single_sequence[(triton.cdiv(nq, mt), 32)](
                q, k, v, output, lse, scale, strides, nq, nk, mt, key_tile,
                num_warps=warps, num_stages=stages,
            )
    else:
        bucket = 4096 if nq >= 4096 else 512 if nq >= 512 else 0
        mt, bn, stages, warps, reverse_grid, split_mask = _PACKED_CONFIGS[bucket]
        strides += (qo_indptr.stride(0), kv_indptr.stride(0))
        tiles = (nq + (mt - 1) * batch) // mt
        _packed[(tiles, 4)](
            q, k, v, qo_indptr, kv_indptr, output, lse, scale, strides,
            batch, mt, bn, reverse_grid, split_mask, num_warps=warps, num_stages=stages,
        )


# D0.2 MMA operand ledger [MEASURED, B200 probe_m0_routes.py, 8169a8a].
# Triton 3.5.0, locked at SM 1500 MHz and memory 3996 MHz. The probe
# synchronized all 16 launches and checked TTGIR and native SASS.
# Empty Q returned without a launch. _gluon_long is N/A on this compiler
# because TensorMemoryLayout lacks col_stride.
#
# Control specializations (cubin prefix, stages/warps, SASS byte ranges):
# wl0 _tiny 0f7af2ca162f 3/1 and wl1 _one_key d8491eedb67c 3/1: no MMA.
# wl2 _single_sequence 4ccb9c5a4981 1/4: HMMA 810-1780,
# STS 510-1100, LDSM 580-1500, STSM 1220-1cd0, LDS d90-1d60.
# wl3 _packed 0d13c41611ee 1/4: HMMA 1400-20e0,
# STS 750-1ea0, LDSM 10a0-2030, STSM 1ef0-2e70, LDS 1950-2f20.
# The following _packed specializations all use 3 stages and 4 warps.
# wl4 f8e28f0a4e91: UTCHMMA 3680-13fa0, LDTM 3b50-158c0,
# STTM 2690-137a0, LDGSTS 2a80-14a40, STS 2d0-18b90,
# LDSM 17fa0-18ee0, LDS b0-19520.
# wl5 0c836b5d7da5: UTCHMMA 3320-13c30, LDTM 37f0-15550,
# STTM 22f0-13430, LDGSTS 2710-146d0, STS 2d0-18820,
# LDSM 17c30-18b70, LDS b0-191b0.
# wl14 e1c8d1a36044: UTCHMMA 29a0-fb40, LDTM 2ee0-10fc0,
# STTM 1420-f150, LDGSTS 1b70-105d0, STS 2b0-129e0,
# LDSM 12460-12d70, LDS 90-12eb0, STSM 12d50.
# Large strided-Q 0fce521859fc: UTCHMMA 3690-13fc0, LDTM 3b60-158b0,
# STTM 26a0-137c0, LDGSTS 2a90-14a60, STS 2d0-18ba0,
# LDSM 17f80-19000, LDS b0-19730. Grid (1049, 4), shared 132096 B.
#
# Short single-sequence (wl2) and packed HMMA (wl3):
# QK accumulates in FP32 registers. Softmax writes BF16 P from the QK layout
# through STSM.16.M88.4. LDSM.16.M88.4 reads P into the PV A fragment, with
# a new lane assignment for the same query rows on M and key positions on
# the reduction axis. Packed PV keeps FP32 C in registers through rescaling,
# with query rows and heads on M and value channels on N.
# Shared exchanges: Q and K use STS.128 -> LDSM.16.M88.4 for QK A and B.
# V uses STS.128 -> LDSM.16.MT88.4 for PV B. Row max and sum use scalar
# STS -> LDS before PV. Output reorder uses STSM.16.M88.4 -> LDS.128.
#
# Packed TCGEN05 (wl4, wl5, wl14 and large strided Q): QK writes FP32
# scores to TMEM and LDTM feeds softmax.
# STTM writes BF16 P to the PV A tile, distinct from FP32 C. UTCHMMA reads
# A directly from TMEM in the full and masked paths where emitted.
# P packs query tokens and heads on M and keys on the reduction axis. PV C
# keeps query tokens and heads on M and value channels on N in TMEM across
# iterations, with LDTM -> register rescale -> STTM.
# Packed shared exchanges: STS.128 stages Q for QK A. LDGSTS stages K and V
# for QK B and PV B in both paths. Each feeds a UTCHMMA shared descriptor.
# Output reorder uses STS.128 -> LDSM.16.M88.4. Where emitted, LSE reorder
# uses STSM.16.M88 -> LDSM.16.M88.
#
# Descriptor route [MEASURED, prior probe_mma_ledger.py on GB300 and
# B200-target disassembly]: LDTM feeds softmax, STTM writes distinct BF16 P,
# and UTCHMMA consumes P from TMEM in the loop and drain. FP32 PV C uses
# TMEM with register rescaling. UTMALDG.4D stages Q for QK A. UTMALDG.3D
# stages K and V for QK B and PV B. Each feeds a UTCHMMA shared descriptor.
# Scalar STS -> LDS transports the cross-warp rescale predicate.
