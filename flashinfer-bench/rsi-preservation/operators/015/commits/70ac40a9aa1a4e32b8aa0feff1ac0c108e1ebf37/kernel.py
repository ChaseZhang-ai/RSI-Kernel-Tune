"""Destination-passing paged causal attention with four query heads per KV head.

The separate short-window and empty-prefix work follows the scheduling ideas in
QianQu's CompoundingKernel-Explorer, FlashInfer 015. The grouped tensor-core
tiles use online softmax as in RSI-Kernel-Tune's H100 causal GQA schedule.
This is an independent Triton implementation.

https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/015_gqa_paged_prefill_causal_h32_kv8_d128_ps1
https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/blob/main/kernels/attention/attn_fwd_gqa16/h100/gen2/kernel.py
"""
import math
import os

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


# Starting tile widths and warp count from the dispatch shape.
_EMPTY_ROW_TILES = (1, 4)
_SHORT_PAGE_TILES = (1, 1, 2, 4, 4)
_DOT_CONFIGS = {
    # (split-capable, at most two queries): (page tile, warps)
    (False, False): (32, 4),
    (False, True): (64, 4),
    (True, False): (64, 4),
    (True, True): (64, 4),
}
_DIRECT_CONFIGS = {
    # (at most four pages): (warp count, pipeline stages)
    True: (2, 1),
    False: (4, 1),
}
_DIRECT_DOT_PAGES = 64
_SPLIT_WIDTH = 128


@triton.jit
def _active_tile(QO, KO, tile, REQUESTS: tl.constexpr, R: tl.constexpr, TQ: tl.constexpr):
    if REQUESTS == 1:
        qs = tl.load(QO)
        qe = tl.load(QO + 1)
        ks = tl.load(KO)
        ke = tl.load(KO + 1)
        active = tl.minimum(qe - qs, ke - ks)
        query = qe - active + tile * TQ
    else:
        r = tl.arange(0, R)
        qs_vec = tl.load(QO + r, r < REQUESTS, 0)
        qe_vec = tl.load(QO + r + 1, r < REQUESTS, 0)
        ks_vec = tl.load(KO + r, r < REQUESTS, 0)
        ke_vec = tl.load(KO + r + 1, r < REQUESTS, 0)
        active_vec = tl.minimum(qe_vec - qs_vec, ke_vec - ks_vec)
        tiles = tl.cdiv(active_vec, TQ)
        end = tl.cumsum(tiles)
        req = tl.sum((end <= tile).to(tl.int32), 0)
        start = tl.sum(tl.where(r == req, end - tiles, 0), 0)
        qe = tl.load(QO + req + 1, req < REQUESTS, 0)
        ks = tl.load(KO + req, req < REQUESTS, 0)
        ke = tl.load(KO + req + 1, req < REQUESTS, 0)
        active = tl.sum(tl.where(r == req, active_vec, 0), 0)
        query = qe - active + (tile - start) * TQ
    return query, qe, ks, ke


@triton.jit
def _online(Q, K, V, Pages, query, qe, first, last, ke, h, scale,
            M: tl.constexpr, N: tl.constexpr, SPLIT_PART: tl.constexpr = False):
    m = tl.arange(0, M)
    d = tl.arange(0, 128)
    n = tl.arange(0, N)
    row = query + m // 4
    head = h * 4 + m % 4
    cutoff = row + ke - qe + 1
    q = tl.load(Q + row[:, None] * 4096 + head[:, None] * 128 + d[None, :],
                row[:, None] < qe, 0)
    max_logit = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0, tl.float32)
    accum = tl.full((M, 128), 0, tl.float32)
    limit = tl.minimum(last, query + M // 4 + ke - qe)
    for key in range(first, limit, N):
        index = key + n
        page = tl.load(Pages + index, index < limit, 0)
        kv = page[:, None].to(tl.int64) * 1024 + h * 128 + d[None, :]
        k = tl.load(K + kv, index[:, None] < limit, 0)
        score = tl.dot(q, tl.trans(k)) * scale
        score = tl.where((index[None, :] < cutoff[:, None]) & (index[None, :] < limit),
                         score, -float("inf"))
        next_max = tl.maximum(max_logit, tl.max(score, 1))
        center = next_max
        if SPLIT_PART:
            # Rows with no visible keys in this partition keep zero mass.
            center = tl.where(next_max == -float("inf"), 0.0, next_max)
        p = tl.exp2(score - center[:, None])
        correction = tl.exp2(max_logit - center)
        denom = denom * correction + tl.sum(p, 1)
        v = tl.load(V + kv, index[:, None] < limit, 0)
        accum = tl.dot(p.to(tl.bfloat16), v, accum * correction[:, None])
        max_logit = next_max
    return accum, max_logit, denom


@triton.jit
def _store(O, L, query, qe, h, accum, peak, denom, M: tl.constexpr):
    m = tl.arange(0, M)
    d = tl.arange(0, 128)
    row = query + m // 4
    head = h * 4 + m % 4
    tl.store(O + row[:, None] * 4096 + head[:, None] * 128 + d[None, :],
             accum / denom[:, None], row[:, None] < qe)
    tl.store(L + row * 32 + head, peak + tl.log2(denom), row < qe)


@triton.jit
def _zeros(QO, KO, O, L, Desc, tile, q_count,
           REQUESTS: tl.constexpr, R: tl.constexpr, ZQ: tl.constexpr):
    row = tile * ZQ + tl.arange(0, ZQ)
    if REQUESTS == 1:
        end = tl.load(QO + 1)
        keys = tl.load(KO + 1) - tl.load(KO)
        empty = row < end - keys
    else:
        r = tl.arange(0, R)
        qs = tl.load(QO + r, r < REQUESTS, q_count)
        qe = tl.load(QO + r + 1, r < REQUESTS, 0)
        keys = tl.load(KO + r + 1, r < REQUESTS, 0) - tl.load(KO + r, r < REQUESTS, 0)
        start = tl.maximum(qs, qe - keys)
        # Empty-prefix boundaries are monotonic across requests.
        active_start = tl.max(tl.where(row[:, None] >= qs[None, :], start[None, :], 0), 1)
        empty = row < active_start
    empty = empty & (row < q_count)
    d = tl.arange(0, 4096)
    h = tl.arange(0, 32)
    if ZQ >= 4:
        if tl.sum(empty.to(tl.int32), 0) == ZQ:
            Desc.store([tile * ZQ * 32, 0], tl.full((ZQ * 32, 128), 0, tl.bfloat16))
        else:
            tl.store(O + row[:, None] * 4096 + d[None, :], 0, empty[:, None])
    else:
        tl.store(O + row[:, None] * 4096 + d[None, :], 0, empty[:, None])
    tl.store(L + row[:, None] * 32 + h[None, :], -float("inf"), empty[:, None])


@triton.jit
def _short(Q, K, V, Pages, O, L, row, qe, ks, ke, head_group, scale,
           HEADS: tl.constexpr, SHORT: tl.constexpr):
    h = head_group * HEADS + tl.arange(0, HEADS)
    kh = head_group // (4 // HEADS)
    d = tl.arange(0, 128)
    n = tl.arange(0, SHORT)
    cutoff = row + ke - qe + 1
    idx = ks + n
    page = tl.load(Pages + idx, idx < cutoff, 0)
    addr = page[:, None].to(tl.int64) * 1024 + kh * 128 + d[None, :]
    q = tl.load(Q + row * 4096 + h[:, None] * 128 + d[None, :]).to(tl.float32)
    k = tl.load(K + addr, idx[:, None] < cutoff, 0).to(tl.float32)
    score = tl.sum(q[:, None, :] * k[None, :, :], 2) * scale
    v = tl.load(V + addr, idx[:, None] < cutoff, 0).to(tl.float32)
    if SHORT == 1:
        output = tl.broadcast_to(tl.reshape(v, (1, 128)), (HEADS, 128))
        lse = tl.reshape(score, (HEADS,))
    else:
        score = tl.where(idx[None, :] < cutoff, score, -float("inf"))
        peak = tl.max(score, 1)
        p = tl.exp2(score - peak[:, None])
        denom = tl.sum(p, 1)
        output = tl.sum(p[:, :, None] * v[None, :, :], 1) / denom[:, None]
        lse = peak + tl.log2(denom)
    tl.store(O + row * 4096 + h[:, None] * 128 + d[None, :], output)
    tl.store(L + row * 32 + h, lse)


@triton.jit
def _direct_dot(Q, K, V, Pages, O, L, row, ks, cutoff, group, scale,
                N: tl.constexpr):
    m = tl.arange(0, 16)
    d = tl.arange(0, 128)
    head = group * 4 + m % 4
    index = ks + tl.arange(0, N)
    visible = index < cutoff
    page = tl.load(Pages + index, visible, 0).to(tl.int64)
    kv = page[:, None] * 1024 + group * 128 + d[None, :]
    q = tl.load(Q + row * 4096 + head[:, None] * 128 + d[None, :], m[:, None] < 4, 0)
    k = tl.load(K + kv, visible[:, None], 0)
    score = tl.where(visible[None, :], tl.dot(q, tl.trans(k)) * scale, -float("inf"))
    peak = tl.max(score, 1)
    weight = tl.exp2(score - peak[:, None])
    mass = tl.sum(weight, 1)
    v = tl.load(V + kv, visible[:, None], 0)
    accum = tl.dot(weight.to(tl.bfloat16), v)
    tl.store(O + row * 4096 + head[:, None] * 128 + d[None, :],
             accum / mass[:, None], m[:, None] < 4)
    tl.store(L + row * 32 + head, peak + tl.log2(mass), m < 4)


@triton.jit
def _direct_rows(Q, K, V, QO, KO, Pages, O, L, scale, prefix,
                 REQUESTS: tl.constexpr, R: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    if pid < prefix:
        d = tl.arange(0, 4096)
        h = tl.arange(0, 32)
        tl.store(O + pid * 4096 + d, 0)
        tl.store(L + pid * 32 + h, -float("inf"))
    else:
        row = prefix + (pid - prefix) // 8
        group = (pid - prefix) % 8
        if REQUESTS == 1:
            qe = tl.load(QO + 1)
            ks = tl.load(KO)
            ke = tl.load(KO + 1)
        else:
            r = tl.arange(0, R)
            ends = tl.load(QO + r + 1, r < REQUESTS, 0)
            req = tl.sum(((r < REQUESTS) & (ends <= row)).to(tl.int32), 0)
            qe = tl.load(QO + req + 1)
            ks = tl.load(KO + req)
            ke = tl.load(KO + req + 1)
        cutoff = row + ke - qe + 1
        if cutoff > ks:
            if N <= 4:
                _short(Q, K, V, Pages, O, L, row, qe, ks, ke, group, scale, 4, N)
            else:
                _direct_dot(Q, K, V, Pages, O, L, row, ks, cutoff, group, scale, N)
        else:
            h = group * 4 + tl.arange(0, 4)
            d = tl.arange(0, 512)
            tl.store(O + row * 4096 + group * 512 + d, 0)
            tl.store(L + row * 32 + h, -float("inf"))


@triton.jit
def _fused(Q, K, V, QO, KO, Pages, O, L, Desc, scale, active_ctas, q_count,
           REQUESTS: tl.constexpr, R: tl.constexpr, N: tl.constexpr, ZQ: tl.constexpr,
           SHORT: tl.constexpr, HEADS: tl.constexpr):
    pid = tl.program_id(0)
    if pid < active_ctas:
        if SHORT:
            query, qe, ks, ke = _active_tile(QO, KO, pid // (32 // HEADS), REQUESTS, R, 1)
            if (query < qe) & (ks < ke):
                _short(Q, K, V, Pages, O, L, query, qe, ks, ke, pid % (32 // HEADS), scale, HEADS, SHORT)
        else:
            query, qe, ks, ke = _active_tile(QO, KO, pid // 8, REQUESTS, R, 4)
            if (query < qe) & (ks < ke):
                group = pid % 8
                acc, peak, denom = _online(Q, K, V, Pages, query, qe, ks, ke, ke, group, scale, 16, N)
                _store(O, L, query, qe, group, acc, peak, denom, 16)
    else:
        _zeros(QO, KO, O, L, Desc, pid - active_ctas, q_count, REQUESTS, R, ZQ)


@triton.jit
def _partition(active, keys, SPLIT: tl.constexpr, CAP: tl.constexpr):
    width = SPLIT
    if CAP:
        width = tl.maximum(SPLIT, tl.cdiv(keys, CAP * SPLIT) * SPLIT)
    eligible = (active > 0) & (active <= 16) & (keys >= 512)
    return tl.where(eligible, tl.cdiv(keys, width), 1), width


@triton.jit
def _long_tasks(QO, KO, REQUESTS: tl.constexpr, R: tl.constexpr,
                SPLIT: tl.constexpr, CAP: tl.constexpr):
    r = tl.arange(0, R)
    qs = tl.load(QO + r, r < REQUESTS, 0)
    qe = tl.load(QO + r + 1, r < REQUESTS, 0)
    ks = tl.load(KO + r, r < REQUESTS, 0)
    ke = tl.load(KO + r + 1, r < REQUESTS, 0)
    active = tl.minimum(qe - qs, ke - ks)
    parts, _ = _partition(active, ke - ks, SPLIT, CAP)
    tasks = tl.cdiv(active, 4) * parts
    return r, active, parts, tasks


@triton.jit
def _long(Q, K, V, QO, KO, Pages, O, L, Desc, Partials, scale, active_ctas, q_count,
          REQUESTS: tl.constexpr, R: tl.constexpr, ZQ: tl.constexpr,
          SPLIT: tl.constexpr, CAP: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    if pid < active_ctas:
        h = pid % 8
        r, active_vec, part_vec, tasks = _long_tasks(QO, KO, REQUESTS, R, SPLIT, CAP)
        ends = tl.cumsum(tasks)
        for tile in range(pid // 8, tl.sum(tasks, 0), active_ctas // 8):
            req = tl.sum((ends <= tile).to(tl.int32), 0)
            relative = tile - tl.sum(tl.where(r == req, ends - tasks, 0), 0)
            parts = tl.sum(tl.where(r == req, part_vec, 0), 0)
            active = tl.sum(tl.where(r == req, active_vec, 0), 0)
            qe = tl.load(QO + req + 1)
            ks = tl.load(KO + req)
            ke = tl.load(KO + req + 1)
            local_q = relative // parts * 4
            query = qe - active + local_q
            if parts > 1:
                part = relative % parts
                _, width = _partition(active, ke - ks, SPLIT, CAP)
                first = ks + part * width
                last = tl.minimum(ke, first + width)
                acc, peak, denom = _online(Q, K, V, Pages, query, qe,
                                            first, last, ke, h, scale, 16, N, True)
                m = tl.arange(0, 16)
                d = tl.arange(0, 128)
                slot = ((part * REQUESTS + req) * 16 + local_q + m // 4) * 32 + h * 4 + m % 4
                addr = Partials + slot * 132
                valid = local_q + m // 4 < active
                tl.store(addr[:, None] + d[None, :], acc, valid[:, None])
                tl.store(addr + 128, peak, valid)
                tl.store(addr + 129, denom, valid)
            else:
                acc, peak, denom = _online(Q, K, V, Pages, query, qe,
                                            ks, ke, ke, h, scale, 16, 32)
                _store(O, L, query, qe, h, acc, peak, denom, 16)
    else:
        _zeros(QO, KO, O, L, Desc, pid - active_ctas, q_count, REQUESTS, R, ZQ)


@triton.jit
def _join(QO, KO, Partials, O, L, REQUESTS: tl.constexpr,
          SPLIT: tl.constexpr, CAP: tl.constexpr, PARTS: tl.constexpr):
    req = tl.program_id(0)
    qs = tl.load(QO + req)
    qe = tl.load(QO + req + 1)
    ks = tl.load(KO + req)
    ke = tl.load(KO + req + 1)
    keys = ke - ks
    active = tl.minimum(qe - qs, keys)
    parts, _ = _partition(active, keys, SPLIT, CAP)
    if parts > 1:
        head = tl.program_id(1)
        part = tl.arange(0, PARTS)
        d = tl.arange(0, 128)
        for local_q in range(active):
            slot = ((part * REQUESTS + req) * 16 + local_q) * 32 + head
            addr = Partials + slot * 132
            peak = tl.load(addr + 128, part < parts, -float("inf"))
            denom = tl.load(addr + 129, part < parts, 0)
            accum = tl.load(addr[:, None] + d[None, :], part[:, None] < parts, 0)
            maximum = tl.max(peak, 0)
            rescale = tl.exp2(peak - maximum)
            total = tl.sum(rescale * denom, 0)
            out = tl.sum(accum * rescale[:, None], 0) / total
            row = qe - active + local_q
            tl.store(O + row * 4096 + head * 128 + d, out)
            tl.store(L + row * 32 + head, maximum + tl.log2(total))


def run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse):
    total_q = q.shape[0]
    if not total_q:
        return
    requests = qo_indptr.numel() - 1
    keys = kv_indices.numel()
    request_block = triton.next_power_of_2(requests)
    scale = float(sm_scale) * math.log2(math.e)
    short = 0 < keys <= 4
    if (short and total_q <= 128) or (total_q <= 2 and 4 < keys <= _DIRECT_DOT_PAGES):
        warps, stages = _DIRECT_CONFIGS[short]
        n = _SHORT_PAGE_TILES[keys] if short else _DIRECT_DOT_PAGES
        prefix = max(0, total_q - keys) if requests == 1 else 0
        _direct_rows[(prefix + (total_q - prefix) * 8,)](
            q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, output, lse,
            scale, prefix, requests, request_block, n, num_warps=warps, num_stages=stages)
        return
    zq = _EMPTY_ROW_TILES[total_q >= 512]
    empty_ctas = triton.cdiv(total_q, zq)
    desc = TensorDescriptor(output, [total_q * 32, 128], [128, 1], [zq * 32, 128]) if zq >= 4 else None
    effective_sms = 0
    if keys >= 512:
        device_sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        try:
            target_sms = int(os.getenv("FK_TARGET_SMS", str(device_sms)))
        except ValueError:
            target_sms = device_sms
        effective_sms = min(device_sms, max(1, target_sms))
    split_capable = effective_sms >= 8
    n, warps = _DOT_CONFIGS[split_capable, total_q <= 2]
    if split_capable:
        split = _SPLIT_WIDTH
        requested_parts = triton.cdiv(keys, split)
        max_parts = min(requested_parts, effective_sms)
        part_tile = triton.next_power_of_2(max_parts)
        cap = effective_sms if requested_parts > effective_sms else 0
        partials = torch.empty((max_parts, requests, 16, 32, 132),
                               dtype=torch.float32, device=q.device)
        tiles = min(triton.cdiv(min(total_q, keys), 4) + requests - 1 + 4 * max_parts,
                    effective_sms // 8)
        active_ctas = 8 * tiles
        _long[(active_ctas + empty_ctas,)](
            q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, output, lse, desc, partials,
            scale, active_ctas, total_q, requests, request_block, zq, split, cap, n, num_warps=warps)
        _join[(requests, 32)](qo_indptr, kv_indptr, partials, output, lse,
                              requests, split, cap, part_tile, num_warps=warps)
    else:
        short = _SHORT_PAGE_TILES[keys] if keys <= 4 else 0
        heads = 1
        if short:
            active_ctas = min(total_q, keys) * (32 // heads)
        else:
            active_ctas = (triton.cdiv(min(total_q, keys), 4) + requests - 1) * 8
        _fused[(active_ctas + empty_ctas,)](
            q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, output, lse, desc,
            scale, active_ctas, total_q, requests, request_block, n, zq, short, heads, num_warps=warps)
