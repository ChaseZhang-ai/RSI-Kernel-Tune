"""Destination-passing causal paged MLA for FlashInfer-Bench 019.

The repository H100 seed informs CKV reuse and the online base-2 softmax.
The CompoundingKernel Explorer entry informs the short/long dispatch and
packing query tokens and heads into one MMA tile. This implementation is Triton.
"""
import os

import torch
import triton
import triton.language as tl


@triton.jit
def _sequence(QO, tile, batch, BT: tl.constexpr, BS: tl.constexpr):
    if BS == 1:
        return 0, tile * BT, tl.load(QO + 1), tl.load(QO)
    r = tl.arange(0, BS)
    start = tl.load(QO + r, r < batch, 0)
    end = tl.load(QO + r + 1, r < batch, 0)
    count = tl.cdiv(end - start, BT)
    after = tl.cumsum(count, 0)
    owns = (tile < after) & (tile >= after - count)
    seq = tl.sum(tl.where(owns, r, 0), 0)
    first = tl.sum(tl.where(owns, after - count, 0), 0)
    q0 = tl.sum(tl.where(owns, start, 0), 0)
    q1 = tl.sum(tl.where(owns, end, 0), 0)
    return seq, q0 + (tile - first) * BT, q1, q0


@triton.jit(do_not_specialize=["batch"])
def _direct(Q, R, C, E, QO, KO, Page, O, L, scale, batch,
            BS: tl.constexpr, BN: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    seq, _, end, _ = _sequence(QO, token, batch, 1, BS)
    k0 = tl.load(KO + seq)
    k1 = tl.load(KO + seq + 1)
    row = token * 16 + head
    n = tl.arange(0, BN)
    d = tl.arange(0, 512)
    e = tl.arange(0, 64)
    valid = n < k1 - k0 - (end - token) + 1
    page = tl.load(Page + k0 + n, valid, 0)
    q = tl.load(Q + row * 512 + d).to(tl.float32)
    r = tl.load(R + row * 64 + e).to(tl.float32)
    ck = tl.load(C + page[:, None] * 512 + d[None, :], valid[:, None], 0).to(tl.float32)
    kp = tl.load(E + page[:, None] * 64 + e[None, :], valid[:, None], 0).to(tl.float32)
    s = (tl.sum(ck * q[None, :], 1) + tl.sum(kp * r[None, :], 1)) * scale
    s = tl.where(valid, s, -float("inf"))
    m = tl.max(s, 0)
    p = tl.exp2(s - tl.where(m == -float("inf"), 0.0, m))
    z = tl.sum(p, 0)
    o = tl.sum(p[:, None] * ck, 0) / tl.where(z > 0, z, 1.0)
    o = tl.where((z == 0) & (k0 < k1), float("nan"), o)
    tl.store(O + row * 512 + d, o)
    tl.store(L + row, m + tl.log2(z))


@triton.jit(do_not_specialize=["batch"])
def _prefill(Q, R, C, E, QO, KO, Page, O, L, scale, batch,
             BS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr = 1):
    seq, first, end, _ = _sequence(QO, tl.program_id(0), batch, BM // 16, BS)
    if first < end:
        k0 = tl.load(KO + seq)
        k1 = tl.load(KO + seq + 1)
        kv_len = k1 - k0
        m = tl.arange(0, BM)
        n = tl.arange(0, BN)
        d = tl.arange(0, 512)
        e = tl.arange(0, 64)
        row = first * 16 + m
        token = first + m // 16
        q = tl.load(Q + row[:, None] * 512 + d[None, :], token[:, None] < end, 0)
        r = tl.load(R + row[:, None] * 64 + e[None, :], token[:, None] < end, 0)
        mx = tl.full((BM,), -float("inf"), tl.float32)
        z = tl.full((BM,), 0, tl.float32)
        if BM >= 64:
            acc = tl.full((512, BM), 0, tl.float32)
        else:
            acc = tl.full((BM, 512), 0, tl.float32)
        limit = tl.maximum(0, kv_len - end + tl.minimum(first + BM // 16, end))
        loops = tl.cdiv(limit, BN)
        if SPLIT > 1:
            part = tl.program_id(1)
            width = tl.cdiv(loops, SPLIT)
            begin = part * width
            finish = tl.minimum(begin + width, loops)
        else:
            begin, finish = 0, loops
        for t in tl.range(begin, finish, disallow_acc_multi_buffer=True):
            pos = t * BN + n
            page = tl.load(Page + k0 + pos, pos < limit, 0)
            ck = tl.load(C + page[:, None] * 512 + d[None, :], pos[:, None] < limit, 0)
            kp = tl.load(E + page[:, None] * 64 + e[None, :], pos[:, None] < limit, 0)
            if BM >= 64:
                qk = tl.dot(r, tl.trans(kp))
                logits = tl.dot(q, tl.trans(ck), qk) * scale
            else:
                qk = tl.dot(q, tl.trans(ck))
                qr = tl.dot(r, tl.trans(kp))
                logits = (qk + qr) * scale
            logits = tl.where(pos[None, :] <= (kv_len - end + token[:, None]), logits, -float("inf"))
            new_mx = tl.maximum(mx, tl.max(logits, 1))
            pivot = tl.where(new_mx == -float("inf"), 0.0, new_mx)
            alpha = tl.exp2(mx - pivot)
            p = tl.exp2(logits - pivot[:, None])
            z = z * alpha + tl.sum(p, 1)
            if BM >= 64:
                acc = tl.dot(tl.trans(ck), tl.trans(p.to(tl.bfloat16)), acc * alpha[None, :])
            else:
                acc = tl.dot(p.to(tl.bfloat16), ck, acc * alpha[:, None])
            mx = new_mx
        if BM >= 64:
            acc = tl.trans(acc)
        acc = acc / tl.where(z > 0, z, 1.0)[:, None]
        if SPLIT > 1:
            row = row * SPLIT + part
        else:
            acc = tl.where(((z == 0) & (kv_len > 0))[:, None], float("nan"), acc)
        tl.store(O + row[:, None] * 512 + d[None, :], acc, token[:, None] < end)
        tl.store(L + row, mx + tl.log2(z), token < end)


@triton.jit(do_not_specialize=["batch"])
def _merge(P, Z, QO, KO, O, L, batch, BS: tl.constexpr,
           SPLIT: tl.constexpr):
    token, head = tl.program_id(0), tl.program_id(1)
    row = token * 16 + head
    part = tl.arange(0, SPLIT)
    dim = tl.arange(0, 512)
    index = row * SPLIT + part
    lse_part = tl.load(Z + index)
    mx = tl.max(lse_part, 0)
    p = tl.exp2(lse_part - tl.where(mx == -float("inf"), 0.0, mx))
    z = tl.sum(p, 0)
    value = tl.load(P + index[:, None] * 512 + dim[None, :])
    o = tl.sum(p[:, None] * value, 0) / tl.where(z > 0, z, 1.0)
    if z == 0:
        seq, _, _, _ = _sequence(QO, token, batch, 1, BS)
        if tl.load(KO + seq) < tl.load(KO + seq + 1):
            o = tl.full((512,), float("nan"), tl.float32)
    tl.store(O + row * 512 + dim, o)
    tl.store(L + row, mx + tl.log2(z))


_PREFILL_TILES = {
    # (query-head rows, keys, warps, stages)
    "short": (16, 32, 4, 1),
    "short_wide": (16, 64, 8, 1),
    "short_extra_wide": (16, 128, 8, 1),
    "split": (16, 32, 4, 1),
    "medium": (32, 32, 4, 2),
    "long": (64, 64, 8, 2),
}
_DIRECT_TILES = {4: (4, 1), 8: (4, 1), 16: (4, 1)}
_MERGE_WARPS, _MERGE_STAGES = 4, 1


def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices,
        sm_scale, output, lse):
    total = q_nope.size(0)
    if total == 0:
        return

    batch = qo_indptr.numel() - 1
    keys = kv_indices.numel()
    # Keep compile-time batch tiles shared by nearby sequence counts.
    if batch <= 4:
        batch_tile = 1 if batch == 1 else 4
    else:
        batch_tile = max(32, triton.next_power_of_2(batch))
    scale = sm_scale * 1.4426950408889634
    inputs = (q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices)

    if keys <= 16:
        block_keys = max(4, triton.next_power_of_2(keys))
        warps, stages = _DIRECT_TILES[block_keys]
        _direct[(total, 16)](
            *inputs, output, lse, scale, batch, batch_tile, block_keys,
            num_warps=warps, num_stages=stages)
    elif total <= 128 and keys <= 256:
        config = "short" if keys <= 32 else "short_wide" if keys <= 64 else "short_extra_wide"
        rows, block_keys, warps, stages = _PREFILL_TILES[config]
        _prefill[(total,)](
            *inputs, output, lse, scale, batch, batch_tile, rows, block_keys,
            num_warps=warps, num_stages=stages)
    elif total <= 128:
        rows, block_keys, warps, stages = _PREFILL_TILES["split"]
        sms = torch.cuda.get_device_properties(output.device).multi_processor_count
        target_sms = min(sms, int(os.environ.get("FK_TARGET_SMS", sms)))
        partitions = min(32, triton.next_power_of_2(max(2, triton.cdiv(4 * target_sms, total))))
        partial = torch.empty((total * 16, partitions, 512), device=output.device, dtype=torch.float32)
        stats = torch.empty((total * 16, partitions), device=lse.device, dtype=torch.float32)
        _prefill[(total, partitions)](
            *inputs, partial, stats, scale, batch, batch_tile, rows, block_keys, partitions,
            num_warps=warps, num_stages=stages)
        _merge[(total, 16)](
            partial, stats, qo_indptr, kv_indptr, output, lse,
            batch, batch_tile, partitions, num_warps=_MERGE_WARPS, num_stages=_MERGE_STAGES)
    else:
        rows, block_keys, warps, stages = _PREFILL_TILES["long" if total >= 512 else "medium"]
        blocks = triton.cdiv(total, rows // 16) + batch - 1
        _prefill[(blocks,)](
            *inputs, output, lse, scale, batch, batch_tile, rows, block_keys,
            num_warps=warps, num_stages=stages)
