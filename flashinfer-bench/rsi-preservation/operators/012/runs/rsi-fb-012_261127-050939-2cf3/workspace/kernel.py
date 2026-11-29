"""Paged grouped-query decode for BF16 caches and FP32 base-2 LSE.

Tile reuse follows RSI-Kernel-Tune's H100 decode seed. Split-KV scheduling was inspired by
QianQu/CompoundingKernel-Explorer, FlashInfer 012 (Claude via Amazon Bedrock).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _split(Q, K, V, Indptr, Indices, Scratch, scale,
           B: tl.constexpr, N: tl.constexpr, S: tl.constexpr):
    group = tl.program_id(1)
    slot = tl.program_id(0)
    # A row owns slots floor(indptr[row] / N) + row onward.
    # At most one slot per row is padding, including for empty rows.
    rows = tl.arange(0, triton.next_power_of_2(B))
    starts = tl.load(Indptr + rows, rows < B, 0)
    eligible = (rows < B) & (starts // N + rows <= slot)
    row = tl.max(tl.where(eligible, rows, 0), 0)
    first = tl.sum(tl.where(rows == row, starts, 0), 0)
    start = first + (slot - first // N - row) * N
    end = tl.load(Indptr + row + 1)
    if start < end:
        h = tl.arange(0, 16)
        d = tl.arange(0, 128)
        t = start + tl.arange(0, N)
        head = row * 32 + group * 8 + h
        q = tl.load(Q + head[:, None] * 128 + d[None, :], h[:, None] < 8, 0)
        page = tl.load(Indices + t, t < end, 0)
        kv = page[:, None] * 512 + group * 128 + d[None, :]
        k = tl.load(K + kv, t[:, None] < end, 0)
        v = tl.load(V + kv, t[:, None] < end, 0)
        score = tl.dot(q, tl.trans(k)) * scale
        score = tl.where(t[None, :] < end, score, float("-inf"))
        peak = tl.max(score, 1)
        p = tl.exp2(score - peak[:, None])
        den = tl.sum(p, 1)
        acc = tl.dot(p.to(tl.bfloat16), v)
        record = (slot * 32 + group * 8 + h) * S
        tl.store(Scratch + record[:, None] + d[None, :], acc, h[:, None] < 8)
        tl.store(Scratch + record + 128, peak, h < 8)
        tl.store(Scratch + record + 129, den, h < 8)


@triton.jit
def _merge(Indptr, Scratch, O, L, N: tl.constexpr, M: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    start = tl.load(Indptr + row)
    end = tl.load(Indptr + row + 1)
    first_slot = start // N + row
    count = tl.cdiv(end - start, N)
    i = tl.arange(0, M)
    d = tl.arange(0, 128)
    maximum = float("-inf")
    total = 0.0
    acc = tl.full((128,), 0, tl.float32)
    for begin in range(0, count, M):
        chunk = begin + i
        base = ((first_slot + chunk) * 32 + head) * S
        peak = tl.load(Scratch + base + 128, chunk < count, float("-inf"))
        den = tl.load(Scratch + base + 129, chunk < count, 0)
        next_maximum = tl.maximum(maximum, tl.max(peak, 0))
        weights = tl.exp2(peak - next_maximum)
        decay = tl.exp2(maximum - next_maximum)
        partial = tl.load(Scratch + base[:, None] + d[None, :], chunk[:, None] < count, 0)
        acc = acc * decay + tl.sum(partial * weights[:, None], 0)
        total = total * decay + tl.sum(den * weights, 0)
        maximum = next_maximum
    safe = tl.where(total > 0, total, 1)
    tl.store(O + (row * 32 + head) * 128 + d, acc / safe)
    tl.store(L + row * 32 + head, maximum + tl.log2(safe))


# (query heads, KV heads, head width, page size) -> launch configuration.
# The values are partition size, merge tile cap, record stride, warps, stages.
_LAUNCH_CONFIG = {(32, 4, 128, 1): (128, 32, 136, 4, 3)}


def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse):
    batch, query_heads, head_width = q.shape
    if batch == 0:
        return
    _, page_size, kv_heads, _ = k_cache.shape
    tile, merge_cap, stride, warps, stages = _LAUNCH_CONFIG[(query_heads, kv_heads, head_width, page_size)]
    tokens = kv_indices.numel()
    slots = tokens // tile + batch
    scratch = torch.empty((slots, query_heads, stride), dtype=torch.float32, device=q.device)
    scale = sm_scale * 1.4426950408889634
    _split[(slots, kv_heads)](
        q, k_cache, v_cache, kv_indptr, kv_indices, scratch, scale,
        B=batch, N=tile, S=stride, num_warps=warps, num_stages=stages,
    )
    merge_tile = min(merge_cap, triton.next_power_of_2(max(1, triton.cdiv(tokens, tile))))
    _merge[(batch, query_heads)](
        kv_indptr, scratch, output, lse,
        N=tile, M=merge_tile, S=stride, num_warps=warps, num_stages=stages,
    )
