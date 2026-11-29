"""Paged grouped-query decode for BF16 caches and FP32 base-2 LSE.

Tile reuse follows RSI-Kernel-Tune's H100 decode seed. The transposed
K @ Q.T and V.T @ P layout and split-KV scheduling were inspired by
QianQu/CompoundingKernel-Explorer, FlashInfer 012 (Claude via Amazon Bedrock).
"""

import os

import torch
import triton
import triton.language as tl


_LOG2_E = 1.4426950408889634
_TINY_CUTOFF = 4
_DIRECT_CUTOFF = 128
_VALUE_TILE = 64
_RECORD_STRIDE = 136

# Token tile (minimum for direct paths), warps, supply stages.
_DIRECT_CONFIG = {
    "tiny": (1, 1, 1),
    "grouped": (16, 4, 1),
    "grouped_segmented": (32, 4, 1),
}
_SPLIT_CONFIG = {
    "single": (32, 4, 1),
    "small_batch_short": (32, 2, 1),
    "small_batch_long": (128, 8, 1),
    "large_batch": (128, 4, 1),
}
_MERGE_CONFIG = (32, 4, 1)


@triton.jit
def _short(Q, K, V, Indptr, Indices, O, L, scale, N: tl.constexpr):
    head = tl.program_id(0)
    start = tl.load(Indptr)
    end = tl.load(Indptr + 1)
    d = tl.arange(0, 128)
    tokens = tl.arange(0, N)
    live = (tokens >= start) & (tokens < end)
    page = tl.load(Indices + tokens, live, 0)
    q = tl.load(Q + head * 128 + d).to(tl.float32)
    offset = page[:, None] * 512 + (head // 8) * 128 + d[None, :]
    k = tl.load(K + offset, live[:, None], 0).to(tl.float32)
    v = tl.load(V + offset, live[:, None], 0).to(tl.float32)
    score = tl.where(live, tl.sum(k * q[None, :], 1) * scale, float("-inf"))
    peak = tl.max(score, 0)
    p = tl.exp2(score - tl.where(start < end, peak, 0))
    den = tl.sum(p, 0)
    safe = tl.where(den > 0, den, 1)
    tl.store(O + head * 128 + d, tl.sum(p[:, None] * v, 0) / safe)
    tl.store(L + head, peak + tl.log2(safe))


@triton.jit
def _single_row(Q, K, V, Indptr, Indices, O, L, scale,
                N: tl.constexpr, D: tl.constexpr):
    group = tl.program_id(1)
    value_part = tl.program_id(2)
    start = tl.load(Indptr)
    end = tl.load(Indptr + 1)
    h = tl.arange(0, 16)
    d = tl.arange(0, 128)
    dv = value_part * D + tl.arange(0, D)
    tokens = tl.arange(0, N)
    head = group * 8 + h
    live = (tokens >= start) & (tokens < end)
    page = tl.load(Indices + tokens, live, 0)
    q = tl.load(Q + head[:, None] * 128 + d[None, :], h[:, None] < 8, 0)
    kv = page[:, None] * 512 + group * 128
    k = tl.load(K + kv + d[None, :], live[:, None], 0)
    v = tl.load(V + kv + dv[None, :], live[:, None], 0)

    score = tl.dot(k, tl.trans(q), out_dtype=tl.float32) * scale
    score = tl.where(live[:, None], score, float("-inf"))
    peak = tl.max(score, 0)
    p = tl.exp2(score - tl.where(start < end, peak, 0)[None, :])
    den = tl.sum(p, 0)
    acc = tl.dot(tl.trans(v), p.to(tl.bfloat16), out_dtype=tl.float32)
    safe = tl.where(den > 0, den, 1)
    tl.store(O + head[None, :] * 128 + dv[:, None], acc / safe[None, :], h[None, :] < 8)
    if value_part == 0:
        tl.store(L + head, peak + tl.log2(safe), h < 8)


@triton.jit
def _single_row_segmented(Q, K, V, Indptr, Indices, O, L, scale,
                         N: tl.constexpr, SEGMENTS: tl.constexpr, D: tl.constexpr):
    group = tl.program_id(1)
    value_part = tl.program_id(2)
    start = tl.load(Indptr)
    end = tl.load(Indptr + 1)
    segment = tl.arange(0, SEGMENTS)
    tokens = start + segment[:, None] * N + tl.arange(0, N)[None, :]
    live = tokens < end
    page = tl.load(Indices + tokens, live, 0)

    h = tl.arange(0, 16)
    head = group * 8 + h
    d = tl.arange(0, 128)
    dv = value_part * D + tl.arange(0, D)
    q = tl.load(Q + head[:, None] * 128 + d[None, :], h[:, None] < 8, 0)
    q = tl.broadcast_to(tl.trans(q)[None, :, :], (SEGMENTS, 128, 16))
    kv = page[:, :, None] * 512 + group * 128
    k = tl.load(K + kv + d[None, None, :], live[:, :, None], 0)
    scores = tl.dot(k, q, out_dtype=tl.float32) * scale
    scores = tl.where(live[:, :, None], scores, float("-inf"))
    peaks = tl.max(scores, 1)
    segment_live = start + segment * N < end
    p = tl.exp2(scores - tl.where(segment_live[:, None], peaks, 0)[:, None, :])
    den = tl.sum(p, 1)

    v = tl.load(V + kv + dv[None, None, :], live[:, :, None], 0)
    partial = tl.dot(tl.permute(v, (0, 2, 1)), p.to(tl.bfloat16), out_dtype=tl.float32)
    # Place each segment's numerator and denominator on the same softmax scale.
    peak = tl.max(peaks, 0)
    weights = tl.exp2(peaks - tl.where(start < end, peak, 0)[None, :])
    total = tl.sum(den * weights, 0)
    acc = tl.sum(partial * weights[:, None, :], 0)
    safe = tl.where(total > 0, total, 1)
    tl.store(O + head[None, :] * 128 + dv[:, None], acc / safe[None, :], h[None, :] < 8)
    if value_part == 0:
        tl.store(L + head, peak + tl.log2(safe), h < 8)


@triton.jit
def _split_tile(q, K, V, Indices, scale, group, start, end,
                N: tl.constexpr, acc=None, previous_peak=None, previous_den=None):
    d = tl.arange(0, 128)
    t = start + tl.arange(0, N)
    live = t < end
    page = tl.load(Indices + t, live, 0)
    kv = page[:, None] * 512 + group * 128 + d[None, :]
    k = tl.load(K + kv, live[:, None], 0)
    score = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
    score = tl.where(live[None, :], score, float("-inf"))
    peak = tl.max(score, 1)
    if acc is not None:
        peak = tl.maximum(peak, previous_peak)
        decay = tl.exp2(previous_peak - peak)
        acc = acc * decay[:, None]
        previous_den = previous_den * decay
    p = tl.exp2(score - peak[:, None])
    den = tl.sum(p, 1)
    if previous_den is not None:
        den += previous_den
    p_bf16 = p.to(tl.bfloat16)
    v = tl.load(V + kv, live[:, None], 0)
    acc = tl.dot(p_bf16, v, acc, out_dtype=tl.float32)
    return acc, peak, den


@triton.jit
def _split(Q, K, V, Indptr, Indices, Scratch, scale, split_cap,
           B: tl.constexpr, N: tl.constexpr, S: tl.constexpr, CAN_OVERFLOW: tl.constexpr):
    group = tl.program_id(1)
    slot = tl.program_id(0)
    # Row bases are strictly increasing, even for adjacent empty rows.
    rows = tl.arange(0, triton.next_power_of_2(B))
    starts = tl.load(Indptr + rows, rows < B, 0)
    eligible = (rows < B) & (starts // N + rows <= slot)
    row = tl.max(tl.where(eligible, rows, 0), 0)
    first = tl.sum(tl.where(rows == row, starts, 0), 0)
    split = slot - first // N - row
    start = first + split * N
    end = tl.load(Indptr + row + 1)

    if (start < end) & (split < split_cap):
        h = tl.arange(0, 16)
        d = tl.arange(0, 128)
        head = row * 32 + group * 8 + h
        q = tl.load(Q + head[:, None] * 128 + d[None, :], h[:, None] < 8, 0)
        if CAN_OVERFLOW:
            # Only the final live split can span more than one tile.
            stop = tl.where(split == split_cap - 1, end, start + N)
            acc = tl.full((16, 128), 0, tl.float32)
            peak = tl.full((16,), float("-inf"), tl.float32)
            den = tl.full((16,), 0, tl.float32)
            for tile in range(start, stop, N):
                acc, peak, den = _split_tile(
                    q, K, V, Indices, scale, group, tile, end, N, acc, peak, den)
        else:
            acc, peak, den = _split_tile(q, K, V, Indices, scale, group, start, end, N)

        record = (slot * 32 + group * 8 + h) * S
        tl.store(Scratch + record[:, None] + d[None, :], acc, h[:, None] < 8)
        tl.store(Scratch + record + 128, peak, h < 8)
        tl.store(Scratch + record + 129, den, h < 8)


@triton.jit
def _merge(Indptr, Scratch, O, L, split_cap,
           N: tl.constexpr, M: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    start = tl.load(Indptr + row)
    end = tl.load(Indptr + row + 1)
    first_slot = start // N + row
    count = tl.minimum(tl.cdiv(end - start, N), split_cap)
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


def _launch_split(q, k, v, indptr, indices, scale, output, lse, batch, tokens):
    if batch == 1:
        regime = "single"
    elif batch <= 16:
        regime = "small_batch_short" if tokens < 256 * batch else "small_batch_long"
    else:
        regime = "large_batch"
    tile, warps, stages = _SPLIT_CONFIG[regime]
    slots = tokens // tile + batch
    max_tiles = triton.cdiv(tokens, tile)
    split_cap = torch.cuda.get_device_properties(q.device).multi_processor_count
    override = os.environ.get("FK_TARGET_SMS")
    if override is not None:
        split_cap = min(split_cap, max(1, int(override)))
    scratch = torch.empty((slots, 32, _RECORD_STRIDE), dtype=torch.float32, device=q.device)
    _split[(slots, 4)](q, k, v, indptr, indices, scratch, scale, split_cap,
                      batch, tile, _RECORD_STRIDE, max_tiles > split_cap,
                      num_warps=warps, num_stages=stages)
    merge_tile, merge_warps, merge_stages = _MERGE_CONFIG
    merge_tile = min(merge_tile, triton.next_power_of_2(max(1, min(max_tiles, split_cap))))
    _merge[(batch, 32)](indptr, scratch, output, lse, split_cap,
                        tile, merge_tile, _RECORD_STRIDE,
                        num_warps=merge_warps, num_stages=merge_stages)


def run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse):
    batch, tokens = q.shape[0], kv_indices.numel()
    if batch == 0:
        return
    scale = sm_scale * _LOG2_E
    if batch == 1 and tokens <= _TINY_CUTOFF:
        min_tile, warps, stages = _DIRECT_CONFIG["tiny"]
        tile = triton.next_power_of_2(max(min_tile, tokens))
        _short[(32,)](q, k_cache, v_cache, kv_indptr, kv_indices, output, lse,
                      scale, tile, num_warps=warps, num_stages=stages)
    elif batch == 1 and tokens <= _DIRECT_CUTOFF:
        if tokens <= _DIRECT_CUTOFF // 2:
            min_tile, warps, stages = _DIRECT_CONFIG["grouped"]
            tile = triton.next_power_of_2(max(min_tile, tokens))
            _single_row[(1, 4, 2)](q, k_cache, v_cache, kv_indptr, kv_indices, output, lse,
                                   scale, tile, _VALUE_TILE, num_warps=warps, num_stages=stages)
        else:
            tile, warps, stages = _DIRECT_CONFIG["grouped_segmented"]
            _single_row_segmented[(1, 4, 2)](
                q, k_cache, v_cache, kv_indptr, kv_indices, output, lse,
                scale, tile, _DIRECT_CUTOFF // tile, _VALUE_TILE,
                num_warps=warps, num_stages=stages)
    else:
        _launch_split(q, k_cache, v_cache, kv_indptr, kv_indices, scale, output, lse, batch, tokens)
