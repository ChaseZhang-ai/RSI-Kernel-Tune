"""Query-stationary causal paged MLA with destination-passing outputs."""

import triton
import triton.language as tl


# (head tile, key tile, warps, stages) by (heads, compressed width, positional width).
_TILES = {(16, 512, 64): (16, 32, 4, 1)}


@triton.jit
def _causal_span(token, query_ptr, kv_ptr, requests, REQUEST_TILE: tl.constexpr):
    if REQUEST_TILE == 1:
        request = 0
    else:
        # An end at or before this token belongs to an earlier request.
        # Repeated ends therefore skip empty requests as well.
        candidates = tl.arange(0, REQUEST_TILE)
        ends = tl.load(query_ptr + candidates + 1, candidates < requests, 0)
        request = tl.sum(((candidates < requests) & (ends <= token)).to(tl.int32), 0)

    q_end = tl.load(query_ptr + request + 1)
    kv_begin = tl.load(kv_ptr + request)
    kv_end = tl.load(kv_ptr + request + 1)
    kv_length = kv_end - kv_begin
    # Align the last query with the last key in its request.
    visible = tl.maximum(kv_length - (q_end - token - 1), 0)
    return kv_begin, kv_length, visible


@triton.jit
def _gather_page_tile(page_ids, compressed, positional, first_key, keys, visible,
                      features, pos_features):
    valid = keys < visible
    pages = tl.load(page_ids + first_key + keys, valid, 0)
    ck = tl.load(compressed + pages[:, None] * 512 + features[None, :], valid[:, None], 0)
    pe = tl.load(positional + pages[:, None] * 64 + pos_features[None, :], valid[:, None], 0)
    return ck, pe, valid


@triton.jit
def _attention(q_nope, q_pe, compressed, positional, query_ptr, kv_ptr, page_ids,
               scale_log2, output, lse, requests, REQUEST_TILE: tl.constexpr,
               HEAD_TILE: tl.constexpr, KEY_TILE: tl.constexpr):
    token = tl.program_id(0)
    first_key, kv_length, visible = _causal_span(token, query_ptr, kv_ptr, requests, REQUEST_TILE)

    rows = token * HEAD_TILE + tl.arange(0, HEAD_TILE)
    features = tl.arange(0, 512)
    pos_features = tl.arange(0, 64)
    key_lanes = tl.arange(0, KEY_TILE)

    result = tl.full((HEAD_TILE, 512), 0, tl.float32)
    logsum = tl.full((HEAD_TILE,), -float("inf"), tl.float32)
    if visible > 0:
        qo = tl.load(q_nope + rows[:, None] * 512 + features[None, :])
        qp = tl.load(q_pe + rows[:, None] * 64 + pos_features[None, :])
        peak = tl.full((HEAD_TILE,), -float("inf"), tl.float32)
        mass = tl.full((HEAD_TILE,), 0, tl.float32)

        for base in range(0, visible, KEY_TILE):
            ck, pe, valid = _gather_page_tile(
                page_ids, compressed, positional, first_key, base + key_lanes, visible,
                features, pos_features,
            )
            pos_scores = tl.dot(qp, tl.trans(pe), out_dtype=tl.float32)
            scores = tl.dot(qo, tl.trans(ck), pos_scores, out_dtype=tl.float32)
            logits = tl.where(valid[None, :], scores * scale_log2, -float("inf"))
            next_peak = tl.maximum(peak, tl.max(logits, axis=1))
            correction = tl.exp2(peak - next_peak)
            weights = tl.exp2(logits - next_peak[:, None])
            mass = mass * correction + tl.sum(weights, axis=1)
            result = tl.dot(weights.to(tl.bfloat16), ck, result * correction[:, None],
                            out_dtype=tl.float32)
            peak = next_peak

        result = result / mass[:, None]
        logsum = peak + tl.log2(mass)
    elif kv_length > 0:
        # The card's softmax returns NaNs for a fully masked nonempty KV span.
        result = tl.full((HEAD_TILE, 512), float("nan"), tl.float32)

    tl.store(output + rows[:, None] * 512 + features[None, :], result)
    tl.store(lse + rows, logsum)


def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices,
        sm_scale, output, lse):
    total_q, heads, compressed_width = q_nope.shape
    if total_q == 0:
        return

    requests = qo_indptr.numel() - 1
    head_tile, key_tile, warps, stages = _TILES[heads, compressed_width, q_pe.shape[-1]]
    _attention[(total_q,)](
        q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices,
        sm_scale * 1.4426950408889634, output, lse, requests,
        REQUEST_TILE=triton.next_power_of_2(requests),
        HEAD_TILE=head_tile, KEY_TILE=key_tile, num_warps=warps, num_stages=stages,
    )
