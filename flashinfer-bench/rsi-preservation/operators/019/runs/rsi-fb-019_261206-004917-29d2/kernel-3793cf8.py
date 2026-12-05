"""Causal paged MLA prefill with destination-passing outputs."""

import os

import torch
import triton
import triton.language as tl


_HEADS = tl.constexpr(16)
_VALUE_DIM = tl.constexpr(512)
_POSITION_DIM = tl.constexpr(64)
_LOG2_E = 1.4426950408889634

# Query-head rows, key rows, warps, pipeline stages.
_LAUNCH = {
    ("scalar", 4): (1, 4, 4, 1),
    ("scalar", 8): (1, 8, 4, 1),
    ("scalar", 16): (1, 16, 4, 1),
    ("short", 32): (16, 32, 4, 1),
    ("short", 64): (16, 64, 8, 1),
    ("short", 128): (16, 128, 8, 1),
    ("partition", 32): (16, 32, 4, 1),
    ("reduce", 0): (1, 0, 4, 1),
    ("medium", 0): (32, 32, 4, 2),
    ("wide", 0): (64, 64, 8, 2),
}


@triton.jit
def _locate_tile(QOffsets, tile, REQUESTS: tl.constexpr, PAD: tl.constexpr,
                 TOKENS: tl.constexpr):
    if REQUESTS == 1:
        start = tl.load(QOffsets)
        end = tl.load(QOffsets + 1)
        request = 0
        first = start + tile * TOKENS
    else:
        requests = tl.arange(0, PAD)
        starts = tl.load(QOffsets + requests, requests < REQUESTS, 0)
        ends = tl.load(QOffsets + requests + 1, requests < REQUESTS, 0)
        counts = tl.cdiv(ends - starts, TOKENS)
        stops = tl.cumsum(counts)
        preceding_tiles = stops - counts
        owns = (preceding_tiles <= tile) & (tile < stops)
        request = tl.max(tl.where(owns, requests, 0), 0)
        start = tl.max(tl.where(owns, starts, 0), 0)
        end = tl.max(tl.where(owns, ends, 0), 0)
        # Rounded-up preceding tiles can only shift the packed token index down.
        token_shift = tl.min(tl.where(owns, starts - preceding_tiles * TOKENS, 0), 0)
        first = tile * TOKENS + token_shift
    return request, start, end, first


@triton.jit
def _gather(Values, PositionKeys, Pages, base, keys, valid):
    ids = tl.load(Pages + base + keys, valid, 0)
    features = tl.arange(0, _VALUE_DIM)
    positions = tl.arange(0, _POSITION_DIM)
    values = tl.load(
        Values + ids[:, None] * _VALUE_DIM + features[None, :],
        valid[:, None], 0,
    )
    positional = tl.load(
        PositionKeys + ids[:, None] * _POSITION_DIM + positions[None, :],
        valid[:, None], 0,
    )
    return values, positional


@triton.jit
def _scalar_attention(Q, QPos, Values, PositionKeys, QOffsets, KOffsets, Pages,
                      Out, LSE, scale, REQUESTS: tl.constexpr, PAD: tl.constexpr,
                      KEYS: tl.constexpr):
    request, _, end, token = _locate_tile(QOffsets, tl.program_id(0), REQUESTS, PAD, 1)
    row = token * _HEADS + tl.program_id(1)
    base = tl.load(KOffsets + request)
    length = tl.load(KOffsets + request + 1) - base
    keys = tl.arange(0, KEYS)
    visible = keys < length - (end - token - 1)

    values, positional = _gather(Values, PositionKeys, Pages, base, keys, visible)
    values_fp32 = values.to(tl.float32)
    feature = tl.arange(0, _VALUE_DIM)
    position = tl.arange(0, _POSITION_DIM)
    query = tl.load(Q + row * _VALUE_DIM + feature).to(tl.float32)
    query_pos = tl.load(QPos + row * _POSITION_DIM + position).to(tl.float32)

    content_score = tl.sum(values_fp32 * query[None, :], 1)
    position_score = tl.sum(positional.to(tl.float32) * query_pos[None, :], 1)
    logits = tl.where(visible, (content_score + position_score) * scale, -float("inf"))
    peak = tl.max(logits, 0)
    weights = tl.exp2(logits - tl.where(peak == -float("inf"), 0.0, peak))
    mass = tl.sum(weights, 0)
    mean = tl.sum(weights[:, None] * values_fp32, 0) / tl.where(mass == 0, 1.0, mass)
    mean = tl.where((mass == 0) & (length != 0), float("nan"), mean)
    tl.store(Out + row * _VALUE_DIM + feature, mean)
    tl.store(LSE + row, peak + tl.log2(mass))


@triton.jit
def _tiled_attention(Q, QPos, Values, PositionKeys, QOffsets, KOffsets, Pages,
                     Out, LSE, scale, REQUESTS: tl.constexpr, PAD: tl.constexpr,
                     ROWS: tl.constexpr, KEYS: tl.constexpr, PARTS: tl.constexpr):
    request, _, end, first = _locate_tile(
        QOffsets, tl.program_id(0), REQUESTS, PAD, ROWS // _HEADS,
    )
    if first < end:
        base = tl.load(KOffsets + request)
        length = tl.load(KOffsets + request + 1) - base
        lanes = tl.arange(0, ROWS)
        token_in_tile = lanes // _HEADS
        rows = first * _HEADS + lanes
        remaining_queries = end - first
        live = token_in_tile < remaining_queries
        prefix_before_tile = length - remaining_queries
        row_key_stop = prefix_before_tile + (token_in_tile + 1)
        tile_queries = tl.minimum(ROWS // _HEADS, remaining_queries)
        gather_stop = tl.maximum(0, prefix_before_tile + tile_queries)
        trips = tl.cdiv(gather_stop, KEYS)
        if PARTS > 1:
            partition = tl.program_id(1)
            chunk = tl.cdiv(trips, PARTS)
            begin = tl.minimum(trips, partition * chunk)
            finish = tl.minimum(trips, begin + chunk)
            # Empty partitions still overwrite scratch, but need no query data.
            query_live = live & (begin < finish)
        else:
            begin = 0
            finish = trips
            query_live = live

        feature = tl.arange(0, _VALUE_DIM)
        position = tl.arange(0, _POSITION_DIM)
        query = tl.load(Q + rows[:, None] * _VALUE_DIM + feature[None, :], query_live[:, None], 0)
        query_pos = tl.load(
            QPos + rows[:, None] * _POSITION_DIM + position[None, :], query_live[:, None], 0,
        )

        peak = tl.full((ROWS,), -float("inf"), tl.float32)
        mass = tl.full((ROWS,), 0.0, tl.float32)
        FEATURE_MAJOR: tl.constexpr = ROWS == 64
        if FEATURE_MAJOR:
            numerator = tl.full((_VALUE_DIM, ROWS), 0.0, tl.float32)
        else:
            numerator = tl.full((ROWS, _VALUE_DIM), 0.0, tl.float32)

        for trip in tl.range(begin, finish, disallow_acc_multi_buffer=FEATURE_MAJOR):
            keys = trip * KEYS + tl.arange(0, KEYS)
            values, positional = _gather(
                Values, PositionKeys, Pages, base, keys, keys < gather_stop,
            )
            if FEATURE_MAJOR:
                # Keep the score MMA waits inside the live-tile region when
                # Triton pipelines the CKV and KPE gathers.
                scores = tl.full((ROWS, KEYS), 0.0, tl.float32)
                if trip * KEYS < gather_stop:
                    pos_score = tl.dot(query_pos, tl.trans(positional), out_dtype=tl.float32)
                    scores = tl.dot(query, tl.trans(values), acc=pos_score, out_dtype=tl.float32)
            else:
                scores = (
                    tl.dot(query, tl.trans(values), out_dtype=tl.float32)
                    + tl.dot(query_pos, tl.trans(positional), out_dtype=tl.float32)
                )
            logits = tl.where(keys[None, :] < row_key_stop[:, None], scores * scale, -float("inf"))
            next_peak = tl.maximum(peak, tl.max(logits, 1))
            pivot = tl.where(next_peak == -float("inf"), 0.0, next_peak)
            carry = tl.exp2(peak - pivot)
            weights = tl.exp2(logits - pivot[:, None])
            mass = mass * carry + tl.sum(weights, 1)

            weights_bf16 = weights.to(tl.bfloat16)
            if FEATURE_MAJOR:
                numerator = tl.dot(
                    tl.trans(values), tl.trans(weights_bf16),
                    acc=numerator * carry[None, :], out_dtype=tl.float32,
                )
            else:
                numerator = tl.dot(
                    weights_bf16, values, acc=numerator * carry[:, None], out_dtype=tl.float32,
                )
            peak = next_peak

        if FEATURE_MAJOR:
            values_by_row = tl.trans(numerator)
        else:
            values_by_row = numerator
        mean = values_by_row / tl.where(mass == 0, 1.0, mass)[:, None]
        if PARTS > 1:
            destination = rows * PARTS + partition
        else:
            destination = rows
            mean = tl.where(((mass == 0) & (length != 0))[:, None], float("nan"), mean)
        tl.store(Out + destination[:, None] * _VALUE_DIM + feature[None, :], mean, live[:, None])
        tl.store(LSE + destination, peak + tl.log2(mass), live)


@triton.jit
def _join_partitions(Partial, Statistics, QOffsets, KOffsets, Out, LSE,
                     REQUESTS: tl.constexpr, PAD: tl.constexpr, PARTS: tl.constexpr):
    token = tl.program_id(0)
    row = token * _HEADS + tl.program_id(1)
    partitions = row * PARTS + tl.arange(0, PARTS)
    feature = tl.arange(0, _VALUE_DIM)
    stats = tl.load(Statistics + partitions)
    peak = tl.max(stats, 0)
    weights = tl.exp2(stats - tl.where(peak == -float("inf"), 0.0, peak))
    mass = tl.sum(weights, 0)
    values = tl.load(Partial + partitions[:, None] * _VALUE_DIM + feature[None, :])
    mean = tl.sum(values * weights[:, None], 0) / tl.where(mass == 0, 1.0, mass)
    if mass == 0:
        request, _, _, _ = _locate_tile(QOffsets, token, REQUESTS, PAD, 1)
        length = tl.load(KOffsets + request + 1) - tl.load(KOffsets + request)
        mean = tl.where(length != 0, float("nan"), mean)
    tl.store(Out + row * _VALUE_DIM + feature, mean)
    tl.store(LSE + row, peak + tl.log2(mass))


def run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices,
        sm_scale, output, lse):
    queries = q_nope.shape[0]
    if queries == 0:
        return

    requests = qo_indptr.numel() - 1
    padded_requests = triton.next_power_of_2(requests)
    keys = kv_indices.numel()
    base_two_scale = sm_scale * _LOG2_E
    inputs = (q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices)

    if keys <= 16:
        band = max(4, triton.next_power_of_2(max(1, keys)))
        _, block_keys, warps, stages = _LAUNCH["scalar", band]
        _scalar_attention[(queries, _HEADS.value)](
            *inputs, output, lse, base_two_scale, requests, padded_requests, block_keys,
            num_warps=warps, num_stages=stages,
        )
        return

    if queries <= 128 and keys > 256:
        properties = torch.cuda.get_device_properties(output.device)
        multiprocessors = getattr(properties, "multi_processor_count", 1)
        limit = int(os.environ.get("FK_TARGET_SMS") or multiprocessors)
        target_sms = max(1, min(multiprocessors, limit))
        partitions_per_query = triton.cdiv(4 * target_sms, queries)
        partitions = min(32, triton.next_power_of_2(max(2, partitions_per_query)))

        # The producer writes all partitions, including ranges with no visible keys.
        scratch_rows = queries * _HEADS.value
        partial = torch.empty(
            (scratch_rows, partitions, _VALUE_DIM.value), device=output.device, dtype=torch.float32,
        )
        stats = torch.empty((scratch_rows, partitions), device=output.device, dtype=torch.float32)
        block_rows, block_keys, warps, stages = _LAUNCH["partition", 32]
        _tiled_attention[(queries, partitions)](
            *inputs, partial, stats, base_two_scale, requests, padded_requests,
            block_rows, block_keys, partitions, num_warps=warps, num_stages=stages,
        )
        _, _, warps, stages = _LAUNCH["reduce", 0]
        _join_partitions[(queries, _HEADS.value)](
            partial, stats, qo_indptr, kv_indptr, output, lse, requests, padded_requests,
            partitions, num_warps=warps, num_stages=stages,
        )
        return

    if queries <= 128:
        route = ("short", min(128, max(32, triton.next_power_of_2(keys))))
    elif queries < 512:
        route = ("medium", 0)
    else:
        route = ("wide", 0)

    block_rows, block_keys, warps, stages = _LAUNCH[route]
    tokens_per_tile = block_rows // _HEADS.value
    blocks = queries
    if tokens_per_tile > 1:
        # Per-request tail tiles add at most one CTA per additional request.
        blocks = triton.cdiv(queries, tokens_per_tile) + requests - 1
    _tiled_attention[(blocks,)](
        *inputs, output, lse, base_two_scale, requests, padded_requests,
        block_rows, block_keys, 1, num_warps=warps, num_stages=stages,
    )
