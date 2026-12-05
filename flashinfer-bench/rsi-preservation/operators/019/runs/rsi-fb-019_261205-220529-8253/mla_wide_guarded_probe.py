"""Smoke the guarded wide score lowering at the real wl7 launch shape."""

from importlib import metadata
import math
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _HEADS, _POSITION_DIM, _VALUE_DIM, _gather, _locate_tile


@triton.jit
def _guarded_wide(Q, QPos, Values, PositionKeys, QOffsets, KOffsets, Pages,
                     Out, LSE, scale, REQUESTS: tl.constexpr, PAD: tl.constexpr,
                     ROWS: tl.constexpr, KEYS: tl.constexpr, PARTS: tl.constexpr):
    request, _, end, first = _locate_tile(
        QOffsets, tl.program_id(0), REQUESTS, PAD, ROWS // _HEADS,
    )
    if first < end:
        base = tl.load(KOffsets + request)
        length = tl.load(KOffsets + request + 1) - base
        lanes = tl.arange(0, ROWS)
        tokens = first + lanes // _HEADS
        rows = first * _HEADS + lanes
        live = tokens < end
        last_keys = length - (end - tokens - 1)
        stop = tl.maximum(0, length - (end - tl.minimum(first + ROWS // _HEADS, end)))
        trips = tl.cdiv(stop, KEYS)
        if PARTS > 1:
            partition = tl.program_id(1)
            chunk = tl.cdiv(trips, PARTS)
            begin = partition * chunk
            finish = tl.minimum(trips, begin + chunk)
        else:
            begin = 0
            finish = trips

        feature = tl.arange(0, _VALUE_DIM)
        position = tl.arange(0, _POSITION_DIM)
        query = tl.load(Q + rows[:, None] * _VALUE_DIM + feature[None, :], live[:, None], 0)
        query_pos = tl.load(
            QPos + rows[:, None] * _POSITION_DIM + position[None, :], live[:, None], 0,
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
            legal = keys < stop
            values, positional = _gather(Values, PositionKeys, Pages, base, keys, legal)
            if FEATURE_MAJOR:
                # Give the score MMAs a live-tile region so their generated waits
                # stay local when the loop pipelines the CKV and KPE gathers.
                scores = tl.full((ROWS, KEYS), 0.0, tl.float32)
                if trip * KEYS < stop:
                    pos_score = tl.dot(query_pos, tl.trans(positional), out_dtype=tl.float32)
                    scores = tl.dot(query, tl.trans(values), acc=pos_score, out_dtype=tl.float32)
            else:
                scores = (
                    tl.dot(query, tl.trans(values), out_dtype=tl.float32)
                    + tl.dot(query_pos, tl.trans(positional), out_dtype=tl.float32)
                )
            logits = tl.where(keys[None, :] < last_keys[:, None], scores * scale, -float("inf"))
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



def main():
    try:
        distribution = f"fbtriton {metadata.version('fbtriton')}"
    except metadata.PackageNotFoundError:
        distribution = f"triton {triton.__version__}"
    print(f"FACT compiler={distribution} device={torch.cuda.get_device_name()}", flush=True)

    total_q, total_k, num_pages = 1187, 1205, 989669
    batch, heads, feature_dim, position_dim = 3, 16, 512, 64
    block_rows, block_keys, warps, stages = 64, 64, 8, 2
    grid = (triton.cdiv(total_q, block_rows // heads) + batch - 1,)

    query = torch.zeros((total_q, heads, feature_dim), device="cuda", dtype=torch.bfloat16)
    query_pos = torch.zeros((total_q, heads, position_dim), device="cuda", dtype=torch.bfloat16)
    values = torch.empty((num_pages, 1, feature_dim), device="cuda", dtype=torch.bfloat16)
    position_keys = torch.empty((num_pages, 1, position_dim), device="cuda", dtype=torch.bfloat16)
    values[:total_k].fill_(1)
    position_keys[:total_k].fill_(1)
    query_offsets = torch.tensor([0, 401, 790, total_q], device="cuda", dtype=torch.int32)
    key_offsets = torch.tensor([0, 409, 793, total_k], device="cuda", dtype=torch.int32)
    pages = torch.arange(total_k, device="cuda", dtype=torch.int32)
    output = torch.empty_like(query)
    lse = torch.empty((total_q, heads), device="cuda", dtype=torch.float32)

    print(f"FACT grid={grid} block={32 * warps} tile=({block_rows},{block_keys}) stages={stages}",
          flush=True)
    compiled = _guarded_wide[grid](
        query, query_pos, values, position_keys, query_offsets, key_offsets, pages,
        output, lse, math.log2(math.e) / math.sqrt(feature_dim + position_dim),
        batch, triton.next_power_of_2(batch), block_rows, block_keys, 1,
        num_warps=warps, num_stages=stages,
    )
    torch.cuda.synchronize()
    print(f"FACT registers={compiled.n_regs} shared={compiled.metadata.shared} "
          f"spills={compiled.n_spills}", flush=True)
    ttgir = compiled.asm["ttgir"]
    print(f"FACT async_gathers={ttgir.count('ttg.async_copy_global_to_local')} "
          f"tensor_mmas={ttgir.count('ttng.tc_gen5_mma')}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
