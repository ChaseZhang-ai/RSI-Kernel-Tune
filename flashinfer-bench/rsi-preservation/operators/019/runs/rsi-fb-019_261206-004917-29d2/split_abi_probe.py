"""Check the split producer and merge ABI with exact base-two weights."""

import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _LAUNCH, _join_partitions, _tiled_attention


def max_diff(actual, expected):
    if not torch.equal(torch.isneginf(actual), torch.isneginf(expected)):
        return math.inf
    finite = torch.isfinite(expected)
    error = (actual[finite].float() - expected[finite].float()).abs().max().item()
    return error if math.isfinite(error) else math.inf


def main():
    queries, heads, dim, parts = 3, 16, 512, 32
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    fp32 = dict(device="cuda", dtype=torch.float32)
    i32 = dict(device="cuda", dtype=torch.int32)

    q = torch.zeros((queries, heads, dim), **bf16)
    qp = torch.zeros((queries, heads, 64), **bf16)
    qp[..., 0] = 1
    values = torch.zeros((3, 1, dim), **bf16)
    positional = torch.zeros((3, 1, 64), **bf16)
    sign = torch.ones(dim, **fp32)
    sign[:dim // 2] = -1
    values[1, 0] = sign

    # Two query tokens see 32 and 33 keys. The next request has one query
    # and no keys. A request with no queries brings the page list past 256.
    qo = torch.tensor([0, 2, 3, 3], **i32)
    ko = torch.tensor([0, 33, 33, 257], **i32)
    pages = torch.tensor([1] * 32 + [2] + [0] * 224, **i32)
    partial = torch.empty((queries, heads, parts, dim), **fp32)
    stats = torch.empty((queries, heads, parts), **fp32)
    output = torch.empty_like(q)
    lse = torch.empty((queries, heads), **fp32)

    rows, keys, warps, stages = _LAUNCH["partition", 32]
    _, _, merge_warps, merge_stages = _LAUNCH["reduce", 0]
    error = 0.0
    for last_value, last_score in ((3, 1), (5, 2)):
        values[2, 0] = last_value * sign
        positional[2, 0, 0] = last_score
        partial.fill_(991)
        stats.fill_(-919)
        _tiled_attention[(queries, parts)](
            q, qp, values, positional, qo, ko, pages, partial, stats,
            1.0, 3, 4, rows, keys, parts, num_warps=warps, num_stages=stages,
        )
        _join_partitions[(queries, heads)](
            partial, stats, qo, ko, output, lse, 3, 4, parts,
            num_warps=merge_warps, num_stages=merge_stages,
        )

        want_partial = torch.zeros_like(partial)
        want_partial[:2, :, 0] = sign
        want_partial[1, :, 1] = last_value * sign
        want_stats = torch.full_like(stats, -math.inf)
        want_stats[:2, :, 0] = 5
        want_stats[1, :, 1] = last_score

        weight = 2 ** last_score
        mass = 32 + weight
        want_output = torch.zeros_like(output)
        want_output[0] = sign
        want_output[1] = (32 + weight * last_value) / mass * sign
        want_lse = torch.full_like(lse, -math.inf)
        want_lse[0] = 5
        want_lse[1] = math.log2(mass)
        error = max(
            error, max_diff(partial, want_partial), max_diff(stats, want_stats),
            max_diff(output, want_output), max_diff(lse, want_lse),
        )

    verdict = "PASS" if error <= 1e-5 else "FAIL"
    print(f"PROBE {verdict} max_diff={error}")


if __name__ == "__main__":
    main()
