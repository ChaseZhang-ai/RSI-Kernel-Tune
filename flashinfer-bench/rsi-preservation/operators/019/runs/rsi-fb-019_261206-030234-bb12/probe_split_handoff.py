"""Check the active split producer and consumer against a uniform-logit case."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


def max_error(actual, expected):
    actual = actual.cpu().float()
    if not torch.equal(torch.isneginf(actual), torch.isneginf(expected)):
        return float("inf")
    finite = torch.isfinite(expected)
    if not torch.isfinite(actual[finite]).all():
        return float("inf")
    return (actual[finite] - expected[finite]).abs().max().item()


def main():
    queries, heads, features, positions = 22, 16, 512, 64
    parts, key_tile = 32, 32
    lengths = [0, 1, 33] + [65] * 18
    lengths.append(17759 - sum(lengths))
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)

    q_offsets = torch.arange(queries + 1, dtype=torch.int32, device="cuda")
    k_offsets = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    q = torch.zeros((queries, heads, features), dtype=torch.bfloat16, device="cuda")
    q_pos = torch.zeros((queries, heads, positions), dtype=torch.bfloat16, device="cuda")
    page_zero = (torch.arange(features) % 8).float() / 16 - 0.25
    page_one = 0.75 - page_zero
    page_values = torch.stack((page_zero, page_one))
    values = page_values[:, None, :].to(device="cuda", dtype=torch.bfloat16)
    position_keys = torch.zeros((2, 1, positions), dtype=torch.bfloat16, device="cuda")
    pages_cpu = torch.arange(offsets[-1], dtype=torch.int32) % 2
    pages = pages_cpu.cuda()

    partial = torch.empty((queries * heads, parts, features), device="cuda")
    stats = torch.empty((queries * heads, parts), device="cuda")
    output = torch.empty_like(q)
    lse = torch.empty((queries, heads), device="cuda")
    rows, keys, warps, stages = kernel._LAUNCH["partition", key_tile]
    _, _, merge_warps, merge_stages = kernel._LAUNCH["reduce", 0]

    errors = []
    for perturb in (False, True):
        if perturb:
            # Request 1 has one visible key. Flip its ID in the same allocation.
            pages_cpu[0] ^= 1
            pages[0] = int(pages_cpu[0])

        partial.fill_(float("nan"))
        stats.fill_(float("nan"))
        output.fill_(float("nan"))
        lse.fill_(float("nan"))
        kernel._tiled_attention[(queries, parts)](
            q, q_pos, values, position_keys, q_offsets, k_offsets, pages,
            partial, stats, kernel._LOG2_E, queries, 32, rows, keys, parts,
            num_warps=warps, num_stages=stages,
        )
        kernel._join_partitions[(queries, heads)](
            partial, stats, q_offsets, k_offsets, output, lse, queries, 32, parts,
            num_warps=merge_warps, num_stages=merge_stages,
        )
        torch.cuda.synchronize()

        expected_partial = torch.zeros((queries, parts, features))
        expected_stats = torch.full((queries, parts), -float("inf"))
        expected_output = torch.zeros((queries, features))
        expected_lse = torch.full((queries,), -float("inf"))
        for request, length in enumerate(lengths):
            if length == 0:
                continue
            ids = pages_cpu[offsets[request]:offsets[request + 1]].long()
            sums = torch.cat((torch.zeros(1), ids.cumsum(0)))
            expected_output[request] = torch.lerp(page_zero, page_one, sums[-1] / length)
            expected_lse[request] = math.log2(length)
            trips_per_part = math.ceil(math.ceil(length / key_tile) / parts)
            span = trips_per_part * key_tile
            for part in range(parts):
                start = part * span
                end = min(start + span, length)
                if start < end:
                    fraction = (sums[end] - sums[start]) / (end - start)
                    expected_partial[request, part] = torch.lerp(page_zero, page_one, fraction)
                    expected_stats[request, part] = math.log2(end - start)

        errors.extend((
            max_error(partial.view(queries, heads, parts, features),
                      expected_partial[:, None].expand(-1, heads, -1, -1)),
            max_error(stats.view(queries, heads, parts),
                      expected_stats[:, None].expand(-1, heads, -1)),
            max_error(output, expected_output[:, None].expand(-1, heads, -1).bfloat16().float()),
            max_error(lse, expected_lse[:, None].expand(-1, heads)),
        ))

    error = max(errors)
    verdict = "PASS" if error <= 1e-5 else "FAIL"
    print(f"PROBE {verdict} max_diff={error}")


if __name__ == "__main__":
    main()
