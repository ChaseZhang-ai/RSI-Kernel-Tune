"""Check split scratch overwrite and the merge's handling of empty ranges."""

import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _join_partitions, _tiled_attention


def main():
    scale = 0.125
    heads, features, position_features = 16, 512, 64
    partitions, key_tile = 32, 32
    q_offsets = [0, 3, 3, 4, 6]
    k_offsets = [0, 65, 256, 256, 257]
    tokens = q_offsets[-1]

    pages = (torch.arange(k_offsets[-1], dtype=torch.int32) * 5 + 3) % 11
    q = torch.zeros((tokens, heads, features), dtype=torch.bfloat16)
    q[:, :, 0] = (torch.arange(heads) % 5 - 2) / 4
    q_pos = torch.zeros((tokens, heads, position_features), dtype=torch.bfloat16)
    q_pos[:, :, 17] = 0.5
    values = torch.zeros((11, 1, features), dtype=torch.bfloat16)
    values[:, 0, 0] = (torch.arange(11) - 5) / 4
    values[:, 0, -1] = (torch.arange(11) % 3 - 1) / 2
    pos_keys = torch.zeros((11, 1, position_features), dtype=torch.bfloat16)
    pos_keys[:, 0, 17] = (torch.arange(11) % 7 - 3) / 4

    q_dev, q_pos_dev, values_dev, pos_keys_dev, pages_dev = (
        tensor.cuda() for tensor in (q, q_pos, values, pos_keys, pages)
    )
    q_ptr = torch.tensor(q_offsets, device="cuda", dtype=torch.int32)
    k_ptr = torch.tensor(k_offsets, device="cuda", dtype=torch.int32)
    partial = torch.empty((tokens * heads, partitions, features), device="cuda")
    stats = torch.empty((tokens * heads, partitions), device="cuda")
    out = torch.empty_like(q_dev)
    lse = torch.empty((tokens, heads), device="cuda")
    maximum_error = 0.0
    sentinels_match = True

    for trial in range(2):
        if trial:
            q[:, :, 0] += 1
            values[0, 0, 0] += 1
            pages[62] = (pages[62] + 1) % 11
            q_dev.copy_(q)
            values_dev.copy_(values)
            pages_dev.copy_(pages)

        partial.fill_(float("nan"))
        stats.fill_(float("nan"))
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        _tiled_attention[(tokens, partitions)](
            q_dev, q_pos_dev, values_dev, pos_keys_dev, q_ptr, k_ptr, pages_dev,
            partial, stats, scale * math.log2(math.e), 4, 4, heads, key_tile, partitions,
            num_warps=4, num_stages=1,
        )
        _join_partitions[(tokens, heads)](
            partial, stats, q_ptr, k_ptr, out, lse, 4, 4, partitions,
            num_warps=4, num_stages=1,
        )

        expected_partial = torch.zeros((tokens, heads, partitions, features), dtype=torch.float64)
        expected_stats = torch.full((tokens, heads, partitions), -math.inf, dtype=torch.float64)
        expected_out = torch.zeros_like(q, dtype=torch.float64)
        expected_lse = torch.full((tokens, heads), -math.inf, dtype=torch.float64)

        for request in range(len(q_offsets) - 1):
            begin, end = q_offsets[request:request + 2]
            key_begin, key_end = k_offsets[request:request + 2]
            for token in range(begin, end):
                visible = key_end - key_begin - (end - token - 1)
                if visible <= 0:
                    if key_end > key_begin:
                        expected_out[token].fill_(float("nan"))
                    continue
                ids = pages[key_begin:key_begin + visible].long()
                vectors = values[ids, 0].double()
                positional = pos_keys[ids, 0, 17].double()
                scores = scale * (
                    q[token, :, 0, None].double() * vectors[None, :, 0]
                    + q_pos[token, :, 17, None].double() * positional[None, :]
                )
                expected_out[token] = scores.softmax(1) @ vectors
                expected_lse[token] = scores.logsumexp(1) * math.log2(math.e)
                for part, offset in enumerate(range(0, visible, key_tile)):
                    tile_scores = scores[:, offset:offset + key_tile]
                    tile_values = vectors[offset:offset + key_tile]
                    expected_partial[token, :, part] = tile_scores.softmax(1) @ tile_values
                    expected_stats[token, :, part] = tile_scores.logsumexp(1) * math.log2(math.e)

        for actual, expected in (
            (partial.reshape_as(expected_partial), expected_partial),
            (stats.reshape_as(expected_stats), expected_stats),
            (out, expected_out),
            (lse, expected_lse),
        ):
            actual = actual.cpu().double()
            sentinels_match &= torch.equal(actual.isnan(), expected.isnan())
            sentinels_match &= torch.equal(actual.isneginf(), expected.isneginf())
            finite = expected.isfinite()
            delta = (actual[finite] - expected[finite]).abs()
            if not delta.isfinite().all():
                maximum_error = math.inf
            else:
                maximum_error = max(maximum_error, delta.max().item())

        empty = expected_stats.isneginf()
        empty_values = partial.cpu().reshape_as(expected_partial)[empty]
        sentinels_match &= bool((empty_values == 0).all())

    verdict = "PASS" if maximum_error < 0.01 else "FAIL"
    print(f"PROBE {verdict} max_diff={maximum_error:.8g}")
    print(f"PROBE {'PASS' if sentinels_match else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
