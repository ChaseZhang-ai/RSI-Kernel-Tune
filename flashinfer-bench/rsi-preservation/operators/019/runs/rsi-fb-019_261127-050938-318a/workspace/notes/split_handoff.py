"""Check the split producer/merge interface with exact per-tile fixture values."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _merge, _prefill


def max_diff(got, expected):
    got = got.cpu().float()
    if not torch.equal(torch.isfinite(got), torch.isfinite(expected)):
        return float("inf")
    if not torch.equal(torch.isneginf(got), torch.isneginf(expected)):
        return float("inf")
    finite = torch.isfinite(expected)
    return (got[finite] - expected[finite]).abs().max().item()


def main():
    tokens, heads, dims = 3, 16, 512
    tile, splits = 32, 32
    qo = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
    ko = torch.tensor([0, 65, 65], dtype=torch.int32, device="cuda")
    pages = torch.arange(64, -1, -1, dtype=torch.int32, device="cuda")

    head_sign = 1 - 2 * (torch.arange(heads) % 2)
    tile_logits = torch.tensor([0.0, 1.0, -1.0])
    tile_values = torch.tensor([1.0, 2.0, 6.0])[:, None]
    tile_values = tile_values + (torch.arange(dims) % 8)[None, :] / 8
    page_tile = torch.arange(64, -1, -1) // tile
    q = torch.zeros((tokens, heads, dims), dtype=torch.bfloat16, device="cuda")
    q_pe_host = torch.zeros((tokens, heads, 64), dtype=torch.bfloat16)
    q_pe_host[:, :, 0] = head_sign
    q_pe = q_pe_host.cuda()
    cache = tile_values[page_tile, None, :].to(torch.bfloat16).cuda()
    pe_host = torch.zeros((pages.numel(), 1, 64), dtype=torch.bfloat16)
    pe_host[:, 0, 0] = tile_logits[page_tile]
    pe = pe_host.cuda()

    partial = torch.empty((tokens * heads, splits, dims), device="cuda")
    stats = torch.empty((tokens * heads, splits), device="cuda")
    out = torch.empty_like(q)
    lse = torch.empty((tokens, heads), device="cuda")
    _prefill[(tokens, splits)](
        q, q_pe, cache, pe, qo, ko, pages, partial, stats, 1.0,
        2, 2, heads, tile, splits, num_warps=4, num_stages=1,
    )
    _merge[(tokens, heads)](
        partial, stats, qo, ko, out, lse, 2, 2, splits, num_warps=4,
    )

    # Bottom-right alignment exposes 64 keys, 65 keys, and zero keys.
    counts = torch.tensor([[32.0, 32.0, 0.0], [32.0, 32.0, 1.0], [0.0, 0.0, 0.0]])
    mass = counts[:, None, :] * torch.exp2(head_sign[:, None] * tile_logits[None, :])
    total_mass = mass.sum(dim=-1)
    expected = (mass @ tile_values) / total_mass.clamp_min(1)[:, :, None]
    expected_stats = torch.full((tokens, heads, splits), float("-inf"))
    expected_stats[:, :, :3] = mass.log2()
    expected_partial = torch.zeros((tokens, heads, splits, dims))
    expected_partial[:, :, :3] = (mass > 0)[:, :, :, None] * tile_values

    error = max(
        max_diff(stats.view(tokens, heads, splits), expected_stats),
        max_diff(partial.view(tokens, heads, splits, dims), expected_partial),
        max_diff(lse, total_mass.log2()),
        max_diff(out, expected.to(torch.bfloat16).float()),
    )
    print(f"PROBE {'PASS' if error <= 1e-5 else 'FAIL'} max_diff={error}")


if __name__ == "__main__":
    main()
