"""Check Triton's request-local tile mapping at ragged request boundaries."""

from pathlib import Path
import sys

import torch
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import _HEADS, _LAUNCH, _locate_tile


@triton.jit
def _probe(Offsets, Coverage, REQUESTS: tl.constexpr, PAD: tl.constexpr,
           TOKENS: tl.constexpr, ROWS: tl.constexpr):
    tile = tl.program_id(0)
    request, _, end, first = _locate_tile(Offsets, tile, REQUESTS, PAD, TOKENS)
    lane = tl.arange(0, ROWS)
    token = first + lane // _HEADS
    row = first * _HEADS + lane
    # The first column of each pair is the owner, the second the flat row.
    # Padded rows and ownerless tiles must leave the canary untouched.
    location = Coverage + (tile * ROWS + lane) * 2
    tl.store(location, request, token < end)
    tl.store(location + 1, row, token < end)


def check(offsets, route):
    rows, _, warps, _ = _LAUNCH[route]
    heads = _HEADS.value
    tokens = rows // heads
    requests = len(offsets) - 1
    queries = offsets[-1]
    blocks = queries if tokens == 1 else triton.cdiv(queries, tokens) + requests - 1
    device_offsets = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    coverage = torch.full((blocks, rows, 2), -1, dtype=torch.int32, device="cuda")
    _probe[(blocks,)](
        device_offsets, coverage, requests, triton.next_power_of_2(requests),
        tokens, rows, num_warps=warps,
    )

    expected = torch.full((blocks, rows, 2), -1, dtype=torch.int32)
    tile = 0
    for request, (start, end) in enumerate(zip(offsets, offsets[1:])):
        for first in range(start, end, tokens):
            first_row = first * heads
            stop_row = min(first + tokens, end) * heads
            visible = stop_row - first_row
            expected[tile, :visible, 0] = request
            expected[tile, :visible, 1] = torch.arange(first_row, stop_row)
            tile += 1

    return (coverage.cpu() - expected).abs().max().item()


if __name__ == "__main__":
    error = max(
        check(offsets, route)
        for offsets in ([0, 5], [0, 0, 1, 1, 4, 9, 9, 11])
        for route in (("short", 32), ("medium", 0), ("wide", 0))
    )
    verdict = "PASS" if error == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={float(error)}")
