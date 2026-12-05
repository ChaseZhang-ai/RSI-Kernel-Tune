"""Check tile-column ownership in the licensed variant-25 route."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior.submission import run


def main():
    columns = torch.arange(128)
    halves = columns.div(8, rounding_mode="floor") % 2
    values = (columns + 1).to(torch.float16)
    weights = torch.zeros((128, 2048), dtype=torch.float16)
    weights[columns, halves] = values
    weights = weights.cuda()
    max_diff = 0.0

    for rows in (34, 64):
        row_indices = torch.arange(rows)
        active_halves = row_indices % 2
        activations = torch.zeros((rows, 2048), dtype=torch.float16)
        activations[row_indices, active_halves] = 1
        output = torch.full((rows, 128), -1, device="cuda", dtype=torch.float16)
        run(activations.cuda(), weights, output)
        expected = torch.where(active_halves[:, None] == halves[None, :], values, 0)
        error = (output.cpu().float() - expected.float()).abs()
        max_diff = max(max_diff, error.nan_to_num(nan=float("inf")).max().item())

    verdict = "PASS" if max_diff == 0.0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}", flush=True)


if __name__ == "__main__":
    main()
