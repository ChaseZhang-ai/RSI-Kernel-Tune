"""Check tile-column ownership in the licensed variant-25 route."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prior.submission import run


def main():
    columns = torch.arange(128, device="cuda")
    expected = torch.where(columns % 16 >= 8, columns + 1, 0).to(torch.float16)
    weights = torch.zeros((128, 2048), device="cuda", dtype=torch.float16)
    weights[:, 0] = expected
    max_diff = 0.0

    for rows in (34, 64):
        activations = torch.zeros((rows, 2048), device="cuda", dtype=torch.float16)
        activations[:, 0] = 1
        output = torch.full((rows, 128), -1, device="cuda", dtype=torch.float16)
        run(activations, weights, output)
        torch.cuda.synchronize()
        error = (output.float() - expected.float()).abs()
        error = torch.nan_to_num(error, nan=float("inf"), posinf=float("inf"))
        max_diff = max(max_diff, error.max().item())

    verdict = "PASS" if max_diff == 0.0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
