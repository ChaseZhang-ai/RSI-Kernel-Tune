"""Check that each graded shape compiles and launches."""

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernel import run


def main():
    row_counts = (
        6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93,
        4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128,
    )
    device = torch.device("cuda")
    b = torch.ones((128, 2048), dtype=torch.float16, device=device)
    for m in row_counts:
        a = torch.ones((m, 2048), dtype=torch.float16, device=device)
        c = torch.empty((m, 128), dtype=torch.float16, device=device)
        run(a, b, c)
        torch.cuda.synchronize(device)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
