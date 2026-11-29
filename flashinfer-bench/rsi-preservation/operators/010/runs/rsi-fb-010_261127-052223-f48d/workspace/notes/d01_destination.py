"""Check full-reduction precision and destination writes on the tiled route."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    m, n, k = 35, 6144, 4096
    a = torch.zeros((m, k), device="cuda", dtype=torch.float16)
    b = torch.zeros((n, k), device="cuda", dtype=torch.float16)
    row_term = (torch.arange(m, device="cuda") % 3 + 1) * 0.25
    col_term = (torch.arange(n, device="cuda") % 4 + 1).to(torch.float32)
    a[:, 0] = 2048
    a[:, 64] = row_term
    a[:, -1] = -2048
    b[:, 0] = 1
    b[:, 64] = col_term
    b[:, -1] = 1

    storage = torch.full((m, 2 * n + 1), -8, device="cuda", dtype=torch.float16)
    c = storage[:, 1::2]
    expected = torch.full_like(storage, -8)
    expected[:, 1::2] = row_term[:, None] * col_term[None, :]
    run(a, b, c)
    torch.cuda.synchronize()

    error = (storage.float() - expected.float()).abs().amax().item()
    verdict = "PASS" if math.isfinite(error) and error == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={error}")


if __name__ == "__main__":
    main()
