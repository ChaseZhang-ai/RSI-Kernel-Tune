"""Check the seeded row kernel's full reduction and strided writes."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    device = "cuda"
    dtype = torch.bfloat16
    hidden = 2048
    columns = torch.arange(hidden, device=device)
    canary = 32.0
    max_diff = 0.0
    passed = True
    for batch, stride in ((6, 1), (1, 1), (34, 1), (79, 1), (64, 1), (80, 2)):
        rows = torch.arange(batch, device=device)[:, None]
        values = ((rows * 3 + columns * 7) % 23 - 11) * 0.125
        weights = ((columns * 3) % 19 - 9) * 0.125
        x_storage = torch.empty((batch, hidden * stride), device=device, dtype=dtype)
        w_storage = torch.empty(hidden * stride, device=device, dtype=dtype)
        y_storage = torch.full_like(x_storage, canary)
        x = x_storage[:, ::stride]
        w = w_storage[::stride]
        y = y_storage[:, ::stride]
        x.copy_(values)
        w.copy_(weights)

        run(x, w, y)
        torch.cuda.synchronize()

        scale = torch.rsqrt(values.square().mean(dim=1, keepdim=True) + 1e-6)
        expected = ((values * scale) * weights).to(dtype).float()
        error = (y.float() - expected).abs()
        passed &= bool((error <= 0.01 + 0.01 * expected.abs()).all().item())
        max_diff = max(max_diff, error.nan_to_num(nan=float("inf")).max().item())
        if stride > 1:
            canary_error = (y_storage[:, 1::stride].float() - canary).abs()
            passed &= bool((canary_error == 0).all().item())
            max_diff = max(max_diff, canary_error.nan_to_num(nan=float("inf")).max().item())

    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    main()
