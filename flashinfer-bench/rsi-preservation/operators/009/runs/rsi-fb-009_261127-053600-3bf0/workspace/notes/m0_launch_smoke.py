"""Launch and synchronize the delivered GEMM at each scored shape."""

import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


SCORED_ROWS = (
    6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93,
    4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128,
)


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    opts = {"device": "cuda", "dtype": torch.float16}
    b = torch.empty((kernel.N, kernel.K), **opts)

    for m in SCORED_ROWS:
        a = torch.empty((m, kernel.K), **opts)
        c = torch.empty((m, kernel.N), **opts)
        try:
            kernel.run(a, b, c)
            torch.cuda.synchronize()
        except Exception as exc:
            raise RuntimeError(f"Scored launch failed at M={m}") from exc

    m = 33
    a = torch.empty((kernel.K, m), **opts).T
    c = torch.empty((kernel.N, m), **opts).T
    kernel.run(a, b, c)
    torch.cuda.synchronize()

    a = torch.empty((1 + m * kernel.K,), **opts)[1:].view(m, kernel.K)
    c = torch.empty((m, kernel.N), **opts)
    kernel.run(a, b, c)
    torch.cuda.synchronize()

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
