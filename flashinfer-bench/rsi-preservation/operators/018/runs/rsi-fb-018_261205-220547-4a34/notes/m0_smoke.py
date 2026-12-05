"""Launch the native warm start at all scored shapes with synthetic CSR data."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


TOKEN_COUNTS = {
    1: (8, 108, 208, 308, 408, 508, 608, 708, 808, 2708, 1908, 1008, 2408, 1108, 1208),
    16: (2757, 1857, 3557, 4357, 7257, 8057, 5057, 9657, 5857, 10857, 6657, 12857,
         457, 14857, 17257, 8857),
    64: (27545, 30745, 33945, 37145, 40345, 44845, 48045, 51245, 54445, 57645,
         75145, 9945, 62345, 16345, 22745, 68745),
}


def main():
    device = torch.device("cuda")
    pages = 989669
    ckv = torch.zeros((pages, 1, 512), dtype=torch.bfloat16, device=device)
    kpe = torch.zeros((pages, 1, 64), dtype=torch.bfloat16, device=device)
    for batch, counts in TOKEN_COUNTS.items():
        q = torch.zeros((batch, 16, 512), dtype=torch.bfloat16, device=device)
        qp = torch.zeros((batch, 16, 64), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(q)
        lse = torch.empty((batch, 16), dtype=torch.float32, device=device)
        for tokens in counts:
            indptr = torch.tensor(
                [row * tokens // batch for row in range(batch + 1)],
                dtype=torch.int32,
                device=device,
            )
            positions = torch.arange(tokens, dtype=torch.int32, device=device)
            indices = (positions * 8191) % pages
            try:
                run(q, qp, ckv, kpe, indptr, indices, 0.125, out, lse)
                torch.cuda.synchronize(device)
            except Exception as exc:
                raise RuntimeError(f"Warm-start launch failed at {(batch, tokens)}") from exc
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
