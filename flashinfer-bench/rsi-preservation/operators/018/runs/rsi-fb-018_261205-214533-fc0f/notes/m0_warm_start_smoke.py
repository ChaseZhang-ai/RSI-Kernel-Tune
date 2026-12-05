from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


WORKLOADS = {
    1: (8, 108, 208, 308, 408, 508, 608, 708, 808, 2708, 1908, 1008, 2408, 1108, 1208),
    16: (2757, 1857, 3557, 4357, 7257, 8057, 5057, 9657, 5857, 10857, 6657, 12857,
         457, 14857, 17257, 8857),
    64: (27545, 30745, 33945, 37145, 40345, 44845, 48045, 51245, 54445, 57645, 75145,
         9945, 62345, 16345, 22745, 68745),
}


def main():
    device = "cuda"
    bf16 = torch.bfloat16
    ckv = torch.zeros((989669, 1, 512), device=device, dtype=bf16)
    kpe = torch.zeros((989669, 1, 64), device=device, dtype=bf16)

    for batch, token_counts in WORKLOADS.items():
        q = torch.zeros((batch, 16, 512), device=device, dtype=bf16)
        qp = torch.zeros((batch, 16, 64), device=device, dtype=bf16)
        out = torch.empty_like(q)
        lse = torch.empty((batch, 16), device=device, dtype=torch.float32)

        for tokens in token_counts:
            # Synthetic CSR includes an empty row in each multi-row case.
            nonempty_rows = batch - 1 if batch > 1 else 1
            offsets = [tokens * row // nonempty_rows for row in range(nonempty_rows + 1)]
            if batch > 1:
                offsets.insert(1, 0)
            indptr = torch.tensor(offsets, device=device, dtype=torch.int32)
            indices = torch.arange(tokens, device=device, dtype=torch.int32)
            try:
                run(q, qp, ckv, kpe, indptr, indices, 0.04, out, lse)
                torch.cuda.synchronize()
            except Exception as error:
                raise RuntimeError(f"Warm-start smoke failed for batch={batch}, tokens={tokens}") from error

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
