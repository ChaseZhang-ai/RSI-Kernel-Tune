"""Launch the unchanged seed at three card shapes and synchronize each call."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    device = "cuda"
    fp8 = torch.float8_e4m3fn
    bias = torch.zeros(256, device=device, dtype=torch.bfloat16)
    # The favored group selects eight local experts and exercises both GEMMs.
    bias[:8] = 1
    w1 = torch.zeros((32, 4096, 7168), device=device, dtype=torch.uint8).view(fp8)
    w2 = torch.zeros((32, 7168, 2048), device=device, dtype=torch.uint8).view(fp8)
    s1 = torch.ones((32, 32, 56), device=device, dtype=torch.float32)
    s2 = torch.ones((32, 56, 16), device=device, dtype=torch.float32)

    for tokens in (7, 901, 14107):  # wl0, wl4, wl8
        logits = torch.zeros((tokens, 256), device=device, dtype=torch.float32)
        hidden = torch.zeros((tokens, 7168), device=device, dtype=torch.uint8).view(fp8)
        scale = torch.ones((56, tokens), device=device, dtype=torch.float32)
        output = torch.empty((tokens, 7168), device=device, dtype=torch.bfloat16)
        run(logits, bias, hidden, scale, w1, s1, w2, s2, 0, 1.0, output)
        torch.cuda.synchronize()

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
