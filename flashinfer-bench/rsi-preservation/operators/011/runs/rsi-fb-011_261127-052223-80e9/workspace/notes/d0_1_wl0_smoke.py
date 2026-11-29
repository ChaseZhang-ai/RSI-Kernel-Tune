from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    # wl0: exercise the frozen destination-passing entry with a real card shape.
    a = torch.zeros((256, 4096), device="cuda", dtype=torch.float16)
    b = torch.zeros((28672, 4096), device=a.device, dtype=a.dtype)
    c = torch.empty((256, 28672), device=a.device, dtype=a.dtype)
    run(a, b, c)
    torch.cuda.synchronize(a.device)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
