import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


def main():
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        b = torch.zeros((128, 2048), dtype=torch.float16, device=device)
        for m in (6, 1, 2, 4, 5, 8):
            a = torch.zeros((m, 2048), dtype=torch.float16, device=device)
            c = torch.empty((m, 128), dtype=torch.float16, device=device)
            run(a, b, c)
            stream.synchronize()
            rows = 1 if m == 2 else 2
            print(f"vector gemv capability={capability} M={m} row_group={rows}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
