"""Launch and synchronize the seeded GEMM on each frozen workload."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


M_VALUES = (
    256, 248, 240, 232, 224, 216, 208, 200, 192, 184,
    176, 168, 160, 152, 144, 136, 128, 120, 112, 104,
    96, 88, 80, 72, 64, 56, 48, 40, 32, 24,
    16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15,
)
N = K = 4096


def launch(label, a, b, c):
    print(f"Launching {label}", flush=True)
    run(a, b, c)
    torch.cuda.synchronize()
    print(f"Completed {label}", flush=True)


def main():
    options = {"device": "cuda", "dtype": torch.float16}
    b = torch.zeros((N, K), **options)
    for workload, m in enumerate(M_VALUES):
        a = torch.zeros((m, K), **options)
        c = torch.empty((m, N), **options)
        launch(f"wl{workload} M={m}", a, b, c)

    m = 35
    a = torch.zeros((m, 2 * K), **options)[:, ::2]
    c = torch.empty((m, 2 * N), **options)[:, ::2]
    launch(f"strided M={m}", a, b, c)

    a = torch.zeros(m * K + 1, **options)[1:].view(m, K)
    c = torch.empty(m * N + 1, **options)[1:].view(m, N)
    launch(f"unaligned M={m}", a, b, c)

    launch("empty M=0", torch.empty((0, K), **options), b,
           torch.empty((0, N), **options))
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
