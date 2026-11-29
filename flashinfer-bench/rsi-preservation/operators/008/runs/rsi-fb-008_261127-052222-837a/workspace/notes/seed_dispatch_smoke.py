"""Launch the seeded destination-passing entry across the frozen workload group."""

import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import (
    SOL_SEED,
    allocate_outputs,
    gen_inputs,
    load_problem,
    workload_views,
)


def launch(name, a, b, c):
    try:
        kernel.run(a, b, c)
        torch.cuda.synchronize()
    except Exception as exc:
        raise RuntimeError(f"{name} launch smoke failed for M={a.shape[0]}") from exc


def main():
    device = "cuda"
    random.seed(SOL_SEED)
    torch.manual_seed(SOL_SEED)
    views = workload_views(load_problem())
    for view in views:
        a, b = gen_inputs(view, device)
        (c,) = allocate_outputs(view, device)
        launch(view["_wl_name"], a, b, c)

    # The final card shape provides a row tail for the affine fallback.
    strided_a = torch.empty((a.shape[0], a.shape[1] + 8), device=device, dtype=a.dtype)[:, :-8]
    strided_a.copy_(a)
    strided_c = torch.empty((c.shape[0], c.shape[1] + 8), device=device, dtype=c.dtype)[:, :-8]
    launch("strided tensors", strided_a, b, strided_c)

    misaligned_c = torch.empty(c.numel() + 1, device=device, dtype=c.dtype)[1:].view_as(c)
    launch("misaligned contiguous destination", a, b, misaligned_c)
    launch("empty destination", a[:0], b, c[:0])
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
