"""Trace one synchronized destination-passing launch per frozen GEMM view."""

import sys
from collections import Counter
from functools import partial
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from leaderboard import allocate_outputs, gen_inputs, load_entry, load_problem, workload_views, _profile


def check_launch(run, view, expected, *, strided=False):
    label = view["_wl_name"] + (" strided destination" if strided else "")
    a, b = gen_inputs(view, "cuda")
    (c,) = allocate_outputs(view, "cuda")
    if strided:
        c = torch.empty_strided(c.shape, (2 * c.shape[1], 2), dtype=c.dtype, device=c.device)

    torch.cuda.synchronize()
    try:
        names = [name for name, _, _ in _profile(partial(run, a, b, c))]
    except Exception:
        print(f"Launch smoke stopped at {label} (M={a.shape[0]}, expected {expected})", file=sys.stderr)
        raise

    if len(names) != 1 or expected not in names[0]:
        print(f"{label}: expected one {expected} launch, observed {names}", file=sys.stderr)
        return False
    return True


def smoke():
    problem = load_problem()
    views = workload_views(problem)
    run = load_entry(ROOT / problem["kernel_file"], problem["entry"])
    counts = Counter()
    for view in views:
        m = view["workload"]["axes"]["M"]
        expected = "_gemv" if m == 1 else "_thin_gemm" if m <= 16 else "_matmul"
        if not check_launch(run, view, expected):
            return False
        counts[expected] += 1

    if not check_launch(run, views[0], "_strided_gemm", strided=True):
        return False
    counts["_strided_gemm"] += 1
    print(f"Synchronized launch families across {len(views)} frozen views and one strided case: "
          + ", ".join(f"{name}={count}" for name, count in sorted(counts.items())), file=sys.stderr)
    return True


if __name__ == "__main__":
    print("PROBE PASS max_diff=n/a" if smoke() else "PROBE FAIL max_diff=n/a")
