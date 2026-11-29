"""Smoke-test the destination-passing entry and trace one warmed call per shape."""

from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from kernel import run
from leaderboard import _profile, load_problem, workload_views


def main():
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    hidden_size = problem["definition"]["axes"]["hidden_size"]["value"]
    weight = torch.ones(hidden_size, device="cuda", dtype=torch.bfloat16)
    ok = True
    for view in workload_views(problem):
        batch = view["workload"]["axes"]["batch_size"]
        hidden = torch.ones((batch, hidden_size), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(hidden)
        run(hidden, weight, output)
        torch.cuda.synchronize()

        events = _profile(lambda: run(hidden, weight, output), include_memory=True)
        names = [name for name, _, _ in events]
        memcpy_count = sum(name.startswith("Memcpy") for name in names)
        memset_count = sum(name.startswith("Memset") for name in names)
        kernel_count = len(names) - memcpy_count - memset_count
        print(
            f"{view['_wl_name']} shape=({batch},{hidden_size}) "
            f"kernel_count={kernel_count} memcpy_count={memcpy_count} "
            f"memset_count={memset_count} activities={names!r}",
            flush=True,
        )
        ok &= (kernel_count, memcpy_count, memset_count) == (1, 0, 0)

    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
