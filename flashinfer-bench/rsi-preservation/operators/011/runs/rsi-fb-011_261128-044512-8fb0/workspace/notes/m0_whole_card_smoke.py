import json
import os
from pathlib import Path

import torch

from kernel import run


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    root = Path(__file__).resolve().parents[1]
    card = json.loads((root / "eval/leaderboard/problem.json").read_text())
    axes = card["definition"]["axes"]
    n, k = axes["N"]["value"], axes["K"]["value"]
    workloads = card["group"]
    assert len(workloads) == 43
    for entry in workloads:
        m = entry["workload"]["axes"]["M"]
        a = torch.zeros((m, k), device="cuda", dtype=torch.float16)
        b = torch.zeros((n, k), device="cuda", dtype=torch.float16)
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)
        try:
            run(a, b, c)
            torch.cuda.synchronize()
        except Exception as exc:
            exc.add_note(f"{entry['name']} M={m} UUID={entry['workload']['uuid']}")
            raise
        del a, b, c
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
