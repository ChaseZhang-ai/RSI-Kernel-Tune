"""Run the staged launch chain at real card shapes without judging its outputs."""

import sys
from pathlib import Path

import torch


root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "eval")]

from kernel import run
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


def main():
    device = torch.device("cuda")
    smoke_names = {"wl0", "wl4", "wl8", "wl9"}
    views = [view for view in workload_views(load_problem())
             if view["_wl_name"] in smoke_names]
    assert {view["_wl_name"] for view in views} == smoke_names

    with torch.inference_mode():
        for view in views:
            inputs = gen_inputs(view, device)
            outputs = allocate_outputs(view, device)
            torch.cuda.synchronize(device)
            run(*inputs, *outputs)
            torch.cuda.synchronize(device)
            del inputs, outputs

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
