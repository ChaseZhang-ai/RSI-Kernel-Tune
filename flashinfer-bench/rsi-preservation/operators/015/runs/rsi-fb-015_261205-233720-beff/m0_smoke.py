"""Check that the supplied DPS entry launches on the card's representative inputs."""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from kernel import run
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


def main():
    device = torch.device("cuda")
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    cases = (
        ("wl0", "_fused"),
        ("wl30", "_fused"),
        ("wl1", "_fused"),
        ("wl2", "_fused"),
        ("wl3", "_fused"),
        ("wl26", "_fused"),
        ("wl37", "_long -> _join"),
    )
    for name, launches in cases:
        view = views[name]
        print(f"Launching {name}", flush=True)
        inputs = gen_inputs(view, device)
        outputs = allocate_outputs(view, device)
        run(*inputs, *outputs)
        torch.cuda.synchronize(device)
        print(f"Completed {name} {launches}", flush=True)
        del inputs, outputs
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
