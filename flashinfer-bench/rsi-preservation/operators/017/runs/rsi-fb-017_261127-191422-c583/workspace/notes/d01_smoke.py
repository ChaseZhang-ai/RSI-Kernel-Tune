"""Smoke the frozen workload group and verify the seven-token launch route."""

import random
from pathlib import Path

import torch

import kernel
from eval import leaderboard as card


COHORT = {
    "wl0": "f7a038e9-6c18-4fd6-9b79-e349a4c79bd8",
    "wl6": "fab48473-c925-43b8-90b8-3110ede3e6a7",
    "wl12": "b8f94163-51d0-4a6f-8af1-6721221cfd67",
}


class TraceLaunch:
    def __init__(self, name, jit, launches):
        self.name = name
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **options):
            compiled = self.jit[grid](*args, **options)
            self.launches.append((self.name, grid, args[-8:], options, compiled))
            return compiled

        return launch


def smoke():
    problem_path = Path(__file__).resolve().parents[1] / "eval/leaderboard/problem.json"
    views = card.workload_views(card.load_problem(problem_path))
    launches = []
    for name in ("_single", "_simt_short", "_short", "_ragged"):
        setattr(kernel, name, TraceLaunch(name, getattr(kernel, name), launches))

    seen = set()
    routes = set()
    for view in views:
        label = view["_wl_name"]
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        torch.cuda.manual_seed_all(card.SOL_SEED)
        inputs = card.gen_inputs(view, "cuda")
        launches.clear()
        card.call_impl(view, kernel.run, inputs, True, "cuda", no_grad=True)
        if len(launches) != 1:
            print(f"{label}: expected one launch, saw {len(launches)}")
            return False

        route, grid, constants, options, compiled = launches[0]
        routes.add(route)
        if label in COHORT:
            uuid = view["workload"]["uuid"]
            metadata = compiled.metadata
            tmem = getattr(metadata, "tmem_size", 0) or 0
            print(f"{label} {uuid} {route} grid={grid} constexprs={constants} "
                  f"warps={metadata.num_warps} stages={options['num_stages']} "
                  f"shared={metadata.shared} regs={compiled.n_regs} tmem={tmem}")
            if (uuid != COHORT[label] or route != "_short" or grid != (2, 8)
                    or constants != (7, 7, 1, 1, 16, 16, 4, 4)
                    or metadata.num_warps != 2 or options["num_stages"] != 1
                    or metadata.shared > 48 * 1024 or compiled.n_regs > 255 or tmem != 0):
                return False
            seen.add(label)

    print(f"Synchronized {len(views)} workloads across {', '.join(sorted(routes))}")
    return len(views) == 21 and seen == COHORT.keys() and routes == {"_single", "_short", "_ragged"}


if __name__ == "__main__":
    print(f"PROBE {'PASS' if smoke() else 'FAIL'} max_diff=n/a")
