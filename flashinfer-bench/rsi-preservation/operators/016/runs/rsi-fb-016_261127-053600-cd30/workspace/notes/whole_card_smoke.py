"""Certify completed launches of the inherited kernel on the frozen card."""

from contextlib import ExitStack
from pathlib import Path
import random
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]

import leaderboard as card
import kernel


WORKLOADS = {
    "_one_key": ("wl1", "wl7", "wl11"),
    "_tiny": ("wl0", "wl6", "wl10"),
    "_single_sequence": ("wl2", "wl8", "wl9", "wl12", "wl13"),
    "_packed": ("wl3",),
    "_gluon_long": ("wl4", "wl5", "wl14"),
}


def observe_launch(family, launches):
    jit_kernel = getattr(kernel, family)
    original_run = jit_kernel.run

    def run(*args, grid, warmup, **kwargs):
        compiled = original_run(*args, grid=grid, warmup=warmup, **kwargs)
        if not warmup:
            launches.append((family, grid, compiled))
        return compiled

    return patch.object(jit_kernel, "run", run)


def main():
    views = card.workload_views(card.load_problem())
    expected = {name: family for family, names in WORKLOADS.items() for name in names}
    names = [view["_wl_name"] for view in views]
    if sorted(names) != sorted(expected):
        raise RuntimeError(f"Unexpected card workload list: {names}")

    device = torch.device("cuda")
    card._apply_b200_memory_cap()
    torch.manual_seed(card.SOL_SEED)
    random.seed(card.SOL_SEED)
    launches = []
    passed = True

    with ExitStack() as stack:
        for family in WORKLOADS:
            stack.enter_context(observe_launch(family, launches))
        for view in views:
            name = view["_wl_name"]
            inputs = card.gen_inputs(view, device)
            outputs = card.allocate_outputs(view, device)
            torch.cuda.synchronize(device)
            launches.clear()
            activities = card._profile(lambda: kernel.run(*inputs, *outputs))

            family = expected[name]
            if (len(activities) != 1 or len(launches) != 1 or
                    family != launches[0][0] or family not in activities[0][0] or
                    activities[0][2] <= activities[0][1]):
                print(f"{name}: expected {family}, activities={activities}, "
                      f"dispatches={[entry[0] for entry in launches]}", flush=True)
                passed = False
                continue

            _, grid, compiled = launches[0]
            meta = getattr(compiled, "metadata", None)
            print(f"{name} {family} completed=1 grid={grid} "
                  f"warps={getattr(meta, 'num_warps', None)} "
                  f"smem_B={getattr(meta, 'shared', None)} "
                  f"tmem_cols={getattr(meta, 'tmem_size', None)} "
                  f"regs={getattr(compiled, 'n_regs', None)} "
                  f"spills={getattr(compiled, 'n_spills', None)}", flush=True)

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
