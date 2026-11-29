"""Check real-shape launch completion and the staged MLA launch order."""

from contextlib import ExitStack
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import kernel
import leaderboard


CASES = {
    "wl6": ((5, 1, 7), ("_direct",)),
    "wl0": ((33, 1, 34), ("_prefill",)),
    "wl16": ((22, 22, 17759), ("_prefill", "_merge")),
    "wl25": ((16384, 1, 16387), ("_prefill",)),
}
ROLE = re.compile(r"\b(_direct|_prefill|_merge)\b")


def collect_launch(launch, compiled):
    def run(*args, **kwargs):
        result = launch(*args, **kwargs)
        compiled.append(result)
        return result

    return run


def report_resources(workload, compiled):
    meta = compiled.metadata
    registers = compiled.n_regs
    shared = meta.shared
    columns = getattr(meta, "tmem_size", 0) or 0
    ir = compiled.asm.get("ttgir", "")
    print(
        f"{workload} {compiled.name} smem_B={shared} regs/thread={registers} "
        f"spills={compiled.n_spills} tmem_cols={columns} warps={meta.num_warps} "
        f"local_allocs={ir.count('ttg.local_alloc')} "
        f"local_loads={ir.count('ttg.local_load')} "
        f"layout_converts={ir.count('ttg.convert_layout')}",
        flush=True,
    )
    return (
        meta.num_warps == 4
        and shared <= 227 * 1024
        and registers <= 255
        and columns <= 512
    )


def main():
    leaderboard._apply_b200_memory_cap()
    views = {v["_wl_name"]: v for v in leaderboard.workload_views(leaderboard.load_problem())}
    topology_ok = resources_ok = True
    for workload, (expected_shape, expected_roles) in CASES.items():
        view = views[workload]
        axes = view["workload"]["axes"]
        shape = (axes["total_q"], axes["len_indptr"] - 1, axes["num_kv_indices"])
        if shape != expected_shape:
            raise ValueError(f"{workload} has shape {shape}, expected {expected_shape}")
        args = (*leaderboard.gen_inputs(view, "cuda"), *leaderboard.allocate_outputs(view, "cuda"))

        compiled = []
        with ExitStack() as stack:
            for name in ("_direct", "_prefill", "_merge"):
                jit = getattr(kernel, name)
                stack.enter_context(patch.object(jit, "run", collect_launch(jit.run, compiled)))
            kernel.run(*args)
            torch.cuda.synchronize()

        events = leaderboard._profile(lambda: kernel.run(*args))
        names = [name for name, _, _ in events]
        roles = tuple(m.group() if (m := ROLE.search(name)) else name for name in names)
        print(f"{workload} launches={len(roles)} roles={roles} expected={expected_roles}", flush=True)
        topology_ok &= roles == expected_roles
        for launch in compiled:
            resources_ok &= report_resources(workload, launch)

    print("PROBE PASS max_diff=n/a contract=launch_completion")
    print(f"PROBE {'PASS' if topology_ok else 'FAIL'} max_diff=n/a contract=ordered_launch_roles")
    print(f"PROBE {'PASS' if resources_ok else 'FAIL'} max_diff=n/a contract=resource_bounds")


if __name__ == "__main__":
    main()
