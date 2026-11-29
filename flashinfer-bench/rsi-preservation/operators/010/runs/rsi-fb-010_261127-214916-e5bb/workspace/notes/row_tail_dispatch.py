"""Compare the seed dispatch with the proposed masked partial-row dispatch."""

import hashlib
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kernel
from eval import leaderboard


MASKED_GRIDS = {
    112: (4, 96),
    120: (4, 96),
    248: (8, 96),
}
SEED_CONDITION = (
    "    if any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C)):\n"
)
TAIL_CONDITION = (
    "    if (\n"
    "        any(not tensor.is_contiguous() or tensor.data_ptr() % 16 for tensor in (A, B, C))\n"
    "        or m in (112, 120, 248)\n"
    "    ):\n"
)


class LaunchObserver:
    def __init__(self, jit_kernel, launches):
        self.jit_kernel = jit_kernel
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit_kernel[grid](*args, **kwargs)
            self.launches.append((compiled, grid))
            return compiled

        return launch


def launch_and_observe(run, a, b, c):
    launches = []
    with patch.dict(run.__globals__, {
        name: LaunchObserver(getattr(kernel, name), launches)
        for name in ("_gemv", "_matmul", "_strided_gemm")
    }):
        run(a, b, c)
        torch.cuda.synchronize()
    return launches


def variant():
    source = (ROOT / "kernel.py").read_text()
    assert source.count(SEED_CONDITION) == 1
    full_source = source.replace(SEED_CONDITION, TAIL_CONDITION)
    print(f"row-tail-only sha256={hashlib.sha256(full_source.encode()).hexdigest()}", flush=True)
    run_source = inspect.getsource(kernel.run).replace(SEED_CONDITION, TAIL_CONDITION)
    namespace = vars(kernel).copy()
    exec(compile(run_source, "<row-tail dispatch>", "exec"), namespace)
    return namespace["run"]


def main():
    os.environ["FK_TARGET_SMS"] = "148"
    sms = min(int(os.environ["FK_TARGET_SMS"]), torch.cuda.get_device_properties(0).multi_processor_count)
    torch.manual_seed(leaderboard.SOL_SEED)
    candidate = variant()
    dispatch_ok = True
    guards_ok = True
    output_ok = True
    max_diff = 0.0
    for workload in leaderboard.workload_views(leaderboard.load_problem()):
        m = workload["workload"]["axes"]["M"]
        if m not in MASKED_GRIDS and m != 8192:
            continue
        a, b = leaderboard.gen_inputs(workload, "cuda")
        n = b.shape[0]
        seed_grid = (min(sms, 1536 if m == 8192 else 96),)
        for label, run in (("seed", kernel.run), ("row-tail", candidate)):
            masked_grid = MASKED_GRIDS.get(m) if label == "row-tail" else None
            expected = ("_strided_gemm", masked_grid) if masked_grid else ("_matmul", seed_grid)
            guard = 32
            storage = torch.full((m + 2 * guard, n), 13.0, dtype=a.dtype, device=a.device)
            c = storage[guard:guard + m]
            print(f"{workload['_wl_name']} M={m} {label} expecting={expected}", flush=True)
            launches = launch_and_observe(run, a, b, c)
            actual = [(compiled.name, grid) for compiled, grid in launches]
            dispatch_ok &= actual == [expected]
            print(f"{workload['_wl_name']} M={m} {label} completed launches={actual}", flush=True)
            for compiled, _ in launches:
                metadata = compiled.metadata
                print(f"  shared={metadata.shared} regs={compiled.n_regs} "
                      f"warps={metadata.num_warps} tmem_cols={getattr(metadata, 'tmem_size', 'unreported')}")
            if masked_grid:
                guards_ok &= bool(torch.all(storage[:guard] == 13.0).item())
                guards_ok &= bool(torch.all(storage[-guard:] == 13.0).item())
                reference = a @ b.T
                stats, exceeds = leaderboard.sol_error_stats(c, reference, leaderboard.sol_tolerance(workload))
                max_diff = max(max_diff, stats["max_abs"])
                output_ok &= not exceeds
                print(f"  matched={stats['matched_ratio']:.6f} max_abs={stats['max_abs']}")
    print("Dispatch and grid")
    print(f"{'PROBE PASS' if dispatch_ok else 'PROBE FAIL'} max_diff=n/a")
    print("Destination guard rows")
    print(f"{'PROBE PASS' if guards_ok else 'PROBE FAIL'} max_diff=n/a")
    print("Logical output against card tolerance")
    print(f"{'PROBE PASS' if output_ok else 'PROBE FAIL'} max_diff={max_diff}")


if __name__ == "__main__":
    main()
