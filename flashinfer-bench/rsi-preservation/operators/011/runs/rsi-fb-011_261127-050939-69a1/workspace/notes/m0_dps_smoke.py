"""Launch every frozen DPS workload and check dispatch coverage."""

import sys
from collections import defaultdict
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


def expected_launch(m, n, sms):
    if m == 1:
        return "_gemv", (triton.cdiv(n, 4),)
    if m <= 16:
        return "_small_mma", (triton.cdiv(n, 64),)
    if m <= 64:
        return "_weight_first", (triton.cdiv(n, 64),)
    bn = 128 if 128 < m <= 256 else 256
    return "_persistent", (min(sms, triton.cdiv(m, 128) * triton.cdiv(n, bn)),)


class RecordedKernel:
    def __init__(self, name, function, calls):
        self.name = name
        self.function = function
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.function[grid](*args, **kwargs)
            self.calls.append((self.name, grid, compiled))
            return compiled

        return launch


def main():
    torch.manual_seed(SOL_SEED)
    props = torch.cuda.get_device_properties("cuda")
    shared_limit = props.shared_memory_per_block_optin
    calls = []
    for name in ("_gemv", "_small_mma", "_weight_first", "_persistent"):
        setattr(kernel, name, RecordedKernel(name, getattr(kernel, name), calls))

    problem = load_problem()
    assert problem["dps"] and problem["entry"] == "run"
    coverage = defaultdict(list)
    for view in workload_views(problem):
        a, b = gen_inputs(view, "cuda")
        (c,) = allocate_outputs(view, "cuda")
        workload = view["_wl_name"]
        print(f"Launching {workload} M={a.shape[0]}", flush=True)
        calls.clear()
        kernel.run(a, b, c)
        torch.cuda.synchronize()
        assert len(calls) == 1, (workload, len(calls))
        name, grid, compiled = calls[0]
        assert (name, grid) == expected_launch(a.shape[0], b.shape[0], props.multi_processor_count), (
            workload, name, grid
        )
        shared = compiled.metadata.shared
        assert shared <= shared_limit, (workload, shared, shared_limit)
        if name != "_gemv":
            ptx = compiled.asm["ptx"]
            assert any(op in ptx for op in ("mma.sync", "wgmma.mma", "tcgen05.mma")), workload
        coverage[(name, grid[0], shared)].append(workload)

    print(f"Launch coverage on {props.name} with {props.multi_processor_count} SMs "
          f"and {shared_limit} bytes available per CTA")
    for (name, ctas, shared), workloads in coverage.items():
        print(f"{name} {ctas} CTAs {shared} shared bytes {' '.join(workloads)}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
