"""Certify synchronized entry-point launches for the complete M0 card group."""

import hashlib
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "8d23eb4135418ec99c86fd3c5f31546651530c0a1e643c48fac1fac0ec3b9ebf"
PATHS = ("_gemv", "_small_mma", "_weight_first", "_persistent")


class LaunchTrace:
    def __init__(self, name, kernel, launches):
        self.name = name
        self.kernel = kernel
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            print(f"FACT path={self.name} grid={grid} compile=started", flush=True)
            self.kernel.warmup(*args, grid=grid, **kwargs)
            print("FACT compile=passed launch=started", flush=True)
            compiled = self.kernel[grid](*args, **kwargs)
            self.launches.append((self.name, grid, args, compiled))
            return compiled

        return launch


def verify_resources(name, grid, args, compiled, m, sms):
    metadata = compiled.metadata
    warps = metadata.num_warps
    registers = compiled.n_regs
    shared = metadata.shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    if (metadata.num_ctas != 1 or not 0 < warps * 32 <= 1024
            or not 0 <= registers <= 255 or registers * warps * 32 > 65536
            or not 0 <= shared <= 227 * 1024 or not 0 <= tmem <= 512):
        raise RuntimeError(f"CTA resource limits exceeded: {metadata}, registers={registers}")
    if name == "_persistent":
        _, _, _, group, bn, stages = args
        width = args[2].block_shape[1]
        tiles = ((m + 127) // 128) * (28672 // bn)
        if grid != (min(sms, tiles),) or warps != 8 or tmem != 2 * bn or compiled.n_spills:
            raise RuntimeError("persistent grid, residency, or spill count changed")
        print(f"FACT tile=128x{bn}x64 stages={stages} slice={width} m_group={group}", flush=True)
    print(f"FACT synchronized=passed warps={warps} registers={registers} "
          f"shared_bytes={shared} tmem_columns={tmem} spills={compiled.n_spills}", flush=True)


def main():
    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card
    import torch

    source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if source != SOURCE_SHA256:
        raise RuntimeError(f"M0 source SHA-256 mismatch: {source}")
    clock = card.clock_state()
    if not clock.startswith("locked "):
        raise RuntimeError(f"expected locked card runner, observed {clock}")
    os.environ["FK_TARGET_SMS"] = "148"
    card._apply_b200_memory_cap()
    device = torch.device("cuda")
    sms = min(int(os.environ["FK_TARGET_SMS"]), torch.cuda.get_device_properties(device).multi_processor_count)
    print(f"FACT source_sha256={source} clock={clock} scheduling_cap={sms}", flush=True)

    problem = card.load_problem()
    cases = card.workload_views(problem)
    if len(cases) != 43 or len({case["workload"]["uuid"] for case in cases}) != 43:
        raise RuntimeError("expected all 43 distinct card workloads")
    run, dps = card._impl(problem, "kernel")
    if not dps or tuple(inspect.signature(run).parameters) != ("A", "B", "C"):
        raise RuntimeError("expected the frozen run(A, B, C) ABI")

    paths_seen = set()
    for case in cases:
        workload = case["workload"]
        definition = case["definition"]
        axes = card.resolved_axes(definition, workload["axes"])
        print(f"FACT workload={case['_wl_name']} uuid={workload['uuid']} axes={axes}", flush=True)
        shapes = card.tensor_shapes(definition["inputs"], axes)
        inputs = [torch.zeros(shapes[name], dtype=card.torch_dtype(spec["dtype"]), device=device)
                  for name, spec in definition["inputs"].items()]
        outputs = card.allocate_outputs(case, device)
        torch.cuda.synchronize()
        launches = []
        traces = {name: LaunchTrace(name, run.__globals__[name], launches) for name in PATHS}
        with patch.dict(run.__globals__, traces):
            run(*inputs, *outputs)
            torch.cuda.synchronize()
        (name, grid, args, compiled), = launches
        verify_resources(name, grid, args, compiled, axes["M"], sms)
        paths_seen.add(name)
        del inputs, outputs, args, launches, traces

    if paths_seen != set(PATHS):
        raise RuntimeError(f"missing entry-point launch paths: {set(PATHS) - paths_seen}")
    print(f"FACT source_sha256={source} synchronized_workloads={len(cases)} paths={sorted(paths_seen)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FACT {type(error).__name__}: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
    else:
        print("PROBE PASS max_diff=n/a", flush=True)
