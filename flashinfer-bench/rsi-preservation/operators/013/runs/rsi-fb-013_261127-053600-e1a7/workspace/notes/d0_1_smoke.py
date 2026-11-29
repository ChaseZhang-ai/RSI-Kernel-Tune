"""Check launch topology and resource bounds on the frozen card inputs."""

from math import prod
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from cupti import cupti
from triton.runtime.jit import JITFunction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from leaderboard import (
    _cupti_collect, _impl, allocate_outputs, gen_inputs, load_problem, workload_views,
)


def expected_kernels(batch, count):
    if batch > 1:
        return ("_chunked", "_chunked_merge")
    if count <= 4:
        return ("_small",)
    if count <= 128:
        return ("_decode",)
    return ("_decode", "_merge")


def launch_resources(kernel, grid):
    metadata = kernel.metadata
    threads = metadata.num_warps * 32
    shared = metadata.shared
    tmem = getattr(metadata, "tmem_size", None) or 0
    assert 0 < threads <= 1024 and 0 <= kernel.n_regs <= 255
    assert 0 <= shared <= 227 * 1024 and 0 <= tmem <= 512
    assert metadata.num_ctas == 1
    return (prod(grid), threads, kernel.n_regs, kernel.n_spills, shared, tmem)


def main():
    problem = load_problem()
    run, dps = _impl(problem, "kernel")
    assert dps
    device = torch.device("cuda")
    torch.manual_seed(200)
    calls = []
    launched = []
    original_launch = JITFunction.run

    def capture_launch(fn, *args, grid, warmup, **kwargs):
        compiled = original_launch(fn, *args, grid=grid, warmup=warmup, **kwargs)
        launched.append((fn.__name__, compiled, grid))
        return compiled

    with patch.object(JITFunction, "run", capture_launch):
        with _cupti_collect(cupti, [cupti.ActivityKind.CONCURRENT_KERNEL]) as activities:
            for view in workload_views(problem):
                inputs = gen_inputs(view, device)
                outputs = allocate_outputs(view, device)
                torch.cuda.synchronize()
                first = len(launched)
                start = cupti.get_timestamp()
                run(*inputs, *outputs)
                torch.cuda.synchronize()
                end = cupti.get_timestamp()
                expected = expected_kernels(inputs[0].shape[0], inputs[4].numel())
                calls.append((view["_wl_name"], expected, start, end, launched[first:]))
                del inputs, outputs

    activities.sort(key=lambda activity: activity[1])
    variants = set()
    for workload, expected, start, end, launches in calls:
        names = tuple(name for name, _, _ in launches)
        assert names == expected, (workload, names, expected)
        observed = [key for key, t0, t1 in activities if start <= t0 <= t1 <= end]
        assert len(observed) == len(expected), (workload, observed, expected)
        footprints = []
        for (name, compiled, grid), activity in zip(launches, observed):
            assert compiled.name in activity, (workload, compiled.name, activity)
            footprint = launch_resources(compiled, grid)
            if workload == "wl0":
                assert footprint[:2] == (16, 128), footprint
            footprints.append((name, *footprint))
        variant = tuple((name, compiled.hash) for name, compiled, _ in launches)
        if variant not in variants:
            variants.add(variant)
            print(f"{workload} (kernel, CTAs, threads, regs/thread, local words/thread, "
                  f"shared bytes, TMEM columns) {footprints}", flush=True)
    print(f"Synchronized {len(calls)} card workloads across {len(variants)} launch variants",
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(error, flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
    print("PROBE PASS max_diff=n/a", flush=True)
