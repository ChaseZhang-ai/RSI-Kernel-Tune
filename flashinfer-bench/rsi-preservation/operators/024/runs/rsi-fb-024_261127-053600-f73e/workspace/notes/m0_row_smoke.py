"""Smoke-test the public entry and check its isolated GPU activity footprint."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

from kernel import run
from leaderboard import _kernel_events, load_problem, reference_callables, workload_views


def trace_call(call, trace_path=None):
    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        call()
        torch.cuda.synchronize()
    events = _kernel_events(prof, include_memory=True)
    copies = sum(name.startswith("Memcpy") for name, _, _ in events)
    memsets = sum(name.startswith("Memset") for name, _, _ in events)
    kernels = len(events) - copies - memsets
    launches = []
    if trace_path is not None:
        prof.export_chrome_trace(str(trace_path))
        launches = [
            event["args"]
            for event in json.loads(trace_path.read_text())["traceEvents"]
            if event.get("cat") == "kernel" and event["ph"] == "X"
        ]
    return kernels, copies, memsets, launches


def check_candidate(name, x, w, y, trace_path):
    kernels, copies, memsets, launches = trace_call(lambda: run(x, w, y), trace_path)
    print(f"{name}: batch={x.shape[0]} hidden={x.shape[1]} "
          f"kernels={kernels} copies={copies} memsets={memsets}")
    if (kernels, copies, memsets) != (1, 0, 0) or len(launches) != 1:
        raise AssertionError("Expected one traced kernel and no copies or memsets")

    launch = launches[0]
    grid = tuple(launch["grid"])
    block = tuple(launch["block"])
    registers = launch["registers per thread"]
    shared = launch["shared memory"]
    print(f"{name}: grid={grid} block={block} registers/thread={registers} "
          f"shared/CTA={shared} bytes")
    if grid != (x.shape[0], 1, 1) or block != (128, 1, 1):
        raise AssertionError("Unexpected CTA geometry")
    if not 0 < registers <= 255 or not 0 <= shared <= 48 * 1024:
        raise AssertionError("Unexpected register or shared-memory usage")


@torch.no_grad()
def main():
    problem = load_problem()
    views = workload_views(problem)
    hidden = problem["definition"]["axes"]["hidden_size"]["value"]
    eager, _ = reference_callables(problem)
    tensor_args = {"device": "cuda", "dtype": torch.bfloat16}
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        trace_path = Path(scratch) / "trace.json"
        for i, view in enumerate(views):
            name = view["_wl_name"]
            batch = view["workload"]["axes"]["batch_size"]
            x = torch.empty((batch, hidden), **tensor_args)
            w = torch.empty((hidden,), **tensor_args)
            y = torch.empty_like(x)
            check_candidate(name, x, w, y, trace_path)
            if i == 0:
                kernels, copies, memsets, _ = trace_call(lambda: eager(x, w))
                print(f"{name} eager: kernels={kernels} copies={copies} memsets={memsets}")
                if kernels <= 1:
                    raise AssertionError("Expected more eager kernel launches")

        x = torch.empty_strided((6, hidden), (2 * hidden + 1, 2), **tensor_args)
        w = torch.empty_strided((hidden,), (2,), **tensor_args)
        y = torch.empty_strided((6, hidden), (3 * hidden + 1, 3), **tensor_args)
        check_candidate("wl0 strided", x, w, y, trace_path)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(error)
        print("PROBE FAIL max_diff=n/a")
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a")
