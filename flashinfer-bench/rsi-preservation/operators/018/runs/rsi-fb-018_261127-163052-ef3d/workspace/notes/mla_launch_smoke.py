"""Check the warmed CUDA launch sequence and grids for every card workload."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from leaderboard import (  # noqa: E402
    _apply_b200_memory_cap,
    allocate_outputs,
    gen_inputs,
    load_entry,
    load_problem,
    workload_views,
)


def expected_launches(batch, tokens):
    if batch == 1 and tokens <= 16:
        return [("_small", (16, 1, 1))]
    if batch == 1 and tokens <= 128:
        return [("_decode", (1, 1, 1))]
    chunk = 64 if batch == 1 or tokens < 9000 else 128
    parts = 4 if batch == 1 else 1
    return [
        ("_decode", (batch + tokens // chunk, 1, 1)),
        ("_merge", (batch, 16, parts)),
    ]


def observed_launches(run, arguments, trace_path):
    run(*arguments)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as profiler:
        run(*arguments)
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(trace_path))
    events = json.loads(trace_path.read_text())["traceEvents"]
    kernels = sorted(
        (event for event in events if event.get("cat") == "kernel"),
        key=lambda event: event["ts"],
    )
    return [(event["name"], tuple(event["args"]["grid"])) for event in kernels]


def main():
    _apply_b200_memory_cap()
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    views = workload_views(problem)
    run = load_entry(ROOT / "kernel.py", "run")
    with TemporaryDirectory(dir=ROOT / "notes") as directory:
        trace_path = Path(directory) / "launches.json"
        for view in views:
            name = view["_wl_name"]
            axes = view["workload"]["axes"]
            expected = expected_launches(axes["batch_size"], axes["num_kv_indices"])
            inputs = gen_inputs(view, "cuda")
            outputs = allocate_outputs(view, "cuda")
            actual = observed_launches(run, (*inputs, *outputs), trace_path)
            if actual != expected:
                print(f"{name} expected {expected}, observed {actual}", file=sys.stderr)
                print("PROBE FAIL max_diff=n/a")
                return
            del inputs, outputs
    print(f"Completed and verified the launch sequence and grids for {len(views)} workloads.",
          file=sys.stderr)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
