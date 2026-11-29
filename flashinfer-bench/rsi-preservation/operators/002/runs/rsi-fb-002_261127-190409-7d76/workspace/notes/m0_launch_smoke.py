"""Verify the M0 entry point's launch coverage and geometry on the locked runner."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from kernel import run
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


PRIORITY = ("wl7", "wl6", "wl8")
EXPECTED = {
    "wl0": ("quartile", 4, 256),
    "wl1": ("quartile", 4, 256),
    "wl2": ("half", 2, 256),
    "wl3": ("half", 2, 256),
    "wl4": ("streaming", 1, 128),
    "wl5": ("streaming", 1, 128),
    "wl6": ("half", 2, 256),
    "wl7": ("quartile", 4, 256),
    "wl8": ("streaming", 1, 128),
    "wl9": ("streaming", 1, 128),
    "wl10": ("half", 2, 256),
    "wl11": ("half", 2, 256),
    "wl12": ("streaming", 1, 128),
    "wl13": ("quartile", 4, 256),
}


def check_launch(name, args, expected, trace_path):
    path, parts, threads = expected
    batch = args[0].shape[0]
    stream = torch.cuda.current_stream(args[0].device)
    stream.synchronize()
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as profiler:
            run(*args)
            stream.synchronize()
    except Exception as exc:
        print(f"SMOKE {name} batch={batch} path={path} completion=error", flush=True)
        raise RuntimeError(f"Launch or synchronization failed for {name}") from exc

    profiler.export_chrome_trace(str(trace_path))
    trace = json.loads(trace_path.read_text())
    launches = [event for event in trace["traceEvents"] if event.get("cat") == "kernel"]
    rows = batch * parts
    expected_kernel = "_strided_row" if path == "strided" else "_aligned_rows"
    observed = []
    for launch in launches:
        info = launch["args"]
        observed.append((launch["name"], info.get("grid"), info.get("block")))
    print(f"SMOKE {name} batch={batch} path={path} launches={len(launches)} "
          f"geometry={observed} completion=synchronized", flush=True)

    if threads == 0:
        return not launches
    if len(observed) != 1:
        return False
    kernel, grid, block = observed[0]
    return expected_kernel in kernel and grid == [rows, 1, 1] and block == [threads, 1, 1]


def main():
    device = torch.device("cuda")
    torch.manual_seed(200)
    views = {view["_wl_name"]: view for view in workload_views(load_problem())}
    assert views.keys() == EXPECTED.keys()
    order = (*PRIORITY, *(name for name in views if name not in PRIORITY))
    passed = True
    with TemporaryDirectory(dir=ROOT / "notes") as directory, torch.no_grad():
        trace_path = Path(directory) / "launch.json"
        for name in order:
            view = views[name]
            args = gen_inputs(view, device) + allocate_outputs(view, device)
            if not check_launch(name, args, EXPECTED[name], trace_path):
                passed = False
            del args

        batch, hidden = 2, 4096
        matrix_args = [
            torch.empty((batch, hidden * 2), device=device, dtype=torch.bfloat16)[:, ::2]
            for _ in range(3)
        ]
        weight = torch.empty(hidden * 2, device=device, dtype=torch.bfloat16)[::2]
        h, r, o = matrix_args
        h.zero_()
        r.zero_()
        weight.fill_(1)
        if not check_launch("strided", (h, r, weight, o), ("strided", 1, 128), trace_path):
            passed = False
        contiguous = gen_inputs(views["wl1"], device) + allocate_outputs(views["wl1"], device)
        offset_weight = torch.empty(hidden + 1, device=device, dtype=torch.bfloat16)[1:]
        offset_weight.copy_(contiguous[2])
        contiguous[2] = offset_weight
        if not check_launch("misaligned", contiguous, ("strided", 1, 128), trace_path):
            passed = False
        if not check_launch("empty_batch", (h[:0], r[:0], weight, o[:0]),
                            ("empty", 0, 0), trace_path):
            passed = False
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
