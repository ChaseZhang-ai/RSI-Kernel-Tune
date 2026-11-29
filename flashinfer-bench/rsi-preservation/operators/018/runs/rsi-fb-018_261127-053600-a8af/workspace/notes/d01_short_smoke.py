import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WORKSPACE), str(WORKSPACE / "eval")]

from kernel import run
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


def main():
    case = next(case for case in workload_views(load_problem()) if case["_wl_name"] == "wl0")
    device = torch.device("cuda")
    torch.manual_seed(SOL_SEED)
    inputs = gen_inputs(case, device)
    outputs = allocate_outputs(case, device)
    torch.cuda.synchronize(device)

    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profile:
        run(*inputs, *outputs)
        torch.cuda.synchronize(device)

    with TemporaryDirectory(dir=WORKSPACE) as tmpdir:
        trace = Path(tmpdir) / "short_trace.json"
        profile.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]

    launches = [event for event in events if event.get("cat") == "kernel"]
    for event in launches:
        args = event["args"]
        print(f"wl0 kernel={event['name']} grid={args.get('grid')} block={args.get('block')}")

    expected = (
        len(launches) == 1
        and "_small" in launches[0]["name"]
        and launches[0]["args"].get("grid") == [16, 1, 1]
        and launches[0]["args"].get("block") == [128, 1, 1]
    )
    verdict = "PASS" if expected else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    main()
