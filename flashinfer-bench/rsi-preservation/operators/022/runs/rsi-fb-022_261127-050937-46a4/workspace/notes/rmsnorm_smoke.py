"""Check the shipped RMSNorm entry's launches on the frozen workload group."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


def main():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    width = card["definition"]["axes"]["hidden_size"]["value"]
    device = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    print(f"RMSNorm smoke device={torch.cuda.get_device_name(device)} cc={capability}")

    passed = True
    with TemporaryDirectory(dir=ROOT, prefix=".rmsnorm-trace-") as trace_dir:
        trace_path = Path(trace_dir) / "launch.json"
        for entry in card["group"]:
            batch = entry["workload"]["axes"]["batch_size"]
            hidden_states = torch.randn((batch, width), device="cuda", dtype=torch.bfloat16)
            weight = torch.randn(width, device="cuda", dtype=torch.bfloat16)
            output = torch.empty_like(hidden_states)
            torch.cuda.synchronize()

            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as trace:
                run(hidden_states, weight, output)
                torch.cuda.synchronize()

            trace.export_chrome_trace(str(trace_path))
            events = json.loads(trace_path.read_text())["traceEvents"]
            launches = [
                (event["args"].get("grid"), event["args"].get("block"))
                for event in events
                if event.get("cat") == "kernel"
            ]
            expected = [([batch, 1, 1], [128, 1, 1])]
            workload_passed = launches == expected
            passed &= workload_passed
            outcome = "PASS" if workload_passed else "FAIL"
            print(f"{entry['name']} {outcome} batch={batch} kernels={len(launches)} grid/block={launches}")

    print("PROBE PASS max_diff=n/a" if passed else "PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    main()
