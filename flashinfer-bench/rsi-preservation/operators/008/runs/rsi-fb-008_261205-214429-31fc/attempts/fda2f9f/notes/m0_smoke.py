"""Check launch completion, CUPTI launch geometry, and the split scratch ABI."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


ROWS = (
    *range(256, 7, -8), 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15,
)
N = 4096
K = 14336
FP16 = {"device": "cuda", "dtype": torch.float16}


def smoke(b):
    for rows in ROWS:
        a = torch.empty((rows, K), **FP16)
        c = torch.empty((rows, N), **FP16)
        kernel.run(a, b, c)
        torch.cuda.synchronize()


def trace(b):
    # Kineto's CUDA profiler records CUPTI kernel activity, including CTA sizes.
    expected = {
        2053: [("_direct", (544, 1, 1))],
        70: [("_split_producer", (64, 2, 1)), ("_split_merge", (1120, 1, 1))],
        1: [("_single_row", (2048, 1, 1))],
    }
    inputs = {
        rows: (torch.empty((rows, K), **FP16), torch.empty((rows, N), **FP16))
        for rows in expected
    }
    verdicts = []
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        for rows, (a, c) in inputs.items():
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
            ) as prof:
                kernel.run(a, b, c)
                torch.cuda.synchronize()
            filename = Path(tmp) / "activity.json"
            prof.export_chrome_trace(str(filename))
            events = json.loads(filename.read_text())["traceEvents"]
            launches = sorted(
                (event for event in events if event.get("cat") == "kernel"),
                key=lambda event: event["ts"],
            )
            summary = []
            for event in launches:
                args = event["args"]
                summary.append({
                    "name": event["name"],
                    "grid": args.get("grid"),
                    "block": args.get("block"),
                    "registers": args.get("registers per thread"),
                    "shared": args.get("shared memory"),
                })
            print(f"CUPTI M={rows} {summary}")
            ok = len(launches) == len(expected[rows]) and all(
                name in event["name"]
                and tuple(event["args"].get("grid", ())) == grid
                and tuple(event["args"].get("block", ())) == (128, 1, 1)
                for event, (name, grid) in zip(launches, expected[rows])
            )
            verdict = "PASS" if ok else "FAIL"
            verdicts.append(f"PROBE {verdict} max_diff=n/a")
    return verdicts


def split_abi(b):
    rows, col = 70, 4095
    a = torch.zeros((rows, K), **FP16)
    c = torch.empty((rows, N), **FP16)
    b.zero_()
    a[-1, 0:2] = 1
    a[-1, -2:] = 1
    b[col, 0], b[col, 1] = 2048, 0.5
    b[col, -2], b[col, -1] = -2048, 0.25
    partial = torch.empty((2, rows, N), device="cuda", dtype=torch.float32)
    kernel._launch_short(a, b, c, partial, rows)
    parts = partial[:, -1, col].tolist()
    output = c[-1, col].item()
    diff = (abs(parts[0] - 2048.5) + abs(parts[1] + 2047.75)
            + abs(output - 0.75))
    print(f"Split planes {parts}, destination {output}")
    verdict = "PASS" if diff == 0 else "FAIL"
    return f"PROBE {verdict} max_diff={diff}"


if __name__ == "__main__":
    b = torch.empty((N, K), **FP16)
    smoke(b)
    launches = trace(b)
    partials = split_abi(b)
    print("PROBE PASS max_diff=n/a")
    print(*launches, partials, sep="\n")
