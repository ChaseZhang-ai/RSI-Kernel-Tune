"""Smoke the archived control's launch count, geometry, and synchronization."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
BATCHES = (7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15)
WIDTH = 4096


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"seed SHA-256 mismatch: {digest}")
        return False

    sys.path.insert(0, str(ROOT))
    from kernel import run

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"seed={digest} device={device} gpu={props.name} cc={props.major}.{props.minor} "
          f"torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}")

    options = {"device": device, "dtype": torch.bfloat16}
    stream = torch.cuda.Stream(device=device)
    calls = []
    with torch.cuda.device(device), torch.cuda.stream(stream):
        h = torch.ones((max(BATCHES), WIDTH), **options)
        r = torch.ones_like(h)
        w = torch.ones(WIDTH, **options)
        out = torch.empty_like(h)
        assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in (h, r, w, out))
        for batch in BATCHES:
            if batch <= 16:
                expected = ("quartile_rows", batch * 4, 256)
            elif batch <= 170:
                expected = ("half_rows", batch * 2, 256)
            else:
                expected = ("streaming_rows", batch, 128)
            calls.append((str(batch), (h[:batch], r[:batch], w, out[:batch]), expected))

        strided = (
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones(2 * WIDTH, **options)[::2],
            torch.empty((2, 2 * WIDTH), **options)[:, ::2],
        )
        calls.append(("strided", strided, ("_strided_row", 2, 128)))
        stream.synchronize()

        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profile:
            for name, args, _ in calls:
                print(f"launch batch={name} stream={stream.cuda_stream}")
                run(*args)
                stream.synchronize()
            run(h[:0], r[:0], w, out[:0])
            stream.synchronize()

    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as tmp:
        trace = Path(tmp) / "launches.json"
        profile.export_chrome_trace(str(trace))
        records = json.loads(trace.read_text())["traceEvents"]
    kernels = sorted((event for event in records if event.get("cat") == "kernel"),
                     key=lambda event: event["ts"])

    if len(kernels) != len(calls):
        print(f"kernel count: observed={len(kernels)} expected={len(calls)}")
        return False
    matches = True
    for (name, _, (symbol, grid_x, block_x)), event in zip(calls, kernels):
        grid = event["args"]["grid"]
        block = event["args"]["block"]
        print(f"batch={name} kernel={event['name']} grid={grid} block={block}")
        matches &= symbol in event["name"] and grid == [grid_x, 1, 1] and block == [block_x, 1, 1]
    return matches


if __name__ == "__main__":
    print(f"PROBE {'PASS' if main() else 'FAIL'} max_diff=n/a")
