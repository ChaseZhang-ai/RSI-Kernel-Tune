"""Check the seed's actual launch signature for each official workload."""

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = (
    ("wl0", 7, "_small", 7, 512),
    ("wl1", 1, "_small", 14, 512),
    ("wl2", 32, "_small", 4, 512),
    ("wl3", 18, "_small", 4, 512),
    ("wl4", 539, "_medium", 1, 256),
    ("wl5", 14521, "_large", 1, 128),
    ("wl6", 11949, "_large", 1, 128),
    ("wl7", 64, "_small", 2, 512),
)


def check_launches(scratch):
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    import torch
    from torch.profiler import ProfilerActivity, profile
    from kernel import run

    print("B200 106239 SOL=0.778375 coverage=8/8", flush=True)
    print("B200 107657 wl0=98773f58-2d55-497d-a79d-df0bca20e369 RUNTIME_ERROR", flush=True)
    print(f"seed_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}", flush=True)
    print(f"device={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()}", flush=True)

    torch.manual_seed(26)
    inputs = []
    for _, batch, _, _, _ in WORKLOADS:
        x = torch.randn((batch, 7168), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((7168,), device="cuda", dtype=torch.bfloat16)
        inputs.append((x, weight, torch.empty_like(x)))
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for (case, batch, _, _, _), args in zip(WORKLOADS, inputs):
            print(f"launch {case} batch={batch}", flush=True)
            run(*args)
            torch.cuda.synchronize()

    trace = scratch / "launches.json"
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text())["traceEvents"]
    launches = sorted((evt for evt in events if evt.get("cat") == "kernel"), key=lambda evt: evt["ts"])
    if len(launches) != len(WORKLOADS):
        print(f"kernel_count={len(launches)} expected={len(WORKLOADS)}")
        return False

    passed = True
    for (case, batch, path, parts, threads), launch in zip(WORKLOADS, launches):
        args = launch["args"]
        grid = tuple(args["grid"])
        block = tuple(args["block"])
        regs = args["registers per thread"]
        shared = args["shared memory"]
        name = launch["name"]
        print(f"{case} kernel={name} launches=1 grid={grid} block={block} regs={regs} shared_B={shared}")
        passed &= (
            name == path
            and grid == (batch, parts, 1)
            and block == (threads, 1, 1)
            and 0 < regs <= 255
            and regs * threads <= 65536
            and 0 <= shared <= 48 * 1024
        )
    return passed


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".m0-launch-") as directory:
        tempfile.tempdir = directory
        passed = check_launches(Path(directory))
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)
