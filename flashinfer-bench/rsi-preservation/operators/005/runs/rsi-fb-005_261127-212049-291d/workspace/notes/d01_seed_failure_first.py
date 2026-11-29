"""Check launch and completion for the seed's five failure-first workloads."""

import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile


ROOT = Path(__file__).resolve().parents[1]
SEED_HASH = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
WORKLOADS = (
    ("wl7", 4, 8, 16, True, False),
    ("wl6", 14, 16, 8, False, False),
    ("wl5", 15, 16, 8, False, False),
    ("wl16", 53, 32, 16, False, True),
    ("wl13", 56, 32, 16, False, True),
)


def matches_specialization(name, tile_m, tile_n, swap, peer_reduce):
    template = re.search(r"\bgemm_cluster\s*<([^>]+)>", name)
    if template:
        args = tuple(arg.strip() for arg in template[1].split(","))
        expected = (str(tile_m), str(tile_n), "7", "8", str(swap).lower(), str(peer_reduce).lower())
        return args == expected
    symbol = f"_Z12gemm_clusterILi{tile_m}ELi{tile_n}ELi7ELi8ELb{int(swap)}ELb{int(peer_reduce)}EE"
    return symbol in name


def main():
    actual_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if actual_hash != SEED_HASH:
        print(f"source verification failed: sha256={actual_hash}")
        print("PROBE FAIL max_diff=n/a")
        return

    sys.path.insert(0, str(ROOT))
    import kernel

    native = kernel._native
    selected = None

    def track_native(a, b, c, name, x, y, threads, clustered):
        nonlocal selected
        selected = name
        return native(a, b, c, name, x, y, threads, clustered)

    with (
        TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory,
        patch.object(kernel, "_native", track_native),
    ):
        trace = Path(directory) / "launch.json"
        for workload, m, tile_m, tile_n, swap, peer_reduce in WORKLOADS:
            grid = [256 // tile_n * 7, (m + tile_m - 1) // tile_m, 1]
            block = [256, 1, 1]
            route = f"gemm_cluster<{tile_m}, {tile_n}, 7, 8, {swap}, {peer_reduce}>"
            stage = "input allocation"
            selected = None
            print(f"{workload} M={m} expected={route} grid={grid} block={block}", flush=True)
            try:
                a = torch.zeros((m, 7168), dtype=torch.float16, device="cuda")
                b = torch.zeros((256, 7168), dtype=torch.float16, device="cuda")
                c = torch.empty((m, 256), dtype=torch.float16, device="cuda")
                torch.cuda.synchronize()
                stage = "start activity collection"
                with profile(activities=[ProfilerActivity.CUDA]) as capture:
                    stage = "run dispatch and launch"
                    kernel.run(a, b, c)
                    stage = "synchronize"
                    torch.cuda.synchronize()
                    stage = "finish activity collection"
                stage = "export activity trace"
                capture.export_chrome_trace(str(trace))
                stage = "verify launch activity"
                events = json.loads(trace.read_text())["traceEvents"]
                launches = [event for event in events if event.get("cat") == "kernel"]
                observed = [
                    (event["name"], event["args"].get("grid"), event["args"].get("block"))
                    for event in launches
                ]
                if len(observed) != 1:
                    raise RuntimeError(f"expected one kernel, observed {observed}")
                name, actual_grid, actual_block = observed[0]
                if (actual_grid != grid or actual_block != block
                        or not matches_specialization(name, tile_m, tile_n, swap, peer_reduce)):
                    raise RuntimeError(f"unexpected launch {observed[0]}")
                print(f"{workload} completed actual={name} grid={actual_grid} block={actual_block}", flush=True)
            except Exception as error:
                print(f"{workload} failed selected={selected} stage={stage}: "
                      f"{type(error).__name__}: {error}", flush=True)
                print("PROBE FAIL max_diff=n/a", flush=True)
                return
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
