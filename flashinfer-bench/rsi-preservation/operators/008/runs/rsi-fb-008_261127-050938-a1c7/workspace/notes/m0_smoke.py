"""Run the M0 launch and topology checks through the destination-passing entry."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def expected_launches(m, sm_count):
    if m == 1:
        return ("_gemv",), (2048, 1, 1), (128, 1, 1), None
    for limit, tm, tn, splits in (
        (16, 16, 64, 2), (32, 32, 64, 2), (64, 32, 64, 1),
        (128, 128, 64, 2), (256, 64, 128, 1), (float("inf"), 128, 256, 1),
    ):
        if m <= limit:
            tiles = ((m + tm - 1) // tm) * (4096 // tn)
            names = ("_matmul", "_sum_partials") if splits == 2 else ("_matmul",)
            return names, (min(tiles, sm_count // splits), splits, 1), (256, 1, 1), limit


def run_and_sync(a, b, c, device, label):
    try:
        assert kernel.run(a, b, c) is None
        torch.cuda.synchronize(device)
    except Exception:
        print(f"Smoke launch failed on {device} at {label}", flush=True)
        raise


def check_trace(a, b, c, device, label, names, grid, block):
    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as capture:
        run_and_sync(a, b, c, device, label)
    with TemporaryDirectory(dir=ROOT / "notes") as directory:
        trace = Path(directory) / "trace.json"
        capture.export_chrome_trace(str(trace))
        events = json.loads(trace.read_text())["traceEvents"]
    launches = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    actual = tuple(e["name"].split("(", 1)[0].split()[-1] for e in launches)
    if actual != names:
        raise ValueError(f"{label}: expected {names}, measured {actual}")
    first = launches[0]["args"]
    footprint = (tuple(first["grid"]), tuple(first["block"]))
    if footprint != (grid, block):
        raise ValueError(f"{label}: expected grid/block {(grid, block)}, measured {footprint}")
    return first.get("shared memory")


def main():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    rows = [entry["workload"]["axes"]["M"] for entry in card["group"]]
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    limit = props.shared_memory_per_block_optin
    print(f"Device {props.name} CC {props.major}.{props.minor}, "
          f"{props.multi_processor_count} SMs, CTA shared limit {limit} B", flush=True)
    options = {"device": device, "dtype": torch.float16}
    b = torch.zeros((4096, 14336), **options)
    routes = set()
    try:
        for m in rows:
            a = torch.zeros((m, 14336), **options)
            c = torch.empty((m, 4096), **options)
            names, grid, block, route = expected_launches(m, props.multi_processor_count)
            label = f"M={m} {names[0]} splits={grid[1]}"
            run_and_sync(a, b, c, device, label)
            if route not in routes:
                actual_shared = check_trace(a, b, c, device, label, names, grid, block)
                print(f"{label} launches={names} grid={grid} block={block} "
                      f"trace_shared={actual_shared}", flush=True)
                routes.add(route)

        m = 35
        assert m in rows
        a = torch.zeros((m, 14344), **options)[:, :14336]
        b = torch.zeros((14336, 4096), **options).T
        c = torch.empty((m, 8192), **options)[:, ::2]
        label = f"M={m} strided A={a.stride()} B={b.stride()} C={c.stride()}"
        run_and_sync(a, b, c, device, label)
        check_trace(a, b, c, device, label, ("_strided_gemm",), (2, 64, 1), (128, 1, 1))
        print(f"{label} launches=('_strided_gemm',)", flush=True)

        footprints = sorted(size for (dev, _), size in kernel._NATIVE_SHARED_BYTES.items() if dev == device)
        if len(footprints) != 6 or max(footprints) > limit:
            raise ValueError(f"compiled shared footprints {footprints} exceed route count or CTA limit {limit}")
    except (AssertionError, KeyError, ValueError) as error:
        print(f"Topology failure on {device}: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a")
        return

    print(f"Synchronized {len(rows)} frozen shapes and one strided shape, "
          f"compiled native shared footprints {footprints} B", flush=True)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
