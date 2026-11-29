"""Check M0 launch geometry and synchronization, starting with wl13 from submission 107859."""

import hashlib
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


class LaunchObserver:
    def __init__(self, jit):
        self.jit = jit
        self.launches = []
        self.stage = "dispatch"

    def __getitem__(self, grid):
        def launch(*args, **options):
            self.stage = "compile"
            compiled = self.jit.run(*args, grid=grid, warmup=True, **options)
            self.stage = "load"
            _ = compiled.run
            self.stage = "launch"
            compiled = self.jit[grid](*args, **options)
            self.launches.append((grid, options, compiled))

        return launch


def check_workload(case, width, sms, observer):
    workload = case["workload"]
    name = case["name"]
    rows = workload["axes"]["batch_size"]
    observer.launches.clear()
    observer.stage = "allocate"
    x = torch.ones((rows, width), device="cuda", dtype=torch.bfloat16)
    w = torch.ones((width,), device="cuda", dtype=torch.bfloat16)
    y = torch.empty_like(x)
    torch.cuda.synchronize()

    parts = 1
    if rows <= 16:
        parts = 8
    elif rows <= 64:
        parts = 2
    if rows * parts > sms:
        parts = 1
    expected_grid = (rows,) if parts == 1 else (parts, rows)
    expected_threads = 512 if rows <= 256 else 128
    if name == "wl13":
        strides = [tensor.stride() for tensor in (x, w, y)]
        alignment = [tensor.data_ptr() % 16 for tensor in (x, w, y)]
        print(f"{name} {workload['uuid']} {rows}x{width} BF16 "
              f"strides={strides} addr_mod16={alignment} expected_grid={expected_grid}", flush=True)

    observer.stage = "dispatch"
    kernel.run(x, w, y)
    observer.stage = "synchronize"
    torch.cuda.synchronize()
    observer.stage = "launch contract"
    if len(observer.launches) != 1:
        raise AssertionError(f"expected one launch, observed {len(observer.launches)}")

    grid, options, compiled = observer.launches[0]
    actual_parts = options["PARTITIONS"]
    threads = 32 * compiled.metadata.num_warps
    if (grid, actual_parts, threads) != (expected_grid, parts, expected_threads):
        raise AssertionError(f"unexpected grid={grid} partitions={actual_parts} threads={threads}")
    if compiled.metadata.num_ctas != 1:
        raise AssertionError(f"unexpected cluster size {compiled.metadata.num_ctas}")

    # Check the column intervals of the observed dispatch without reading output values.
    partition_width = options["WIDTH"] // actual_parts
    intervals = [(p * partition_width, (p + 1) * partition_width) for p in range(actual_parts)]
    if intervals[-1][1] != width or any(a[1] != b[0] for a, b in zip(intervals, intervals[1:])):
        raise AssertionError(f"ownership intervals do not tile the row: {intervals}")

    shared = compiled.metadata.shared
    regs = compiled.n_regs
    spills = compiled.n_spills
    rounded_regs = ((regs + 7) // 8) * 8 * threads
    if threads > 1024 or regs > 255 or rounded_regs > 65536 or shared > 48 * 1024 or spills:
        raise AssertionError(f"resource limit: threads={threads} regs={regs} shared={shared} spills={spills}")

    print(f"{name} synchronized grid={grid} threads={threads} regs={regs} "
          f"shared={shared} spills={spills}", flush=True)


def main():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    width = card["definition"]["axes"]["hidden_size"]["value"]
    device = torch.cuda.get_device_properties(0)
    sms = min(device.multi_processor_count, int(os.environ.get("FK_TARGET_SMS", device.multi_processor_count)))
    source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"source={source} device={device.name} cc={device.major}.{device.minor} effective_sms={sms}", flush=True)

    observer = LaunchObserver(kernel._rmsnorm)
    kernel._rmsnorm = observer
    for case in sorted(card["group"], key=lambda case: case["name"] != "wl13"):
        try:
            check_workload(case, width, sms, observer)
        except AssertionError as error:
            if observer.stage != "launch contract":
                raise
            print(f"{case['name']} {observer.stage}: {error}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
            return
        except Exception as error:
            print(f"{case['name']} {observer.stage}: {type(error).__name__}: {error}", flush=True)
            raise
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
