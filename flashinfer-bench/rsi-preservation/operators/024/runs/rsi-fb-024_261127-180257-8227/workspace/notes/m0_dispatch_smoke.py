"""Trace one synchronized public RMSNorm invocation per card workload."""

import hashlib
from pathlib import Path
import sys

import torch
from cupti import cupti


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


WORKLOADS = (
    (6, "_rms_rows", (6, 4, 1), 256),
    (1, "_rms_rows", (1, 4, 1), 256),
    (34, "_rms_rows", (34, 4, 1), 128),
    (79, "_rms_rows", (79, 2, 1), 128),
    (16254, "_rms_stream", (8127, 1, 1), 256),
    (12383, "_rms_stream", (6192, 1, 1), 256),
    (64, "_rms_rows", (64, 2, 1), 128),
)


def main():
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    launches = []

    def request():
        return 8 * 1024 * 1024, 0

    def complete(activities):
        for activity in activities:
            if activity.kind == kind:
                launches.append((
                    activity.name,
                    (activity.grid_x, activity.grid_y, activity.grid_z),
                    (activity.block_x, activity.block_y, activity.block_z),
                    activity.registers_per_thread,
                    activity.static_shared_memory + activity.dynamic_shared_memory,
                ))

    torch.cuda.init()
    torch.cuda.synchronize()
    print(f"FACT kernel_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}", flush=True)
    verdicts = []
    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(request, complete)
        for index, (batch, family, grid, threads) in enumerate(WORKLOADS):
            x = torch.empty((batch, 2048), device="cuda", dtype=torch.bfloat16)
            w = torch.empty((2048,), device=x.device, dtype=x.dtype)
            y = torch.empty_like(x)
            first = len(launches)
            run(x, w, y)
            torch.cuda.synchronize()
            cupti.activity_flush_all(0)
            captured = launches[first:]
            del x, w, y

            matches = len(captured) == 1 and any(
                family in name and launch_grid == grid and block == (threads, 1, 1)
                for name, launch_grid, block, _, _ in captured
            )
            print(f"FACT wl{index} batch={batch} completed=1 launches={captured!r}", flush=True)
            verdicts.append(matches)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()

    for matches in verdicts:
        print(f"PROBE {'PASS' if matches else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
