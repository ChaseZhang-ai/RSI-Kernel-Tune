"""Verify one warmed GEMM launch at each official workload shape."""

import os
import sys
from pathlib import Path

import torch
from cupti import cupti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kernel import run


ROWS = (1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53)
N = 256
K = 7168


def expected_launch(m, sm_limit):
    if m == 1:
        return (128, 1, 1), (256, 1, 1)
    if m <= 128:
        grid = (16, (m + 15) // 16, 1)
    elif m <= 1024:
        grid = (4, (m + 31) // 32, 1)
    else:
        grid = (min(sm_limit, 2 * ((m + 127) // 128)), 1, 1)
    return grid, (128, 1, 1)


def main():
    local_cap = int(os.environ.setdefault("FK_TARGET_SMS", "148"))
    sm_limit = min(local_cap, torch.cuda.get_device_properties(0).multi_processor_count)
    options = {"device": "cuda", "dtype": torch.float16}
    operands = [
        (torch.empty((m, K), **options), torch.empty((N, K), **options),
         torch.empty((m, N), **options))
        for m in ROWS
    ]
    for args in operands:
        run(*args)
        torch.cuda.synchronize()

    records = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                grid = (act.grid_x, act.grid_y, act.grid_z)
                block = (act.block_x, act.block_y, act.block_z)
                shared = act.static_shared_memory + act.dynamic_shared_memory
                records.append((grid, block, shared, act.registers_per_thread))

    passed = True
    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
    try:
        for i, (m, args) in enumerate(zip(ROWS, operands)):
            start = len(records)
            run(*args)
            torch.cuda.synchronize()
            cupti.activity_flush_all(0)
            observed = records[start:]
            want_grid, want_block = expected_launch(m, sm_limit)
            if len(observed) != 1:
                print(f"[MEASURED] wl{i} M={m} launches={len(observed)} expected=1", flush=True)
                passed = False
                continue
            grid, block, shared, regs = observed[0]
            print(f"[MEASURED] wl{i} M={m} launches=1 grid={grid} block={block} "
                  f"smem={shared} regs={regs}", flush=True)
            resources_ok = shared <= 227 * 1024 and regs <= 255
            passed &= grid == want_grid and block == want_block and resources_ok
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
