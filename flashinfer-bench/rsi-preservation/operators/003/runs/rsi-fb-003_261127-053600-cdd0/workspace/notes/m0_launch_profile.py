"""Verify the card's NCU launch footprint for each row-kernel regime."""

import csv
import os
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CASES = {"wl0": (7, 4, 1), "wl7": (64, 2, 1), "wl5": (14521, 1, 1)}
REGISTERS = "launch__registers_per_thread"
STATIC_SHARED = "launch__shared_mem_per_block_static"
DYNAMIC_SHARED = "launch__shared_mem_per_block_dynamic"
LOCAL_LOAD = "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
LOCAL_STORE = "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"


def rounded(value, unit):
    return (value + unit - 1) // unit * unit


def read_launches(log, expected_grid):
    lines = log.splitlines()
    start = next(i for i, line in enumerate(lines) if '"Kernel Name"' in line and '"Metric Name"' in line)
    launches = {}
    fields = {REGISTERS, STATIC_SHARED, DYNAMIC_SHARED, LOCAL_LOAD, LOCAL_STORE}
    for row in csv.DictReader(lines[start:]):
        metric = row.get("Metric Name")
        if not metric:
            continue
        name = row["Kernel Name"].split("(", 1)[0].strip()
        grid = tuple(int(n) for n in re.findall(r"\d+", row["Grid Size"]))
        block = tuple(int(n) for n in re.findall(r"\d+", row["Block Size"]))
        if (name, grid, block) != ("_fused_row", expected_grid, (256, 1, 1)):
            raise ValueError(f"unexpected profiled launch: {name} grid={grid} block={block}")
        metrics = launches.setdefault(row["ID"], {})
        if metric in fields:
            metrics[metric] = float(row["Metric Value"].replace(",", ""))

    if len(launches) != 8 or any(metrics.keys() != fields for metrics in launches.values()):
        raise ValueError(f"expected eight complete profiled launches, captured {len(launches)}")
    return list(launches.values())


def verify_resources(launches):
    registers = int(max(metrics[REGISTERS] for metrics in launches))
    shared = int(max(metrics[STATIC_SHARED] + metrics[DYNAMIC_SHARED] for metrics in launches))
    if not 0 < registers <= 255 or shared != 32:
        raise ValueError(f"unexpected allocation: {registers} registers/thread, {shared} B shared")

    # Eight warps per block, four register partitions per multiprocessor.
    registers_per_partition = rounded(registers * 32, 256) * 2
    register_limit = (65536 // 4) // registers_per_partition
    # Use a conservative 256 B shared-memory allocation unit and 1 KiB system reserve.
    shared_limit = (228 * 1024) // (rounded(shared, 256) + 1024)
    resident_blocks = min(register_limit, shared_limit, 64 // 8, 2048 // 256, 32)
    local_load = sum(metrics[LOCAL_LOAD] for metrics in launches)
    local_store = sum(metrics[LOCAL_STORE] for metrics in launches)
    if not resident_blocks or local_load or local_store:
        raise ValueError(f"resident CTAs={resident_blocks}, local sectors load={local_load:g} store={local_store:g}")
    return registers, shared, resident_blocks, local_load, local_store


def profile(name, grid):
    result = subprocess.run(
        ["bash", "gpu_entry.sh", "ncu"], cwd=ROOT,
        env={**os.environ, "FK_LB_WORKLOAD_SCOPE": name},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        result.check_returncode()
        launches = read_launches(result.stdout, grid)
        registers, shared, blocks, loads, stores = verify_resources(launches)
    except (subprocess.CalledProcessError, StopIteration, ValueError, KeyError, TypeError) as exc:
        print(f"{name}: invalid NCU reading ({type(exc).__name__}: {exc})", flush=True)
        print("\n".join(result.stdout.splitlines()[-18:]), flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return

    print(f"{name}: {len(launches)}/8 fused launches, grid={grid}, block=(256, 1, 1), "
          f"regs/thread={registers}, shared={shared} B, local load/store sectors={loads:g}/{stores:g}, "
          f"B200 residency bound={blocks} CTAs ({8 * blocks} warps) per SM", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    for workload, expected_grid in CASES.items():
        profile(workload, expected_grid)
