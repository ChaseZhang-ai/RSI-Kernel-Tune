"""Check the RMSNorm launch footprint and resources at all gate shapes."""

from math import prod
from pathlib import Path
import sys

import torch
from cupti import cupti


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from kernel import run
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


# Kernel symbol, grid size, and CTA threads for each selected route.
EXPECTED = {
    "wl0": ("_split_row", 14, 128),
    "wl1": ("_split_row", 2, 128),
    "wl2": ("_aligned_rows", 32, 256),
    "wl3": ("_split_row", 36, 128),
    "wl4": ("_aligned_rows", 270, 512),
    "wl5": ("_exact_rows", 7261, 64),
    "wl6": ("_exact_rows", 5975, 64),
    "wl7": ("_split_row", 128, 128),
    "strided": ("_strided_row", 7, 128),
}


def trace_one(args):
    run(*args)
    torch.cuda.synchronize()
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                records.append((
                    str(act.name), (act.grid_x, act.grid_y, act.grid_z),
                    (act.block_x, act.block_y, act.block_z), act.registers_per_thread,
                    act.static_shared_memory, act.dynamic_shared_memory,
                    (act.cluster_x, act.cluster_y, act.cluster_z), act.start, act.end,
                ))

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        run(*args)
        torch.cuda.synchronize()
        cupti.activity_flush_all(0)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()
    return records


def verify(name, args):
    records = trace_one(args)
    print(f"{name} rows={args[0].shape[0]} kernel_activities={len(records)}")
    if len(records) != 1:
        return False

    symbol, grid, block, regs, static, dynamic, cluster, start, end = records[0]
    # CUPTI can report zero cluster dimensions for a conventional CTA launch.
    cluster_size = prod(max(1, dim) for dim in cluster)
    print(
        f"{name} {symbol} grid={grid} threads={prod(block)} regs/thread={regs} "
        f"smem_static={static} smem_dynamic={dynamic} cluster_ctas={cluster_size}"
    )
    expected_symbol, ctas, threads = EXPECTED[name]
    registers_per_warp = ((regs * 32 + 255) // 256) * 256
    return (
        0 < start < end
        and expected_symbol in symbol
        and grid == (ctas, 1, 1)
        and block == (threads, 1, 1)
        and 0 < regs <= 255
        and registers_per_warp * (threads // 32) <= 65536
        and 0 <= static and 0 <= dynamic and static + dynamic <= 48 * 1024
        and cluster_size == 1
    )


def main():
    device = torch.device("cuda")
    torch.manual_seed(200)
    views = workload_views(load_problem())
    if {view["_wl_name"] for view in views} != EXPECTED.keys() - {"strided"}:
        raise ValueError("smoke matrix does not match the frozen workload group")
    results = []
    for view in views:
        args = gen_inputs(view, device) + allocate_outputs(view, device)
        results.append(verify(view["_wl_name"], args))

    x, weight, y = gen_inputs(views[0], device) + allocate_outputs(views[0], device)
    rows, width = x.shape
    x_storage = x.new_empty((rows, width * 2))
    w_storage = weight.new_empty(width * 2)
    y_storage = y.new_empty((rows, width * 2))
    x_view = x_storage[:, ::2].copy_(x)
    w_view = w_storage[::2].copy_(weight)
    results.append(verify("strided", (x_view, w_view, y_storage[:, ::2])))

    verdict = "PASS" if all(results) else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    main()
