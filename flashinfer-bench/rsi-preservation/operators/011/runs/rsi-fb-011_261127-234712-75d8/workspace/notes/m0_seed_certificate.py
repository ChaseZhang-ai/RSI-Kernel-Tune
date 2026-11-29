"""Certify the staged seed's production launches and persistent slot reuse."""

import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import kernel
from leaderboard import (
    SOL_SEED,
    _Shifted,
    allocate_outputs,
    gen_inputs,
    load_problem,
    sol_error_stats,
    sol_tolerance,
    workload_views,
)


class ObserveLaunch:
    def __init__(self, name, jit, launches):
        self.name = name
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.jit[grid]

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            self.launches.append((self.name, grid, compiled))
            return compiled

        return record


def ceildiv(a, b):
    return (a + b - 1) // b


def expected_symbol(m):
    if m == 1:
        return "_gemv"
    if m in (16, 64):
        return "_full_small_mma"
    if m < 16:
        return "_small_mma"
    if m < 64:
        return "_weight_first"
    return "_persistent"


def resource_summary(compiled):
    meta = compiled.metadata
    return (
        f"symbol={compiled.name} shared={meta.shared} "
        f"threads={32 * meta.num_warps} regs={compiled.n_regs} "
        f"spills={compiled.n_spills} tmem_cols={meta.tmem_size or 0}"
    )


def check_persistent(m, grid, compiled, cap):
    bn, stages = (128, 6) if 128 < m <= 256 else (256, 4)
    part = 64 if m <= 1024 else 32
    assert grid == (min(cap, ceildiv(m, 128) * (28672 // bn)),), (m, grid)
    meta = compiled.metadata
    payload = stages * (128 + bn) * 64 * 2 + 128 * part * 2 + (2 * stages + 4) * 8
    assert payload <= meta.shared <= 227 * 1024, (m, payload, meta.shared)
    assert meta.tmem_size == 2 * bn <= 512, (m, meta.tmem_size)
    assert meta.num_ctas == 1, (m, meta.num_ctas)
    threads = 32 * meta.num_warps
    assert 6 <= meta.num_warps <= 8, (m, threads)
    assert 0 < compiled.n_regs <= 255, (m, compiled.n_regs)
    assert ceildiv(compiled.n_regs, 8) * 8 * threads <= 65536, (m, compiled.n_regs, threads)


def synchronized_launch(args, cursor, launches, device, cap):
    m = args[0].shape[0]
    kernel.run(*args)
    torch.cuda.synchronize(device)
    new_launches = launches[cursor:]
    assert len(new_launches) == 1, (m, len(new_launches))
    name, grid, compiled = new_launches[0]
    assert name == expected_symbol(m), (m, name)
    if name == "_persistent":
        check_persistent(m, grid, compiled, cap)
    if m == 64:
        assert grid == (448,), grid
        assert compiled.metadata.num_warps == compiled.metadata.num_stages == 4
    return name, grid, compiled


def smoke(views, launches, device, cap):
    anchors = {}
    symbols = set()
    for view in views:
        workload = view["_wl_name"]
        args = gen_inputs(view, device) + allocate_outputs(view, device)
        name, grid, compiled = synchronized_launch(args, len(launches), launches, device, cap)
        print(f"smoke {workload} M={args[0].shape[0]} {name} grid={grid[0]} synchronized", flush=True)
        symbols.add(name)
        if workload in {"wl0", "wl16", "wl24", "wl38", "wl39", "wl40"}:
            anchors[workload] = f"grid={grid[0]} {resource_summary(compiled)}"
        if workload == "wl24":
            pool = _Shifted(args, total_calls=2, seed=SOL_SEED)
            first = pool.next()
            shifted = pool.next()
            assert all(x.data_ptr() != y.data_ptr() for x, y in zip(first, shifted))
            assert all(x.data_ptr() % 256 == 0 and x.is_contiguous() for x in shifted)
            synchronized_launch(shifted, len(launches), launches, device, cap)
            anchors[workload] += f" shifted_sync=yes uuid={view['workload']['uuid']}"
            del first, shifted, pool

    assert len(views) == 43 and len(symbols) == 5, (len(views), sorted(symbols))
    print(f"smoke synchronized_workloads={len(views)} dispatch_symbols={len(symbols)} effective_cap={cap}")
    for workload, summary in anchors.items():
        print(f"smoke {workload} {summary}")
    print("PROBE PASS max_diff=n/a", flush=True)


def check_wrap(views, launches, device, cap):
    view = next(view for view in views if view["_wl_name"] == "wl39")
    a, b = gen_inputs(view, device)
    m, n = a.shape[0], b.shape[0]
    bm, bn = 128, 256
    m_tiles = ceildiv(m, bm)
    sentinel = -4096.0
    prefix = 128
    suffix = (m_tiles * bm - m) * n
    buffer = torch.full((prefix + m * n + suffix,), sentinel, dtype=a.dtype, device=device)
    c = buffer[prefix:prefix + m * n].view(m, n)
    _, grid, compiled = synchronized_launch((a, b, c), len(launches), launches, device, cap)
    ptx = compiled.asm["ptx"]
    for instruction in ("tcgen05.mma", "tcgen05.commit", "mbarrier.try_wait.parity", "cp.async.bulk.tensor"):
        assert instruction in ptx, instruction

    # wl39 fits inside one grouped-M block. CTA 0 visits tile 0 and then
    # grid-stride successors. Its third tile reuses the first TMEM slot.
    assert m_tiles == 17 and 0 < suffix
    assignments = range(0, m_tiles * (n // bn), grid[0])
    tol = sol_tolerance(view)
    max_diff = 0.0
    passed = True
    partial = False
    for tile in assignments:
        row = tile % m_tiles * bm
        col = tile // m_tiles * bn
        rows = slice(row, min(row + bm, m))
        cols = slice(col, col + bn)
        reference = a[rows] @ b[cols].T
        stats, exceeds = sol_error_stats(c[rows, cols], reference, tol)
        diff = stats["max_abs"]
        max_diff = max(max_diff, diff) if math.isfinite(diff) else float("inf")
        passed &= not exceeds
        partial |= row + bm > m

    for guard in (buffer[:prefix], buffer[-suffix:]):
        guard_diff = float((guard.float() - sentinel).abs().max().item())
        max_diff = max(max_diff, guard_diff) if math.isfinite(guard_diff) else float("inf")
        passed &= guard_diff == 0.0
    assert len(assignments) >= 3 and partial, (list(assignments), partial)
    print(f"wrap wl39 cta=0 assignments={list(assignments)} partial_rows={m % bm}")
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}", flush=True)


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    device = torch.device("cuda")
    physical = torch.cuda.get_device_properties(device).multi_processor_count
    cap = max(1, min(physical, int(os.environ["FK_TARGET_SMS"])))
    torch.manual_seed(SOL_SEED)
    views = workload_views(load_problem())
    launches = []
    observed = {
        name: ObserveLaunch(name, getattr(kernel, name), launches)
        for name in ("_gemv", "_full_small_mma", "_small_mma", "_weight_first", "_persistent")
    }
    with patch.multiple(kernel, **observed):
        smoke(views, launches, device, cap)
        check_wrap(views, launches, device, cap)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"conformance check failed: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
