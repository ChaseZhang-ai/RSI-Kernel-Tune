"""Check the real DPS launches and exercise the persistent rings across tiles."""

import json
import math
import os
from pathlib import Path

import torch
import triton
from cupti import cupti

import kernel


def _expected_launch(m, n, cap):
    if m <= 8:
        rows = 1 if m == 2 else 2
        return "_short_rows", (n, triton.cdiv(m, rows), 1), 256, 48 * 1024, 0
    if m < 2048:
        bm = 8 if m <= 64 else 16
        bn = 16 if 128 < m <= 512 else 8
        return "_intermediate_rows", (triton.cdiv(n, bn), triton.cdiv(m, bm), 1), 512, 16 * 1024, 0
    bm = 64 if m <= 9216 else 128
    return "_sustained_rows", (min(cap, triton.cdiv(m, bm)), 1, 1), 256, 208 * 1024, 2 * bm


class _LaunchCapture:
    def __init__(self, jit_kernel, compiled):
        self.jit_kernel = jit_kernel
        self.compiled = compiled

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            code = self.jit_kernel[grid](*args, **kwargs)
            self.compiled.append(code)
            return code

        return launch


def _trace_launches(cases):
    records = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                records.append((
                    act.start, act.name,
                    (act.grid_x, act.grid_y, act.grid_z),
                    (act.block_x, act.block_y, act.block_z),
                    act.static_shared_memory + act.dynamic_shared_memory,
                    act.registers_per_thread,
                ))

    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
    try:
        for label, cap, (a, b, c) in cases:
            os.environ["FK_TARGET_SMS"] = str(cap)
            print(f"Launching {label} M={a.shape[0]} cap={cap}", flush=True)
            kernel.run(a, b, c)
            torch.cuda.synchronize()
    finally:
        cupti.activity_flush_all(0)
        cupti.activity_disable(kind)
        cupti.finalize()
    return sorted(records)


def main():
    root = Path(__file__).resolve().parents[1]
    card = json.loads((root / "eval/leaderboard/problem.json").read_text())
    axes = card["definition"]["axes"]
    n, k = axes["N"]["value"], axes["K"]["value"]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cap = max(1, min(sms, int(os.environ.get("FK_TARGET_SMS", "148"))))
    options = {"device": "cuda", "dtype": torch.float16}
    b = torch.randn((n, k), **options)
    cases = []
    for i, item in enumerate(card["group"]):
        m = item["workload"]["axes"]["M"]
        tensors = (torch.randn((m, k), **options), b, torch.empty((m, n), **options))
        cases.append((f"wl{i}", cap, tensors))
    for i in (7, 23):
        label, _, tensors = cases[i]
        cases.append((f"{label}-wrap", min(cap, 32), tensors))
    torch.cuda.synchronize()

    compiled = []
    for name in ("_short_rows", "_intermediate_rows", "_sustained_rows"):
        setattr(kernel, name, _LaunchCapture(getattr(kernel, name), compiled))
    trace = _trace_launches(cases)
    if len(trace) != len(cases) or len(compiled) != len(cases):
        print(f"Expected {len(cases)} launches, captured {len(trace)} CUDA and {len(compiled)} Triton")
        print("PROBE FAIL max_diff=n/a")
        return

    failures = []
    completed = {}
    resources = {}
    for (label, cap, (a, _, _)), (_, symbol, grid, block, shared, regs), code in zip(cases, trace, compiled):
        name, expected_grid, max_threads, shared_limit, tmem = _expected_launch(a.shape[0], n, cap)
        threads = math.prod(block)
        rounded_regs = triton.cdiv(regs, 8) * 8
        ptx = code.asm["ptx"]
        actual_tmem = getattr(code.metadata, "tmem_size", 0) or 0
        if tmem:
            slot_shape = f"memdesc<2x{n}x{tmem // 2}xf32"
            has_two_slots = any(
                "ttng.tmem_alloc" in line and slot_shape in line
                for line in code.asm["ttgir"].splitlines()
            )
            valid_tmem = tmem <= actual_tmem <= 512 and has_two_slots
            valid_block = 192 <= threads <= max_threads and threads % 32 == 0
        else:
            valid_tmem = actual_tmem == 0
            valid_block = threads == max_threads
        if (
            name not in symbol or grid != expected_grid or not valid_block or block[1:] != (1, 1)
            or shared > shared_limit or rounded_regs * threads > 65536
            or code.n_spills != 0
            or not valid_tmem
            or ("mma.sync" in ptx) != (name == "_intermediate_rows")
            or ("tcgen05.mma" in ptx) != bool(tmem)
            or ("cp.async.bulk.tensor" in ptx) != bool(tmem)
            or ("mbarrier.arrive.expect_tx" in ptx) != bool(tmem)
        ):
            failures.append((label, symbol, grid, block, shared, regs, actual_tmem, code.n_spills))
        variant = name if tmem == 0 else f"{name}-BM{tmem // 2}"
        completed.setdefault(variant, []).append(label)
        resources.setdefault(variant, set()).add((threads, shared, regs, actual_tmem, code.n_spills))
        if label.endswith("-wrap"):
            tile_count = triton.cdiv(a.shape[0], tmem // 2)
            if tile_count // grid[0] < 4:
                failures.append((label, tile_count, grid, "fewer than four tiles per CTA"))
            print(f"{label} completed with {tile_count} tiles on {grid[0]} CTAs")

    for variant, labels in completed.items():
        print(f"{variant} completed {','.join(labels)}")
        print(f"  (threads, shared bytes, regs/thread, TMEM columns, spills) {sorted(resources[variant])}")
    for failure in failures:
        print(f"Launch contract mismatch {failure}")
    print(f"PROBE {'FAIL' if failures else 'PASS'} max_diff=n/a")


if __name__ == "__main__":
    main()
