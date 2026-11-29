"""Check the M0 delivery tree through the destination-passing entry."""

import hashlib
import os
import re
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import torch
import triton
from torch.profiler import ProfilerActivity, profile
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


WIDTH = 2048
SENTINEL = -17
B200 = GPUTarget("cuda", 100, 32)
ROUTES = {"row": kernel._striped_row, "pack": kernel._stream_rows}

# Strided fixtures vary alignment, feature stride, and row stride independently.
CASES = (
    ("wl1", 1, "row", 16, {}),
    ("wl0", 6, "row", 8, {}),
    ("wl5", 12383, "pack", 2, {}),
    ("wl2", 34, "row", 4, {}),
    ("wl3", 79, "row", 1, {}),
    ("wl4", 16254, "pack", 2, {}),
    ("wl6", 64, "row", 2, {}),
    ("shift", 257, "row", 1, {"H": {"shift": 1}}),
    ("step", 257, "row", 1, {"R": {"step": 2}, "W": {"step": 2}, "Y": {"step": 2}}),
    ("odd", 257, "row", 1, {"H": {"pad": 1, "guard": False}}),
    ("mixed", 257, "pack", 2, {"H": {"pad": 2}, "Y": {"pad": 2}}),
)


def matrix(batch, *, step=1, pad=0, shift=0, guard=False):
    stride = WIDTH * step + pad
    start = shift + (stride if guard else 0)
    end = start + (batch - 1) * stride + (WIDTH - 1) * step + 1
    storage = torch.empty(end + (stride if guard else 0), device="cuda", dtype=torch.bfloat16)
    return storage, storage.as_strided((batch, WIDTH), (stride, step), start)


def operands(batch, layout):
    _, h = matrix(batch, **layout.get("H", {}))
    _, r = matrix(batch, **layout.get("R", {}))
    step = layout.get("W", {}).get("step", 1)
    w = torch.empty(WIDTH * step, device="cuda", dtype=torch.bfloat16)[::step]
    storage, y = matrix(batch, guard=True, **layout.get("Y", {}))
    h.fill_(1.0)
    r.fill_(0.5)
    w.fill_(1.25)
    storage.fill_(SENTINEL)
    torch.cuda.synchronize()
    return (h, r, w, y), storage


def coverage_errors(output, storage):
    written = torch.zeros_like(storage, dtype=torch.bool)
    written.as_strided(output.shape, output.stride(), output.storage_offset()).fill_(True)
    return torch.count_nonzero(written != (storage != SENTINEL)).item()


def observe(run, route, calls):
    def launch(*args, grid, warmup, **kwargs):
        compiled = run(*args, grid=grid, warmup=warmup, **kwargs)
        calls.append((route, grid, kwargs, compiled))
        return compiled

    return launch


def cuda_events(trace):
    return [
        ev.name() for ev in trace.profiler.kineto_results.events()
        if ev.device_type() == torch.autograd.DeviceType.CUDA
    ]


def binary_resources(compiled, cuobjdump):
    with NamedTemporaryFile(suffix=".cubin", dir=ROOT / "notes") as file:
        file.write(compiled.asm["cubin"])
        file.flush()
        report = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", file.name], text=True
        )
    return tuple(int(re.search(rf"\b{key}:\s*(\d+)", report).group(1))
                 for key in ("REG", "STACK", "LOCAL"))


def within_budget(warps, registers, scratch, local, tmem):
    return warps == 4 and 0 < registers <= 128 and scratch <= 64 and local == tmem == 0


def verdict(ok, contract):
    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff=n/a {contract}", flush=True)


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    device = torch.device("cuda", torch.cuda.current_device())
    target = triton.runtime.driver.active.get_current_target()
    sms = min(torch.cuda.get_device_properties(device).multi_processor_count,
              max(1, int(os.environ["FK_TARGET_SMS"])))
    bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"
    cuobjdump = str(bundled) if bundled.is_file() else shutil.which("cuobjdump")
    if cuobjdump is None:
        raise RuntimeError("cuobjdump is required for B200 binary resource metadata")

    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()[:12]
    calls, readings, checked = [], [], {}
    dispatch_ok = coverage_ok = budget_ok = tail_ok = True
    print("B200 107709 wl1 runtime error, 107781 wl0/wl5 runtime errors, "
          "107847 SOL 0.530056 with 7/7 timed", flush=True)
    with ExitStack() as patches:
        for route, fn in ROUTES.items():
            patches.enter_context(patch.object(fn, "run", observe(fn.run, route, calls)))

        for case, batch, route, tile, layout in CASES:
            if route == "row" and tile > 1:
                while tile > 1 and batch * tile > sms:
                    tile //= 2
            grid = triton.cdiv(batch, tile) if route == "pack" else batch * tile
            cold, cold_storage = operands(batch, layout)
            print(f"{case} batch={batch} expected={route}/{grid} "
                  f"strides={[x.stride() for x in cold]} "
                  f"base_mod16={[x.data_ptr() % 16 for x in cold]} stage=first_dispatch",
                  flush=True)
            kernel.run(*cold)
            print(f"{case} stage=first_synchronize", flush=True)
            torch.cuda.synchronize()
            warm, warm_storage = operands(batch, layout)
            print(f"{case} stage=repeat_dispatch", flush=True)
            with profile(activities=[ProfilerActivity.CUDA]) as trace:
                kernel.run(*warm)
                torch.cuda.synchronize()

            names = cuda_events(trace)
            geometry = [(name, shape) for name, shape, _, _ in calls]
            errors = coverage_errors(cold[-1], cold_storage) + coverage_errors(warm[-1], warm_storage)
            coverage_ok &= errors == 0
            dispatch_ok &= (geometry == [(route, (grid,))] * 2
                            and len(names) == 1 and ROUTES[route].__name__ in names[0])
            if not calls:
                raise RuntimeError(f"{case} did not reach a Triton launcher")
            footprints = set()
            for _, _, options, running in calls:
                if running.hash not in checked:
                    board = triton.compile(running.src, target=B200, options=options)
                    registers, stack, local = binary_resources(board, cuobjdump)
                    ptx = board.asm["ptx"]
                    target_label = re.search(r"^\.target\s+(\S+)", ptx, re.MULTILINE).group(1)
                    checked[running.hash] = (board, registers, stack, local, target_label)
                board, registers, stack, local, target_label = checked[running.hash]
                runtime = running.metadata
                offline = board.metadata
                budget_ok &= within_budget(
                    runtime.num_warps, running.n_regs, runtime.shared, running.n_spills,
                    getattr(runtime, "tmem_size", 0) or 0,
                )
                budget_ok &= within_budget(
                    offline.num_warps, registers, offline.shared, stack + local,
                    getattr(offline, "tmem_size", 0) or 0,
                )
                footprints.add(f"{running.n_regs}/{runtime.shared}/{running.n_spills}"
                               f":{registers}/{offline.shared}/{stack + local}")
                if case == "wl5":
                    ptx = board.asm["ptx"]
                    data = [line.strip() for line in ptx.splitlines()
                            if "ld.global.cg" in line or "st.global" in line]
                    reads = sum("ld.global.cg" in line for line in data)
                    stores = sum("st.global" in line for line in data)
                    packed = ptx.count(".f32x2")
                    tail_ok &= reads > 0 and stores > 0 and all(line.startswith("@") for line in data)
            readings.append(f"{case} {geometry[0][0]}/{geometry[0][1][0]} "
                            f"gpu={len(names)} guards={errors} {' '.join(sorted(footprints))}")
            if len(names) != 1 or ROUTES[route].__name__ not in names[0]:
                readings[-1] += f" trace={names}"
            calls.clear()

    print(f"source={source_hash} runtime=CC{target.arch} B200={target_label} compile-only "
          f"SM-budget={sms} block=128; regs/shared-B/local runtime:B200", flush=True)
    print("\n".join(readings), flush=True)
    print(f"wl5 B200 PTX activation loads={reads} stores={stores} "
          f"all predicated={tail_ok} f32x2={packed}", flush=True)
    verdict(dispatch_ok, "synchronized first/repeat DPS dispatch and one CUDA activity per trace")
    verdict(coverage_ok and tail_ok, "output coverage/guards and masked packed-tail accesses")
    verdict(budget_ok, "four-warps, register, shared scratch, spill and TMEM caps")


if __name__ == "__main__":
    main()
