"""Compile the delivery for B200 and smoke every card workload on the probe GPU."""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import make_backend
from triton.compiler.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


class TensorSpec:
    dtype = torch.float16
    device = "cuda"

    def __init__(self, rows, strided):
        self.shape = (rows, 4096)
        self.view = strided

    def is_contiguous(self):
        return not self.view

    def data_ptr(self):
        return 16

    def stride(self):
        return (8192, 2) if self.view else (4096, 1)


def cases():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    return [(entry["name"], entry["workload"]["axes"]["M"], False)
            for entry in card["group"]] + [("strided", 35, True)]


def geometry(m, strided, sms):
    if strided:
        return "_strided_gemm", (triton.cdiv(m, 32), 64), 0
    if m == 1:
        return "_gemv", (1024,), 0
    if m <= 16:
        return "_thin_gemm", (1, 256), 0
    if m <= 128:
        tm, tn = min(64, triton.next_power_of_2(m)), 64
        acc_slots = 1
    elif m <= 256:
        tm, tn = 64, 128
        acc_slots = 1
    else:
        tm, tn = 128, 256
        acc_slots = 2
    tiles = triton.cdiv(m, tm) * (4096 // tn)
    return "_matmul", (min(tiles, sms),), triton.cdiv(tiles, min(tiles, sms)) - acc_slots


class Capture:
    def __init__(self, fn, launches, execute):
        self.fn = fn
        self.launches = launches
        self.execute = execute

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.fn[grid](*args, **kwargs) if self.execute else None
            self.launches.append((self.fn, grid, args, kwargs, compiled))
        return launch


def capture_run(a, b, c, *, execute):
    launches = []
    names = ("_strided_gemm", "_gemv", "_thin_gemm", "_matmul")
    patches = {name: Capture(getattr(kernel, name), launches, execute) for name in names}
    with patch.multiple(kernel, **patches):
        kernel.run(a, b, c)
    assert len(launches) == 1, f"Expected one launch, found {len(launches)}"
    return launches[0]


@lru_cache(maxsize=None)
def binary_resources(compiled):
    dumper = shutil.which("cuobjdump")
    if not dumper:
        return None, 0
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        cubin = Path(tmp) / "owned.cubin"
        cubin.write_bytes(compiled.kernel)
        output = subprocess.check_output([dumper, "--dump-resource-usage", str(cubin)], text=True)
    counts = re.search(r"\bREG:(\d+)\b.*\bSHARED:(\d+)\b", output)
    assert counts, output
    return tuple(map(int, counts.groups()))


def resources(compiled):
    metadata = compiled.metadata
    binary_regs, static_shared = binary_resources(compiled)
    shared = metadata.shared + static_shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    threads = metadata.num_warps * 32
    assert 0 <= shared <= 227 * 1024, shared
    assert 0 <= tmem <= 512, tmem
    assert 0 < threads <= 1024, threads
    assert metadata.num_ctas == 1
    assert not getattr(metadata, "global_scratch_size", 0)
    regs = getattr(compiled, "n_regs", binary_regs)
    limits = [32, 2048 // threads]
    if shared:
        limits.append(228 * 1024 // shared)
    if tmem:
        limits.append(512 // tmem)
    if regs:
        assert regs <= 255, regs
        regs_per_warp = triton.cdiv(regs * 32, 256) * 256
        limits.append(65536 // (metadata.num_warps * regs_per_warp))
    assert min(limits) >= 1
    return shared, tmem, threads, regs, min(limits)


def check_handoffs(compiled, args):
    ir = compiled.asm["ttgir"]
    stages, slots, segment = args[8], args[11], args[13]
    assert ir.count("ttng.init_barrier ") == 2 * (stages + slots)
    match = re.search(r"ttg.warp_specialize\(([^)]+)\)", ir)
    assert match
    captures = match.group(1).split(", ")
    epilogue, feed, mma = re.split(r"(?m)^    partition[01]\(", ir)

    def rings(body):
        header = body.split(" num_warps(", 1)[0]
        names = re.findall(r"(%\w+): ", header)
        assert len(names) == len(captures), (names, captures)
        return dict(zip(captures, names))

    def slots_for(body, ring):
        return {ring, *re.findall(r"(%\w+) = ttg.memdesc_index " + re.escape(ring) + r"\[", body)}

    def consumes(body, ring, op):
        actual = set(re.findall(re.escape(op) + r" (%\w+)\b", body))
        assert actual & slots_for(body, ring), (op, ring, actual)

    feed_rings, mma_rings = rings(feed), rings(mma)
    assert "num_warps(1)" in feed and "num_warps(1)" in mma
    consumes(feed, feed_rings["%load_free"], "ttng.wait_barrier")
    consumes(feed, feed_rings["%load_ready"], "ttng.barrier_expect")
    ready = slots_for(feed, feed_rings["%load_ready"])
    tma_barriers = re.findall(r"ttng.async_tma_copy_global_to_local [^\n]+\] %\w+, (%\w+),", feed)
    assert len(tma_barriers) == 2 and set(tma_barriers) <= ready
    consumes(mma, mma_rings["%load_ready"], "ttng.wait_barrier")
    consumes(mma, mma_rings["%load_free"], "ttng.tc_gen5_commit")
    consumes(mma, mma_rings["%acc_free"], "ttng.wait_barrier")
    consumes(mma, mma_rings["%acc_ready"], "ttng.tc_gen5_commit")
    consumes(epilogue, "%acc_ready", "ttng.wait_barrier")
    consumes(epilogue, "%acc_free", "ttng.arrive_barrier")
    assert "ttng.tc_gen5_mma" in mma and "ttng.tmem_load" in epilogue
    assert ("ttng.async_tma_copy_local_to_global" in epilogue) == bool(segment)


def compile_b200(workloads, sms):
    target = GPUTarget("cuda", 100, 32)
    backend = make_backend(target)
    checked = {}
    with patch.object(torch.cuda, "get_device_properties",
                      return_value=SimpleNamespace(multi_processor_count=sms)):
        for label, m, strided in workloads:
            a, b, c = (TensorSpec(rows, strided) for rows in (m, 4096, m))
            fn, grid, args, kwargs, _ = capture_run(a, b, c, execute=False)
            assert (fn.__name__, grid) == geometry(m, strided, sms)[:2], (label, fn.__name__, grid)
            if fn.is_gluon():
                assert args[9] == grid[0]
            binder = create_function_from_signature(fn.signature, fn.params, backend)
            bound, specialization, options = binder(*args, **kwargs)
            _, signature, constants, attrs = fn._pack_args(backend, kwargs, bound, specialization, options)
            key = repr((fn.__name__, signature, constants, attrs, kwargs))
            if key in checked:
                continue
            source = GluonASTSource if fn.is_gluon() else ASTSource
            compiled = triton.compile(source(fn, signature, constants, attrs), target=target, options=kwargs)
            checked[key] = resources(compiled)
            print(f"FACT B200 {label} M={m} {fn.__name__} grid={grid} resources={checked[key]}", flush=True)
            if fn.is_gluon():
                check_handoffs(compiled, args)
    return checked


def tensor(rows, strided):
    if strided:
        return torch.empty((rows, 8192), device="cuda", dtype=torch.float16)[:, ::2]
    return torch.empty((rows, 4096), device="cuda", dtype=torch.float16)


def smoke(workloads, sms):
    kernels = []
    summaries = {}
    reuse = 0
    for label, m, strided in workloads:
        a, b, c = (tensor(rows, strided) for rows in (m, 4096, m))
        fn, grid, args, _, compiled = capture_run(a, b, c, execute=True)
        torch.cuda.synchronize()
        name, expected_grid, revisits = geometry(m, strided, sms)
        assert (fn.__name__, grid) == (name, expected_grid), (label, fn.__name__, grid)
        info = resources(compiled)
        if fn.is_gluon():
            assert args[9] == grid[0]
            check_handoffs(compiled, args)
            slices = 4096 // args[7]
            assert slices > args[8]
            reuse = max(reuse, revisits)
        print(f"FACT GPU {label} M={m} {name} grid={grid} sms={sms} resources={info}", flush=True)
        summaries[re.sub(r"^_matmul$", f"_matmul_{args[5:8]}", name)] = info
        kernels.append(compiled.name)

    assert reuse > 0, "No CTA reused an accumulator slot"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _, m, strided in workloads:
            a, b, c = (tensor(rows, strided) for rows in (m, 4096, m))
            kernel.run(a, b, c)
        torch.cuda.synchronize()
    events = [event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert events == kernels, (events, kernels)
    print(f"FACT GPU activity={len(events)} kernels for {len(workloads)} calls, "
          f"effective_sms={sms}, max_accumulator_slot_revisits={reuse}")
    print(f"FACT GPU resources (shared B, TMEM columns, threads, registers/thread, CTA upper bound)={summaries}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    workloads = cases()
    os.environ["FK_TARGET_SMS"] = "148"
    built = compile_b200(workloads, 148)
    print(f"FACT B200 {len(built)} resource-checked specializations", flush=True)
    if args.compile_only:
        return
    real_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    print(f"FACT GPU CC={torch.cuda.get_device_capability()}, SMs={real_sms}", flush=True)
    smoke(workloads, min(148, real_sms))
    print(f"FACT B200 compiled {len(built)} specializations covering all {len(workloads)} cases")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
