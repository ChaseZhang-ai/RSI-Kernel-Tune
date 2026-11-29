"""D0.1 launch-only qualification for the checked-in RMSNorm seed."""

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
import triton
from torch.profiler import ProfilerActivity, profile
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

import kernel
from eval.leaderboard import (
    SOL_SEED,
    _apply_b200_memory_cap,
    allocate_outputs,
    gen_inputs,
    load_problem,
    workload_views,
)


ORDER = (
    "wl10", "wl11", "wl13", "wl0", "wl1", "wl2", "wl3", "wl4", "wl5", "wl6",
    "wl7", "wl8", "wl9", "wl12",
)
SEED_SHA256 = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"


def expected_variant(batch):
    for limit, rows, warps, vector in (
        (512, 4, 2, 16), (4096, 8, 4, 16), (131072, 32, 2, 8),
    ):
        if batch <= limit:
            return rows, warps, vector, batch % rows == 0
    return 16, 4, 8, batch % 16 == 0


def check_metadata(compiled, warps):
    meta = compiled.metadata
    assert (meta.num_warps, meta.num_ctas) == (warps, 1), meta
    assert meta.shared == 0 and not getattr(meta, "tmem_size", 0), meta
    assert not re.search(r"\b(?:bar|barrier)\.sync\b", compiled.asm["ptx"])


def cta_residency_ceiling(warps, registers, shared):
    threads = warps * 32
    assert 0 < threads <= 1024 and 0 < registers <= 255
    assert 0 <= shared <= 227 * 1024
    registers_per_cta = triton.cdiv(registers * 32, 256) * 256 * warps
    return min(
        32, 2048 // threads, 64 // warps, 65536 // registers_per_cta,
        (228 * 1024) // max(1, shared),
    )


def cross_compile(variants, scratch):
    objdump = shutil.which("cuobjdump")
    signature = {"X": "*bf16", "W": "*bf16", "Y": "*bf16", "batch": "i32"}
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    for variant in sorted(variants):
        rows, warps, vector, full = variant
        constants = dict(zip(("ROWS", "WARPS", "VECTOR", "FULL"), variant))
        source = GluonASTSource(kernel._rmsnorm, signature, constants, attrs)
        compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                  options={"num_warps": warps})
        check_metadata(compiled, warps)
        stats = "registers=unavailable"
        if objdump:
            binary = scratch / "seed.cubin"
            binary.write_bytes(compiled.asm["cubin"])
            result = subprocess.run([objdump, "--dump-resource-usage", str(binary)],
                                    check=True, capture_output=True, text=True)
            registers = int(re.search(r"\bREG:\s*(\d+)", result.stdout)[1])
            stack = int(re.search(r"\bSTACK:\s*(\d+)", result.stdout)[1])
            assert stack == 0, result.stdout
            ceiling = cta_residency_ceiling(warps, registers, compiled.metadata.shared)
            assert ceiling >= 1
            stats = f"registers={registers} cta_ceiling={ceiling}"
        print(f"B200_COMPILE rows={rows} warps={warps} vector={vector} "
              f"full={int(full)} shared=0 tmem=0 {stats}", flush=True)


def trace_kernel(prof, path, name, grid, block):
    prof.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    entries = [event for event in trace["traceEvents"] if event.get("ph") == "X"]
    activities = [event for event in entries if event.get("cat") == "kernel"]
    transfers = [event for event in entries if event.get("cat") in {"gpu_memcpy", "gpu_memset"}]
    assert len(activities) == 1 and not transfers, (activities, transfers)
    event = activities[0]
    assert event["name"].split("(", 1)[0] == name, event
    assert event["args"]["grid"] == list(grid), event
    assert event["args"]["block"] == list(block), event
    return event["args"]


def launch_workloads(views, scratch):
    _apply_b200_memory_cap()
    torch.manual_seed(SOL_SEED)
    random.seed(SOL_SEED)
    dispatch = []

    def record_dispatch(x, w, y, batch, rows, warps, vector, full, *, num_warps,
                        **_runtime_options):
        dispatch.append((batch, rows, warps, vector, full, num_warps))

    kernel._rmsnorm.add_pre_run_hook(record_dispatch)
    coverage = {}
    for name in ORDER:
        view = views[name]
        batch = view["workload"]["axes"]["batch_size"]
        variant = expected_variant(batch)
        rows, warps, vector, full = variant
        grid = (triton.cdiv(batch, rows), 1, 1)
        workload_id = view["workload"]["uuid"]
        label = f"{name} uuid={workload_id} shape=({batch},128) route={variant} grid={grid[0]}"
        stage = "allocation"
        print(f"START {label}", flush=True)
        try:
            args = gen_inputs(view, "cuda") + allocate_outputs(view, "cuda")
            assert args[0].shape == args[2].shape == (batch, 128)
            assert args[1].shape == (128,)
            assert all(x.is_contiguous() and x.dtype == torch.bfloat16 for x in args)
            torch.cuda.synchronize()

            stage = "compile"
            compiled = kernel._rmsnorm.warmup(*args, batch, *variant, grid=grid,
                                             num_warps=warps)
            check_metadata(compiled, warps)
            dispatch.clear()

            stage = "trace_setup"
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                stage = "launch"
                kernel.run(*args)
                stage = "synchronize"
                torch.cuda.synchronize()

            stage = "trace"
            assert dispatch == [(batch, *variant, warps)], dispatch
            recorded = trace_kernel(prof, scratch / "smoke.json", compiled.name, grid,
                                    (32 * warps, 1, 1))
            registers = recorded.get("registers per thread") or compiled.n_regs
            assert not getattr(compiled, "n_spills", 0), compiled.n_spills
            ceiling = cta_residency_ceiling(warps, registers, compiled.metadata.shared)
            assert ceiling >= 1
            coverage.setdefault(variant, []).append(name)
            print(f"DONE {name} kernels=1 name={compiled.name} grid={grid[0]} "
                  f"threads={32 * warps} registers={registers} cta_ceiling={ceiling}", flush=True)
        except Exception as exc:
            print(f"FAILED {label} stage={stage} {type(exc).__name__}: {exc}", flush=True)
            raise
    for variant, names in coverage.items():
        print(f"COVERAGE route={variant} synchronized={','.join(names)}", flush=True)


def main():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_hash == SEED_SHA256, source_hash
    problem = load_problem()
    assert problem["dps"] and problem["entry"] == "run"
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    assert len(views) == len(ORDER) and views.keys() == set(ORDER), views.keys()
    variants = {expected_variant(view["workload"]["axes"]["batch_size"])
                for view in views.values()}
    with tempfile.TemporaryDirectory(prefix="seed_smoke_", dir=ROOT / "notes") as tmp:
        scratch = Path(tmp)
        tempfile.tempdir = tmp
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        if sys.argv[1:] == ["--compile-only"]:
            cross_compile(variants, scratch)
            return
        assert not sys.argv[1:], sys.argv[1:]
        launch_workloads(views, scratch)
        cross_compile(variants, scratch)
    print(f"SMOKE sha256={source_hash} synchronized={len(views)}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
