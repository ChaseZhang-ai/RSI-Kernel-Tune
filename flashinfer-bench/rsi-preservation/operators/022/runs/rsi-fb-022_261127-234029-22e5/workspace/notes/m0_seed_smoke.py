"""Check target resources and trace one warmed seed launch per card workload."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from eval import leaderboard as card
import kernel

SEED_SHA = "8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61"
FAILED_SHA = "a7637cf51e331bf4dd8c80bdfb9e43cca56519a363bc343ce14a195178a6d666"
FAILED_UUID = "4b5050f5-d6ab-4b20-bb9c-409c073f4d37"


def geometry(batch):
    rows = 1 if batch <= 64 else 4 if batch <= 1024 else 8
    return rows, (batch + rows - 1) // rows


def compile_target(workloads, scratch):
    resources = {}
    groups = {}
    for workload in workloads:
        batch = workload["workload"]["axes"]["batch_size"]
        rows, _ = geometry(batch)
        signature = dict.fromkeys(("x_ptr", "weight_ptr", "output_ptr"), "*bf16")
        signature["batch_size"] = "i32"
        constants = {"ROWS": rows, "FEATURES": 512, "HAS_TAIL": batch % rows != 0}
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
        if batch == 1:
            constants["batch_size"] = 1
        elif batch % 16 == 0:
            attrs[(3,)] = [["tt.divisibility", 16]]
        signature.update(dict.fromkeys(constants, "constexpr"))
        source = ASTSource(kernel._rmsnorm, signature, constants, attrs)
        compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                  options={"num_warps": 4, "num_stages": 1})
        binary = compiled.asm["cubin"]
        digest = hashlib.sha256(binary).hexdigest()[:12]
        groups.setdefault(digest, []).append(workload["_wl_name"])
        if digest in resources:
            continue

        cubin = scratch / f"{digest}.cubin"
        cubin.write_bytes(binary)
        dump = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)],
                                       text=True)
        usage = {name: int(value) for name, value in
                 re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)", dump)}
        registers = usage["REG"]
        shared = usage["SHARED"] + compiled.metadata.shared
        register_block = triton.cdiv(registers * 32, 256) * 256 * 4
        shared_block = triton.cdiv(shared, 256) * 256
        max_resident = min(32, 64 // 4, 2048 // 128, 65536 // register_block,
                           (228 * 1024) // shared_block if shared_block else 32)
        assert compiled.metadata.num_warps == 4 and compiled.metadata.num_ctas == 1
        assert 0 < registers <= 255 and shared <= 48 * 1024 and max_resident >= 1
        assert usage["STACK"] == usage["LOCAL"] == 0, usage
        resources[digest] = registers, shared, max_resident

    report = []
    for digest, (registers, shared, max_resident) in resources.items():
        names = ",".join(groups[digest])
        report.append(f"B200 {names} cubin={digest} regs/thread={registers} smem={shared}B "
                      f"stack/local=0 maxCTA/SM={max_resident}")
    return report


def trace_workload(workload, scratch):
    name = workload["_wl_name"]
    spec = workload["workload"]
    batch = spec["axes"]["batch_size"]
    _, expected_grid = geometry(batch)
    torch.manual_seed(card.SOL_SEED)
    args = card.gen_inputs(workload, "cuda") + card.allocate_outputs(workload, "cuda")
    pool = card._Shifted(args, 2, card.SOL_SEED)
    pool.next()
    warmed_args = pool.next()
    expected_strides = [(512, 1), (1,), (512, 1)]
    expected_shapes = [(batch, 512), (512,), (batch, 512)]
    for tensors in (args, warmed_args):
        assert [tuple(t.shape) for t in tensors] == expected_shapes
        assert [t.stride() for t in tensors] == expected_strides
        assert all(t.dtype == torch.bfloat16 for t in tensors)
        mods = tuple(t.data_ptr() % card.SOL_POOL_ALIGNMENT for t in tensors)
        assert mods == (0, 0, 0), mods

    torch.cuda.synchronize()
    print(f"{name} rows={batch} first entry", flush=True)
    kernel.run(*args)
    torch.cuda.synchronize()
    print(f"{name} first entry synced, tracing warm entry", flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        kernel.run(*warmed_args)
        torch.cuda.synchronize()
    trace = scratch / "launch.json"
    prof.export_chrome_trace(str(trace))
    kernels = [e for e in json.loads(trace.read_text())["traceEvents"] if e.get("cat") == "kernel"]
    geometry_observed = [(e["name"], e["args"]["grid"], e["args"]["block"]) for e in kernels]
    assert len(kernels) == 1, geometry_observed
    symbol, grid, block = geometry_observed[0]
    assert "_rmsnorm" in symbol and grid == [expected_grid, 1, 1] and block == [128, 1, 1], (
        geometry_observed, expected_grid)
    return f"{name}:{grid[0]}x{block[0]}"


def main():
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_SHA
    workloads = card.workload_views(card.load_problem())
    workloads.sort(key=lambda w: w["workload"]["uuid"] != FAILED_UUID)
    assert workloads[0]["workload"]["uuid"] == FAILED_UUID

    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as tmp:
        scratch = Path(tmp)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        tempfile.tempdir = tmp
        compile_report = compile_target(workloads, scratch)
        if sys.argv[1:] == ["--compile-only"]:
            print(*compile_report, sep="\n")
            return
        cap = torch.cuda.get_device_capability()
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines()[0].strip()
        environment = (f"Local CC={cap} {torch.cuda.get_device_name()} Triton={triton.__version__} "
                       f"Torch={torch.__version__} CUDA={torch.version.cuda} driver={driver}")
        print(environment, flush=True)
        launch_report = [trace_workload(workload, scratch) for workload in workloads]
        print(*compile_report, environment, sep="\n")
        print("First entries synchronized, wl3 JIT cold. One traced warm launch each: "
              + " ".join(launch_report))
        print("BF16 strides x/w/y=(512,1)/(1,)/(512,1), first and shifted pointer mod 256=0")
        print(f"Seed 106855 sha256={SEED_SHA}")
        print(f"Official 107618 SOL=0.421557 coverage=7/8 {FAILED_UUID} rows=18 RUNTIME_ERROR. "
              f"Trial sha256={FAILED_SHA} unavailable in prior. Official failure unresolved.")
        print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
