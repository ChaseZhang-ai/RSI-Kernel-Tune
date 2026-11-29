"""Qualify the priority launches after changing the staged grid bound."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card
import torch
import triton
from triton.backends.compiler import GPUTarget


PRIORITY = ("wl18", "wl23", "wl22", "wl8", "wl21", "wl19", "wl7")


def check_resources(compiled, directory):
    metadata = compiled.metadata
    arch = metadata.target.arch
    cubin = Path(directory) / f"staged-{arch}.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    report = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(cubin)],
        check=True, capture_output=True, text=True,
    ).stdout
    resources, = re.findall(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", report)
    registers, stack, static, local = map(int, resources)
    warps = metadata.num_warps
    threads = warps * 32
    shared = static + metadata.shared
    registers_per_cta = triton.cdiv(registers * 32, 256) * 256 * warps
    tmem = metadata.tmem_size
    print(f"CC={arch} threads={threads} registers={registers} static={static} "
          f"dynamic={metadata.shared} stack={stack} local={local} tmem_columns={tmem}")
    return (warps == 8 and shared <= 227 * 1024 and 2 * shared > 228 * 1024
            and registers <= 255 and registers_per_cta <= 65536 and 0 < tmem <= 512
            and stack == local == 0 and metadata.num_ctas == 1)


def check_view(view, device, stream, sm_count, checked, directory):
    name = view["_wl_name"]
    m = view["workload"]["axes"]["M"]
    preset = (64, 128, 4) if name == "wl23" else (128, 64, 6)
    bm, bk, stages = preset
    completed = 0
    launches = []
    compiled = None
    native_compile = kernel._compile
    staged_run = kernel._staged.run

    def check_native_compile(capability):
        dispatch = native_compile(capability)

        def call(a, b, c, rows, launch_stream, variant):
            launches.append(("native", rows, launch_stream, variant))
            return dispatch(a, b, c, rows, launch_stream, variant)

        return call

    def check_staged_run(desc_a, desc_b, c, rows, depth, **kwargs):
        nonlocal compiled
        launch_stream = triton.runtime.driver.active.get_current_stream(device.index)
        launches.append(("staged", rows, launch_stream, tuple(desc_a.block_shape),
                         tuple(desc_b.block_shape), depth, kwargs["grid"]))
        compiled = staged_run(desc_a, desc_b, c, rows, depth, **kwargs)
        return compiled

    def run(a, b, c):
        nonlocal completed
        kernel.run(a, b, c)
        torch.cuda.current_stream(a.device).synchronize()
        completed += 1

    with torch.cuda.stream(stream), patch.object(kernel, "_compile", check_native_compile), \
         patch.object(kernel._staged, "run", check_staged_run):
        verdict, _ = card.sol_correctness(view, run, True, device)

    if name == "wl18":
        expected = ("native", m, stream.cuda_stream, 27)
    else:
        expected = ("staged", m, stream.cuda_stream, (bm, bk), (128, bk), stages,
                    (min(triton.cdiv(m, bm), sm_count),))
    launch_pass = completed == card.SOL_ROUNDS and launches == [expected] * completed
    print(f"{name} M={m} launch={launches[-1] if launches else None} "
          f"sync={completed}/{card.SOL_ROUNDS} judge={verdict['status']}")
    if verdict.get("error"):
        print(verdict["error"])
    print(f"PROBE {'PASS' if launch_pass else 'FAIL'} max_diff=n/a")
    error = verdict["max_abs"] if verdict["checks"] else "n/a"
    print(f"PROBE {'PASS' if verdict['pass'] else 'FAIL'} max_diff={error}")

    if launch_pass and compiled is not None and compiled.hash not in checked:
        checked.add(compiled.hash)
        print(f"{name} staged-{bm} compiler_hash={compiled.hash}")
        graded = triton.compile(compiled.src, target=GPUTarget("cuda", 100, 32),
                                options={"num_warps": 4})
        on_job = check_resources(compiled, directory)
        for_board = check_resources(graded, directory)
        print(f"PROBE {'PASS' if on_job and for_board else 'FAIL'} max_diff=n/a")


def main():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"source_sha256={source_hash}", flush=True)
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    physical = torch.cuda.get_device_properties(device).multi_processor_count
    target = min(physical, int(os.environ.get("FK_TARGET_SMS") or 148))
    os.environ["FK_TARGET_SMS"] = str(target)
    print(f"CC={torch.cuda.get_device_capability(device)} physical={physical} target={target}")
    stream = torch.cuda.Stream(device=device)
    views = {view["_wl_name"]: view for view in card.workload_views(card.load_problem())}
    with tempfile.TemporaryDirectory(prefix=".launch-metadata-", dir=ROOT) as directory:
        checked = set()
        for name in PRIORITY:
            try:
                check_view(views[name], device, stream, target, checked, directory)
            except Exception:
                print(f"{name} launch qualification raised an exception")
                traceback.print_exc(file=sys.stdout)
                print("PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    main()
