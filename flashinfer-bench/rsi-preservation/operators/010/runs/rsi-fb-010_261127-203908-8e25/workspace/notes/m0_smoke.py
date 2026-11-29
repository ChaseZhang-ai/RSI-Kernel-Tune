"""Certify M0 launch dispatch and resource use without comparing outputs."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def expected_launch(m, workers, strided):
    if strided or m == 8192:
        return "_strided_gemm", ((m + 31) // 32, 96), (32, 64, 64), {"num_warps": 4, "num_stages": 3}
    if m == 1:
        return "_gemv", (1536,), (4,), {"num_warps": 8}
    if m <= 64:
        tm = 16 if m <= 16 else (32 if m <= 32 else 64)
        tn, tk, stages, swap, acc_slots = 64, 256, 3, True, 1
    elif m <= 128:
        tm, tn, tk, stages, swap, acc_slots = 128, 64, 128, 4, True, 1
    elif m <= 192:
        tm, tn, tk, stages, swap, acc_slots = 64, 128, 128, 4, False, 2
    elif 2049 <= m <= 2560:
        tm, tn, tk, stages, swap, acc_slots = 128, 256, 64, 3, False, 2
    else:
        tm, tn, tk, stages, swap, acc_slots = 128, 128, 128, 3, False, 2
    grid = min(workers, ((m + tm - 1) // tm) * (6144 // tn))
    return "_matmul", (grid,), (tm, tn, tk, stages, grid, swap, acc_slots), {"num_warps": 4}


def capture_launch(symbol, launches):
    launch = getattr(kernel, symbol).run

    def record(*args, grid, warmup, **kwargs):
        assert not warmup
        compiled = launch(*args, grid=grid, warmup=warmup, **kwargs)
        launches.append((compiled, tuple(grid), args, kwargs))
        return compiled

    return record


def allocate(m, strided):
    def tensor(rows, cols, init):
        storage = init((rows, cols + int(strided)), device="cuda", dtype=torch.float16)
        return storage[:, 1:] if strided else storage

    return tensor(m, 4096, torch.randn), tensor(6144, 4096, torch.randn), tensor(m, 6144, torch.empty)


def verify_launch(name, m, strided, workers, launches):
    expected_symbol, expected_grid, constexprs, options = expected_launch(m, workers, strided)
    print(f"START {name} M={m} expect={expected_symbol}{expected_grid}", flush=True)
    a, b, c = allocate(m, strided)
    launches.clear()
    kernel.run(a, b, c)
    torch.cuda.synchronize()
    assert len(launches) == 1, (name, len(launches))
    compiled, grid, args, actual_options = launches.pop()
    assert compiled.name == expected_symbol and grid == expected_grid, (name, compiled.name, grid)
    assert args[-len(constexprs):] == constexprs and actual_options == options, (name, args[3:], actual_options)
    if expected_symbol == "_matmul":
        assert args[2].base is c
    else:
        assert args[2] is c
        if expected_symbol == "_strided_gemm":
            assert args[3:10] == (m, *a.stride(), *b.stride(), *c.stride())
    print(f"FACT {name} M={m} {compiled.name}{grid} {compiled.hash[:10]} synchronized", flush=True)
    return compiled, options


def cubin_resources(compiled, cuobjdump):
    if cuobjdump is None:
        return None, None
    cubin = next(path for name, path in compiled.metadata_group.items() if name.endswith(".cubin"))
    usage = subprocess.check_output([cuobjdump, "-res-usage", cubin], text=True)
    for index, line in enumerate(usage.splitlines()):
        if line.strip() == f"Function {compiled.name}:":
            values = dict(re.findall(r"(\w+):(\d+)", usage.splitlines()[index + 1]))
            return int(values["REG"]), int(values["SHARED"])
    raise AssertionError(f"Missing resource usage for {compiled.name}: {usage}")


def verify_resources(compiled, regs, static_shared):
    md = compiled.metadata
    warps = md.num_warps
    threads = warps * md.target.warp_size
    dynamic_shared = md.shared
    total_shared = dynamic_shared + (static_shared or 0)
    tmem = md.tmem_size or 0
    assert md.num_ctas == 1 and 1 <= threads <= 1024
    assert (static_shared or 0) <= 48 * 1024 and total_shared <= 227 * 1024
    assert 0 <= tmem <= 512 and not md.global_scratch_size

    resident_limits = [32, 64 // warps, 2048 // threads]
    if total_shared:
        shared_allocation = ((total_shared + 255) // 256) * 256
        resident_limits.append((228 * 1024) // shared_allocation)
    if tmem:
        tmem_allocation = max(32, triton.next_power_of_2(tmem))
        resident_limits.append(512 // tmem_allocation)
    if regs:
        assert 0 < regs <= 255
        register_allocation = ((regs + 7) // 8) * 8 * threads
        resident_limits.append(65_536 // register_allocation)
    resident_bound = min(resident_limits)
    assert resident_bound > 0
    return (f"threads={threads} regs={regs} shared={dynamic_shared}+{static_shared} "
            f"tmem={tmem} ctas_per_sm<={resident_bound}")


def verify_compiled(compiled, options, cuobjdump):
    graded_target = GPUTarget("cuda", 100, 32)
    graded = triton.compile(compiled.src, target=graded_target, options=options)
    assert graded.metadata.target == graded_target and graded.name == compiled.name
    graded_regs, graded_shared = cubin_resources(graded, cuobjdump)
    local = verify_resources(compiled, compiled.n_regs, cubin_resources(compiled, cuobjdump)[1])
    b200 = verify_resources(graded, graded_regs, graded_shared)
    print(f"FACT {compiled.name}/{compiled.hash[:10]} local {local} B200 {b200}", flush=True)


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    workers = min(torch.cuda.get_device_properties(0).multi_processor_count,
                  max(1, int(os.environ["FK_TARGET_SMS"])))
    card = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    cases = [(w["name"], w["workload"]["axes"]["M"], False) for w in card["group"]]
    cases.append(("strided", 16, True))
    print(f"FACT kernel_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()} workers={workers}")
    launches = []
    specializations = {}
    with ExitStack() as stack:
        for symbol in ("_strided_gemm", "_gemv", "_matmul"):
            stack.enter_context(patch.object(getattr(kernel, symbol), "run", capture_launch(symbol, launches)))
        for name, m, strided in cases:
            compiled, options = verify_launch(name, m, strided, workers, launches)
            specializations.setdefault(compiled.hash, (compiled, options))
    cuobjdump = shutil.which("cuobjdump")
    for compiled, options in specializations.values():
        verify_compiled(compiled, options, cuobjdump)
    print(f"FACT synchronized={len(cases) - 1} official+1 strided, specializations={len(specializations)}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        with TemporaryDirectory(prefix="m0-cache-", dir=ROOT / "notes") as cache:
            os.environ["TRITON_CACHE_DIR"] = cache
            main()
    except AssertionError:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
