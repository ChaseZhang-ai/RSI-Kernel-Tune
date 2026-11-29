"""Smoke and profile the fused RMSNorm entry on the card's workload shapes."""

import csv
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import torch
from torch.cuda import profiler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import _rmsnorm, run


# (batch size, expected rows per CTA)
WORKLOADS = ((7, 1), (1, 1), (32, 1), (18, 1), (539, 4), (14521, 8), (11949, 8), (64, 1))
LOCAL_METRICS = (
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)


def prepare():
    cache = _rmsnorm.device_caches[torch.cuda.current_device()][0]
    warmed = {}
    cases = []
    for batch, rows in WORKLOADS:
        x = torch.empty((batch, 512), device="cuda", dtype=torch.bfloat16)
        weight = torch.empty((512,), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(x)
        args = (x, weight, output)
        cache.clear()
        run(*args)
        torch.cuda.synchronize()
        (binary,) = cache.values()
        warmed.update(cache)
        cases.append((args, (batch + rows - 1) // rows, binary))
    cache.update(warmed)
    return cases


def trace(cases):
    from cupti import cupti

    kernels = cupti.ActivityKind.CONCURRENT_KERNEL
    kinds = (kernels, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET)
    records = []

    def complete(activities):
        for activity in activities:
            if activity.kind == kernels:
                records.append((
                    activity.name,
                    (activity.grid_x, activity.grid_y, activity.grid_z),
                    (activity.block_x, activity.block_y, activity.block_z),
                    activity.registers_per_thread,
                    activity.dynamic_shared_memory,
                    activity.static_shared_memory,
                ))
            elif activity.kind in kinds:
                records.append((str(activity.kind),))

    for kind in kinds:
        cupti.activity_enable(kind)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
    try:
        for idx, (args, grid, binary) in enumerate(cases):
            records.clear()
            run(*args)
            torch.cuda.synchronize()
            cupti.activity_flush_all(0)
            expected = (binary.name, (grid, 1, 1), (128, 1, 1), binary.n_regs,
                        binary.metadata.shared)
            if len(records) != 1 or records[0][:5] != expected:
                raise ValueError(f"wl{idx}: expected {expected}, captured {records}")
            if records[0][4] + records[0][5] > 48 * 1024:
                raise ValueError(f"wl{idx}: shared memory exceeds the budget")
    finally:
        for kind in kinds:
            cupti.activity_disable(kind)
        cupti.finalize()


def binary_digest(binary):
    return hashlib.sha256(binary.asm["cubin"]).hexdigest()


def report_binaries(cases, scratch):
    print("CUPTI grids (1 kernel, 128 threads, 0 copies/clears each):",
          ",".join(str(grid) for _, grid, _ in cases))
    checked = set()
    for idx, (_, _, binary) in enumerate(cases):
        meta = binary.metadata
        if not (0 < binary.n_regs <= 255 and 0 <= meta.shared <= 48 * 1024
                and meta.num_ctas == 1 and meta.num_warps == 4 and meta.tmem_size == 0
                and meta.global_scratch_size == 0 and binary.n_spills == 0):
            raise ValueError(f"wl{idx}: unexpected resources {meta}, "
                             f"registers={binary.n_regs} spills={binary.n_spills}")
        digest = binary_digest(binary)
        if digest in checked:
            continue
        checked.add(digest)
        cubin = scratch / "loaded.cubin"
        cubin.write_bytes(binary.asm["cubin"])
        sass = subprocess.check_output(["nvdisasm", "-lrm", "wide", str(cubin)], text=True)
        instructions = re.findall(r"^ *(/\*[0-9a-f]+\*/[^;\n]+;)", sass, re.MULTILINE)
        if not instructions:
            raise ValueError(f"wl{idx}: disassembly contained no instructions")
        if any(re.search(r"\b(?:LDL|STL)\b", line) for line in instructions):
            raise ValueError(f"wl{idx}: disassembly contains local memory instructions")
        # Compile-only GB300 fingerprints for rows=1,4,8 on Triton 3.6.0:
        # 84a2ef53965be2ed, fe8224a0b030d453, b79806291b4917e2.
        normalized = hashlib.sha256(("\n".join(instructions) + "\n").encode()).hexdigest()
        print(f"wl{idx}: SASS={normalized[:16]} registers={binary.n_regs} "
              f"dynamic_shared={meta.shared} local_spills={binary.n_spills}")


def ncu_child():
    cases = prepare()
    for idx, (_, _, binary) in enumerate(cases):
        print(f"LOADED wl{idx} {binary_digest(binary)}", flush=True)
    profiler.start()
    try:
        for args, _, _ in cases:
            run(*args)
            torch.cuda.synchronize()
    finally:
        profiler.stop()


def report_spills(cases):
    if shutil.which("ncu") is None:
        print("NCU unavailable")
        return
    result = subprocess.run(
        ["ncu", "--csv", "--profile-from-start", "off", "--kernel-name", "regex:^_rmsnorm$",
         "--metrics", ",".join(LOCAL_METRICS), sys.executable, __file__, "--ncu-child"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180,
    )
    loaded = dict(re.findall(r"LOADED (wl\d+) ([a-f0-9]{64})", result.stdout))
    expected = {f"wl{idx}": binary_digest(binary) for idx, (_, _, binary) in enumerate(cases)}
    csv_lines = [line for line in result.stdout.splitlines() if line.startswith('"')]
    data = {}
    for row in csv.DictReader(io.StringIO("\n".join(csv_lines))):
        metric = row.get("Metric Name")
        if metric in LOCAL_METRICS:
            launch = int(row["ID"])
            data.setdefault(launch, {})[metric] = float(row["Metric Value"].replace(",", ""))
    if result.returncode or loaded != expected or len(data) != len(cases):
        raise ValueError(f"NCU did not match all loaded launches: {result.stdout[-1200:]}")
    spill_sectors = [tuple(data[launch][metric] for metric in LOCAL_METRICS)
                     for launch in sorted(data)]
    print("NCU local load/store sectors by workload:", spill_sectors)
    if any(pair != (0, 0) for pair in spill_sectors):
        raise ValueError("NCU reported local memory traffic")


def main():
    with tempfile.TemporaryDirectory(prefix="m0-smoke-", dir=ROOT) as work:
        scratch = Path(work)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        cases = prepare()
        trace(cases)
        report_binaries(cases, scratch)
        report_spills(cases)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    if "--ncu-child" in sys.argv:
        ncu_child()
    else:
        try:
            main()
        except ValueError as error:
            print(error)
            print("PROBE FAIL max_diff=n/a")
