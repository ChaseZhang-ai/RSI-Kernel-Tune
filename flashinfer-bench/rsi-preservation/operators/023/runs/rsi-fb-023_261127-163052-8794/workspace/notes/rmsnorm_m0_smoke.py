"""Smoke-test the RMSNorm paths and record paired launches for the card."""

import csv
import hashlib
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (ROOT / "prior/submission.py", ROOT / "kernel.py")
METRICS = (
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)
# Seed and candidate kernel names, grid sizes, and block sizes.
EXPECTED = {
    "wl0": ("rmsnorm_split", "_split_row", 14, 14, 96, 96),
    "wl1": ("rmsnorm_split_pdl", "_split_row", 2, 2, 96, 96),
    "wl2": ("rmsnorm_single_pdl", "_full_row", 32, 32, 192, 192),
    "wl3": ("rmsnorm_split", "_split_row", 36, 36, 96, 96),
    "wl4": ("rmsnorm_pair", "_full_row", 270, 539, 384, 192),
    "wl5": ("_exact_rows", "_exact_rows", 7261, 7261, 64, 64),
    "wl6": ("_exact_rows", "_exact_rows", 5975, 5975, 64, 64),
    "wl7": ("rmsnorm_split", "_split_row", 128, 128, 96, 96),
}


def launch_card():
    import torch

    sys.path.insert(0, str(ROOT / "eval"))
    from leaderboard import allocate_outputs, gen_inputs, load_entry, load_problem, workload_views

    torch.manual_seed(200)
    entries = [load_entry(source, "run") for source in SOURCES]
    cases = []
    for workload in workload_views(load_problem()):
        name = workload["_wl_name"]
        x, w = gen_inputs(workload, "cuda")
        (out,) = allocate_outputs(workload, "cuda")
        cases.append((name, (x, w, out)))
        for label, entry in zip(("seed", "candidate"), entries):
            print(f"Smoke {name} {label} B={x.shape[0]}", flush=True)
            entry(x, w, out)
            torch.cuda.synchronize()
        if name == "wl4":
            print("Smoke wl4 candidate strided", flush=True)
            strided_x = x.T.contiguous().T
            strided_out = torch.empty(out.T.shape, dtype=out.dtype, device=out.device).T
            entries[1](strided_x, w, strided_out)
            torch.cuda.synchronize()
    assert [name for name, _ in cases] == list(EXPECTED)

    torch.cuda.profiler.start()
    try:
        for _, args in cases:
            for entry in entries:
                entry(*args)
                torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def read_launches(stdout):
    launches = defaultdict(dict)
    header = None
    for row in csv.reader(stdout.splitlines()):
        if {"ID", "Kernel Name", "Metric Name", "Metric Value"} <= set(row):
            header = row
        elif header and len(row) == len(header) and row[header.index("ID")].isdigit():
            fields = dict(zip(header, row))
            launch = launches[int(fields["ID"])]
            launch.update((key, fields[key]) for key in ("Kernel Name", "Grid Size", "Block Size"))
            launch[fields["Metric Name"]] = fields["Metric Value"]
    return [launches[key] for key in sorted(launches)]


def footprint(launch, side, expected):
    kernel = launch["Kernel Name"].split("(")[0].strip()
    grid, block = (
        tuple(int(dim.replace(",", "")) for dim in re.findall(r"\d+(?:,\d{3})*", launch[key]))
        for key in ("Grid Size", "Block Size")
    )
    regs, static, dynamic, spill_load, spill_store = (
        int(float(launch[metric].replace(",", ""))) for metric in METRICS
    )
    assert (kernel, grid, block) == (
        expected[side], (expected[side + 2], 1, 1), (expected[side + 4], 1, 1),
    ), launch
    assert 0 < regs <= 255 and block[0] <= 1024, launch
    assert regs * block[0] <= 65536 and static + dynamic <= 227 * 1024, launch
    return f"{kernel} {grid[0]}x{block[0]} r{regs} s{static}+{dynamic} L{spill_load}/S{spill_store}"


def main():
    cmd = [
        "ncu", "--csv", "--print-units", "base", "--profile-from-start", "off",
        "--clock-control", "none", "--print-metric-name", "name", "--metrics", ",".join(METRICS),
        sys.executable, "-B", str(Path(__file__).resolve()), "--launch-card",
    ]
    result = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    launches = read_launches(result.stdout)
    if not launches:
        raise RuntimeError(f"NCU captured no launches\n{result.stdout}")
    for source in SOURCES:
        print(f"{source.relative_to(ROOT)} sha256={hashlib.sha256(source.read_bytes()).hexdigest()}")
    print("r=registers/thread s=static+dynamic shared bytes L/S=local load/store sectors")
    try:
        assert len(launches) == 2 * len(EXPECTED), f"observed {len(launches)} launches"
        for i, (name, expected) in enumerate(EXPECTED.items()):
            seed = footprint(launches[2 * i], 0, expected)
            candidate = footprint(launches[2 * i + 1], 1, expected)
            print(f"{name} seed {seed} | candidate {candidate}")
    except (AssertionError, KeyError, ValueError) as error:
        print(error)
        print("PROBE FAIL max_diff=n/a")
        return
    print("Smoke synchronized both entry points across wl0-wl7 and the candidate strided route at wl4")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch-card"]:
        launch_card()
    else:
        main()
