"""Smoke the pinned RMSNorm seed and capture its wl0 launch footprint."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


SEED_SHA256 = "4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639"
EXPECTED_LAUNCH = {
    "launch__block_size": 96,
    "launch__grid_size": 14,
    "launch__shared_mem_per_block_static": 192,
    "launch__shared_mem_per_block_dynamic": 49152,
}


def make_tensors(rows, width, *, strided=False):
    options = {"device": "cuda", "dtype": torch.bfloat16}
    if strided:
        columns = slice(1, None, 2)
        return (
            torch.randn((rows, 2 * width), **options)[:, columns],
            torch.randn((2 * width,), **options)[columns],
            torch.empty((rows, 2 * width), **options)[:, columns],
        )
    return (
        torch.randn((rows, width), **options),
        torch.randn((width,), **options),
        torch.empty((rows, width), **options),
    )


def smoke_case(name, uuid, tensors):
    details = [
        (tuple(t.shape), t.stride(), str(t.dtype), t.storage_offset(), t.data_ptr() % 16)
        for t in tensors
    ]
    print(
        f"{name} {uuid} target={torch.cuda.get_device_capability()} "
        f"tensors(shape,stride,dtype,offset,ptr_mod_16)={details}",
        flush=True,
    )
    run(*tensors)
    torch.cuda.synchronize()
    print(f"{name} synchronized", flush=True)


def profile_wl0(rows, width):
    tensors = make_tensors(rows, width)
    run(*tensors)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    run(*tensors)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def check_launch():
    profiled = subprocess.run(
        [
            "ncu", "--csv", "--page", "raw", "--print-units", "base",
            "--profile-from-start", "off", "--metrics", ",".join(EXPECTED_LAUNCH),
            sys.executable, str(Path(__file__).resolve()), "--profile-wl0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(profiled.stdout, end="", flush=True)
    profiled.check_returncode()
    raw_csv = (line for line in profiled.stdout.splitlines() if line.startswith('"'))
    launches = [row for row in csv.DictReader(raw_csv) if row.get("ID", "").isdigit()]
    if len(launches) != 1 or "rmsnorm_split" not in launches[0]["Kernel Name"]:
        raise ValueError("Expected one rmsnorm_split kernel in the wl0 profile")
    footprint = {metric: int(float(launches[0][metric].replace(",", ""))) for metric in EXPECTED_LAUNCH}
    if footprint != EXPECTED_LAUNCH:
        raise ValueError(f"Unexpected wl0 launch footprint {footprint}")
    print(f"wl0 measured launch footprint {footprint}", flush=True)


def main():
    card = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    width = card["definition"]["axes"]["hidden_size"]["value"]
    first = card["group"][0]["workload"]
    if sys.argv[1:] == ["--profile-wl0"]:
        profile_wl0(first["axes"]["batch_size"], width)
        return

    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        raise ValueError(f"Unexpected kernel.py SHA256 {digest}")
    print(f"seed_sha256={digest} official_submission=106230 full_b200_sol=0.829062", flush=True)
    torch.manual_seed(23)
    for case in card["group"]:
        workload = case["workload"]
        tensors = make_tensors(workload["axes"]["batch_size"], width)
        smoke_case(case["name"], workload["uuid"], tensors)
    smoke_case("strided_fallback", "synthetic", make_tensors(7, width, strided=True))

    try:
        check_launch()
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as error:
        print(f"wl0 profile check failed: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
