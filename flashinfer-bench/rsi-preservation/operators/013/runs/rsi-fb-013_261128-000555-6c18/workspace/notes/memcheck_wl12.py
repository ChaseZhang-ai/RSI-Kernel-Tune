"""Memcheck the smallest workload that reported a runtime error in B200 submission 107707."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = "7e5dca40-aa7a-4128-ba16-359c7218a5e7"


def launch():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    card_dir = ROOT / "eval" / "leaderboard"
    card = json.loads((card_dir / "problem.json").read_text())
    spec = next(item["workload"] for item in card["group"]
                if item["workload"]["uuid"] == WORKLOAD)
    inputs = spec["inputs"]
    axes = spec["axes"]
    index_path = card_dir / inputs["kv_indices"]["path"]
    index_tensors = load_file(str(index_path), device="cpu")
    indptr = index_tensors[inputs["kv_indptr"]["tensor_key"]].to("cuda")
    indices = index_tensors[inputs["kv_indices"]["tensor_key"]].to("cuda")
    q = torch.zeros((axes["batch_size"], 32, 128), device="cuda", dtype=torch.bfloat16)
    cache_shape = (axes["num_pages"], 1, 8, 128)
    key = torch.zeros(cache_shape, device="cuda", dtype=q.dtype)
    value = torch.zeros_like(key)
    output = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    run(q, key, value, indptr, indices, inputs["sm_scale"]["value"], output, lse)
    torch.cuda.synchronize()
    print("Candidate launch completed", flush=True)


def memcheck():
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        TRITON_DISABLE_LINE_INFO="0",
        TRITON_CACHE_DIR=str(ROOT / "notes" / ".memcheck_wl12_cache"),
    )
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    lines = result.stdout.splitlines()
    first_fault = next((i for i, line in enumerate(lines)
                        if re.match(r"^=+ (Invalid __|.*Hardware exception|Program hit)", line)), None)
    if first_fault is not None:
        for line in lines[first_fault:]:
            if not line.startswith("=") or not line.strip("= "):
                break
            print(line)
    summary = next((line for line in reversed(lines) if "ERROR SUMMARY:" in line), None)
    if summary is not None:
        print(summary)
    if result.returncode == 99:
        if first_fault is None:
            print("\n".join(lines[-20:]))
        print("PROBE FAIL max_diff=n/a")
    elif result.returncode == 0 and summary is not None and "Candidate launch completed" in lines:
        print("PROBE PASS max_diff=n/a")
    else:
        print("\n".join(lines[-20:]))


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
