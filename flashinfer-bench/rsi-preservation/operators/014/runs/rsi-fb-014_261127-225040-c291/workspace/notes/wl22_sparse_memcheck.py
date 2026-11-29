"""Memcheck the seed's sparse dispatch for the failing B200 workload."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD_UUID = "80999dca-1e0e-419d-bc3e-57f1ad13515a"
LAUNCH_COMPLETE = "Sparse kernel launch synchronized"


def launch():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import _sparse

    card = ROOT / "eval" / "leaderboard"
    problem = json.loads((card / "problem.json").read_text())
    workload = next(
        entry["workload"] for entry in problem["group"]
        if entry["workload"]["uuid"] == WORKLOAD_UUID
    )
    axes = workload["axes"]
    inputs = workload["inputs"]
    ptrs = load_file(card / inputs["qo_indptr"]["path"])
    qo, ko, indices = (
        ptrs[inputs[name]["tensor_key"]].to("cuda")
        for name in ("qo_indptr", "kv_indptr", "kv_indices")
    )
    total = axes["total_q"]
    keys = axes["num_kv_indices"]
    batch = axes["len_indptr"] - 1
    q = torch.empty((total, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.empty((axes["num_pages"], 1, 4, 128), device="cuda", dtype=q.dtype)
    v = torch.empty_like(k)
    out = torch.empty_like(q)
    lse = torch.empty((total, 32), device="cuda", dtype=torch.float32)

    # Every compute CTA and the first clearing CTA, with the original tensor
    # extents, page IDs, strides, and launch specialization.
    _sparse[(keys * 4 + 1,)](
        q, k, v, qo, ko, indices, out, lse, inputs["sm_scale"]["value"],
        total, batch, keys, 8, 32, batch, num_warps=4, num_stages=1,
    )
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / ".wl22-memcheck-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    report = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            "python3", str(Path(__file__).resolve()), "--launch",
        ],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    first_fault = re.search(
        r"^========= Invalid .*?(?=^=========\s*$|^========= ERROR SUMMARY|\Z)",
        report.stdout, re.MULTILINE | re.DOTALL,
    )
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?.*$", report.stdout, re.MULTILINE)
    if first_fault:
        print(first_fault.group().rstrip())
    if summary:
        print(summary.group())
    if summary and int(summary.group(1)):
        print("PROBE FAIL max_diff=n/a")
    elif summary and report.returncode == 0 and LAUNCH_COMPLETE in report.stdout:
        print("PROBE PASS max_diff=n/a")
    else:
        print(report.stdout[-3500:])
        raise SystemExit(report.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
