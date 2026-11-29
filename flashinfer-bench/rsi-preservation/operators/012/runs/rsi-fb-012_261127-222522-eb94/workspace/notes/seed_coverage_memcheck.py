"""Check device memory access for the three untimed workloads from trial 106717."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = ("wl10", "wl13", "wl19")
SANITIZER_ERROR = 91


def launch_seed():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    problem = ROOT / "eval" / "leaderboard" / "problem.json"
    workloads = {
        row["name"]: row["workload"]
        for row in json.loads(problem.read_text())["group"]
    }
    for name in WORKLOADS:
        workload = workloads[name]
        axes, inputs = workload["axes"], workload["inputs"]
        pages = load_file(str(problem.parent / inputs["kv_indices"]["path"]))
        args = {"device": "cuda", "dtype": torch.bfloat16}
        q = torch.zeros((axes["batch_size"], 32, 128), **args)
        k = torch.zeros((axes["num_pages"], 1, 4, 128), **args)
        v = torch.zeros_like(k)
        output = torch.empty_like(q)
        lse = torch.empty(q.shape[:2], device=q.device, dtype=torch.float32)
        indptr = pages["kv_indptr"].cuda()
        indices = pages["kv_indices"].cuda()

        print(f"Launching {name}", flush=True)
        run(q, k, v, indptr, indices, inputs["sm_scale"]["value"], output, lse)
        torch.cuda.synchronize()
        print(f"Completed {name}", flush=True)


def run_memcheck():
    env = os.environ.copy()
    env["FK_TARGET_SMS"] = "148"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / ".seed-coverage-triton-cache")
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck",
            "--error-exitcode", str(SANITIZER_ERROR),
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    log = result.stdout
    summary = re.search(r"(?m)^=+ ERROR SUMMARY: (\d+) errors?.*$", log)
    if (result.returncode == 0 and summary and int(summary[1]) == 0
            and all(f"Completed {name}" in log for name in WORKLOADS)):
        print("PROBE PASS max_diff=n/a")
        return

    attempted = [line for line in log.splitlines() if line.startswith("Launching ")]
    if attempted:
        print(attempted[-1])
    first_fault = re.search(r"(?m)^=+ Invalid (?:__global__|__shared__)[^\n]*", log)
    if first_fault:
        end = re.search(r"(?m)^=+[ \t]*$", log[first_fault.end():])
        stop = first_fault.end() + end.start() if end else len(log)
        print(log[first_fault.start():stop].rstrip())
    else:
        print("\n".join(log.splitlines()[-20:]))
    if summary and first_fault:
        print(summary[0])
    if (result.returncode == SANITIZER_ERROR or (summary and int(summary[1]) > 0)
            or (attempted and "RuntimeError: CUDA error:" in log)):
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit("Memcheck did not complete the workload launches")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_seed()
    else:
        run_memcheck()
