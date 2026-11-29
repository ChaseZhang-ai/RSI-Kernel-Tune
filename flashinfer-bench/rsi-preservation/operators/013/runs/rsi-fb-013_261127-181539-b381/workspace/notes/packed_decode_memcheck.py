"""Check both seed launches on the smallest workload with an official runtime error."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CHILD_COMPLETED = "Packed decode launches synchronized."


def launch():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    data = ROOT / "eval" / "leaderboard"
    card = json.loads((data / "problem.json").read_text())
    workload = next(row["workload"] for row in card["group"] if row["name"] == "wl30")
    batch = workload["axes"]["batch_size"]
    pages = workload["axes"]["num_pages"]
    csr_path = data / workload["inputs"]["kv_indptr"]["path"]
    csr = load_file(str(csr_path))
    q = torch.full((batch, 32, 128), 0.5, dtype=torch.bfloat16).cuda()
    k = torch.full((pages, 1, 8, 128), 0.25, dtype=torch.bfloat16).cuda()
    v = torch.full_like(k, 1.0)
    indptr = csr["kv_indptr"].cuda()
    indices = csr["kv_indices"].cuda()
    output = torch.empty_like(q)
    lse = torch.empty((batch, 32), dtype=torch.float32, device=q.device)
    torch.cuda.synchronize()
    run(q, k, v, indptr, indices, workload["inputs"]["sm_scale"]["value"], output, lse)
    torch.cuda.synchronize()
    print(CHILD_COMPLETED, flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / ".exec" / "packed-decode-memcheck-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            "--kernel-name", "kernel_substring=_chunked",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    log = result.stdout
    first_fault = re.search(
        r"^========= Invalid .*$(?:\n========= (?!ERROR SUMMARY:).+$)*",
        log, re.MULTILINE,
    )
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?.*$", log, re.MULTILINE)
    clean_run = (
        result.returncode == 0
        and summary is not None
        and summary[1] == "0"
        and first_fault is None
        and CHILD_COMPLETED in log
    )
    if first_fault:
        print(first_fault.group())
        if summary:
            print(summary.group())
    elif clean_run:
        print(summary.group())
    else:
        print(log[:2000] + "\n[...]\n" + log[-6000:] if len(log) > 8000 else log)

    if clean_run:
        print("PROBE PASS max_diff=n/a")
    elif first_fault or (summary and summary[1] != "0"):
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
