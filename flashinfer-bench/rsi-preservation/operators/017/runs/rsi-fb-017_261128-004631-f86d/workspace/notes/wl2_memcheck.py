"""Reproduce the launch for the sole runtime error in B200 submission 107655.

Submission 107655 reported 0.852834 SOL with 20 of 21 workloads timed.
Workload bad384fa-037d-474f-9a09-0e9f1bb8f43e uses the seed's 64-key
short path with 35 tokens and one request. Keep the partial final query tile.
"""

import os
from pathlib import Path
import re
import subprocess
import sys


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parent.parent


def launch():
    import torch

    sys.path.insert(0, str(ROOT))
    from kernel import run

    tokens = 35
    q = torch.zeros((tokens, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((tokens, 8, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    qo_indptr = torch.tensor([0, tokens], device="cuda", dtype=torch.int32)
    kv_indptr = qo_indptr.clone()
    output = torch.empty_like(q)
    lse = torch.empty((tokens, 32), device="cuda", dtype=torch.float32)
    run(q, k, v, qo_indptr, kv_indptr, 0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print("Workload launch synchronized", flush=True)


def memcheck():
    env = dict(
        os.environ,
        TRITON_DISABLE_LINE_INFO="0",
        TRITON_ALWAYS_COMPILE="1",
        TRITON_CACHE_DIR=str(ROOT / "notes" / ".wl2_triton_cache"),
        PYTORCH_NO_CUDA_MEMORY_CACHING="1",
    )
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            sys.executable, "-B", str(SCRIPT), "--launch",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = result.stdout.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^=+ (Invalid |Misaligned |Program hit )", line):
            for fault_line in lines[i:]:
                if not fault_line.strip("= "):
                    break
                print(fault_line)
            break
    summary = next(
        (line for line in reversed(lines) if "ERROR SUMMARY:" in line), ""
    )
    if summary:
        print(summary)
    errors = re.search(r"ERROR SUMMARY: (\d+) errors?", summary)
    if errors and int(errors[1]) > 0:
        print("PROBE FAIL max_diff=n/a")
    elif (result.returncode == 0 and errors and int(errors[1]) == 0
          and "Workload launch synchronized" in lines):
        print("PROBE PASS max_diff=n/a")
    else:
        print(result.stdout, end="")
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
