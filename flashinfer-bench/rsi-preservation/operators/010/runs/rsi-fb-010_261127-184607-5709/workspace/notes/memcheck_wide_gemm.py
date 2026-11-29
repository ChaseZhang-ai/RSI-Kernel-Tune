"""Run the seed's M=8192 GEMM once under CUDA memcheck."""

import os
from pathlib import Path
import subprocess
import sys


WORKSPACE = Path(__file__).resolve().parents[1]


def launch():
    import torch

    sys.path.insert(0, str(WORKSPACE))
    from kernel import run

    a = torch.zeros((8192, 4096), dtype=torch.float16, device="cuda")
    b = torch.zeros((6144, 4096), dtype=torch.float16, device="cuda")
    c = torch.empty((8192, 6144), dtype=torch.float16, device="cuda")
    run(a, b, c)
    torch.cuda.synchronize()
    print("Wide GEMM synchronized", flush=True)


def memcheck():
    cache = WORKSPACE / "__pycache__" / "triton-memcheck"
    env = dict(os.environ, TRITON_CACHE_DIR=str(cache), TRITON_DISABLE_LINE_INFO="0")
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
         sys.executable, __file__, "--launch"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    lines = result.stdout.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("=========") and ("Invalid " in line or "CUDA_ERROR" in line):
            for fault in lines[i:]:
                if not fault.startswith("=========") or fault.strip() == "=========":
                    break
                print(fault)
            break
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    for summary in summaries:
        print(summary)
    if "Wide GEMM synchronized" in lines:
        print("Wide GEMM synchronized")
    else:
        for line in [line for line in lines if not line.startswith("=========")][-12:]:
            print(line)

    if result.returncode == 0 and "Wide GEMM synchronized" in lines and any(
        "ERROR SUMMARY: 0 errors" in summary for summary in summaries
    ):
        print("PROBE PASS max_diff=n/a")
    elif result.returncode == 99 or "CUDA_ERROR" in result.stdout or "illegal memory access" in result.stdout:
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if "--launch" in sys.argv:
        launch()
    else:
        memcheck()
