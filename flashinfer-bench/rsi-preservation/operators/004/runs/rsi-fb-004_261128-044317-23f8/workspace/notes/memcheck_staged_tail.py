"""Check the seed's staged launch at the failing FP16 GEMM shape.

B200 submission 107430 timed 24 of 25 workloads (SOL 0.625525).
Workload 63929760-1e74-4c64-8016-4d8e1223f97a reported RUNTIME_ERROR
with no detail. Its 14,915 rows leave 67 valid rows in the final tile.
"""

import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETE = "Staged GEMM synchronized"


def launch():
    import torch

    sys.path.insert(0, str(ROOT))
    from kernel import run

    m, n, k = 14915, 128, 2048
    options = {"device": "cuda", "dtype": torch.float16}
    a = torch.empty((m, k), **options)
    b = torch.empty((n, k), **options)
    c = torch.empty((m, n), **options)
    run(a, b, c)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def memcheck():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["TRITON_CACHE_DIR"] = str(ROOT / "__pycache__" / "memcheck_staged_tail")
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--print-limit", "1",
         "--target-processes", "application-only", "--check-exit-code", "no",
         "--error-exitcode", "17", sys.executable, "-B", str(Path(__file__).resolve()),
         "--launch"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    summary = re.search(r"ERROR SUMMARY: (\d+) errors?", result.stdout)
    if summary and int(summary[1]):
        print("PROBE FAIL max_diff=n/a")
        return 1
    if summary and not result.returncode and LAUNCH_COMPLETE in result.stdout.splitlines():
        print("PROBE PASS max_diff=n/a")
        return 0
    return 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        raise SystemExit(memcheck())
