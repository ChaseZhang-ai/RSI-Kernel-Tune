"""Check the seed's staged GEMM launch at the B200 107430 failing shape."""

import os
from pathlib import Path
import re
import subprocess
import sys


SCRIPT = Path(__file__).resolve()
WORKSPACE = SCRIPT.parent.parent
COMPLETED = "Staged GEMM launch synchronized"


def launch():
    sys.path.insert(0, str(WORKSPACE))
    import torch
    from kernel import run

    # Workload 63929760-1e74-4c64-8016-4d8e1223f97a has a 67-row final tile.
    a = torch.empty((14915, 2048), dtype=torch.float16, device="cuda")
    b = torch.empty((128, 2048), dtype=torch.float16, device="cuda")
    c = torch.empty((14915, 128), dtype=torch.float16, device="cuda")
    run(a, b, c)
    torch.cuda.synchronize()
    print(COMPLETED, flush=True)


def report(log, returncode):
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?\b.*$", log, re.MULTILINE)
    if summary and int(summary[1]):
        fault = re.search(
            r"^========= (?:Invalid\b|Misaligned\b|.*(?:Hardware exception|CUDA error)).*"
            r"(?:\n=========     .*)*",
            log,
            re.MULTILINE,
        )
        print(fault[0] if fault else log[:1500].rstrip())
        print(summary[0])
        print("PROBE FAIL max_diff=n/a")
        return 0
    if summary and returncode == 0 and COMPLETED in log:
        print(COMPLETED)
        print(summary[0])
        print("PROBE PASS max_diff=n/a")
        return 0
    print(log[-1700:].rstrip())
    return returncode or 1


def check():
    env = dict(os.environ)
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(WORKSPACE / "notes" / ".memcheck-triton-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "42",
         sys.executable, str(SCRIPT), "--launch"],
        cwd=WORKSPACE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return report(proc.stdout, proc.returncode)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        sys.exit(check())
