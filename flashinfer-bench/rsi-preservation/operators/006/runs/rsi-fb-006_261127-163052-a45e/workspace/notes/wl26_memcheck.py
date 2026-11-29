"""Check the seed GEMM launch for the workload with an official runtime error."""

import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def launch():
    sys.path.insert(0, str(ROOT))
    import torch
    from kernel import run

    m = 11006
    a = torch.zeros((m, 4096), device="cuda", dtype=torch.float16)
    b = torch.zeros((2048, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((m, 2048), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()
    print("GEMM launch synchronized", flush=True)


def memcheck():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / ".triton-wl26-memcheck")
    proc = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = proc.stdout.splitlines()
    summary = next((line for line in reversed(lines) if "ERROR SUMMARY:" in line), None)
    if summary is None:
        print("\n".join(lines[-30:]))
        raise SystemExit(proc.returncode or 1)

    fault_pattern = re.compile(
        r"^=+\s+(?:Invalid|Misaligned|Program hit|Hardware exception)", re.I
    )
    first_fault = next((i for i, line in enumerate(lines) if fault_pattern.search(line)), None)
    if first_fault is not None:
        for line in lines[first_fault:]:
            if line.strip() == "=========" or line == summary:
                break
            print(line)
    elif proc.returncode:
        print("\n".join(line for line in lines[-20:] if line != summary))
    print(summary)
    if (proc.returncode == 0 and "GEMM launch synchronized" in lines
            and re.search(r"ERROR SUMMARY:\s+0 errors\b", summary)):
        print("PROBE PASS max_diff=n/a")
    elif first_fault is not None or proc.returncode == 86:
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(proc.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
