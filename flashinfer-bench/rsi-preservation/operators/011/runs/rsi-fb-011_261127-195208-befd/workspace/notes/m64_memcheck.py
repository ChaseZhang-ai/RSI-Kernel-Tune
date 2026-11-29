"""Run the seed's M=64 launch under CUDA memcheck."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from kernel import run

    a = torch.zeros((64, 4096), device="cuda", dtype=torch.float16)
    b = torch.zeros((28672, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((64, 28672), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()
    print("M=64 launch synchronized", flush=True)


def memcheck():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix="m64-memcheck-", dir=Path.cwd())
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = result.stdout.splitlines()
    summary = next((line for line in reversed(lines) if "ERROR SUMMARY:" in line), "")
    for start, line in enumerate(lines):
        if re.search(r"Invalid (?:__global__|__shared__)", line):
            end = start + 1
            while end < len(lines) and lines[end].strip() != "=========" and end < start + 24:
                end += 1
            print("\n".join(lines[start:end] + ([summary] if summary else [])))
            break
    else:
        print("\n".join(lines[-35:]))
    passed = (
        result.returncode == 0
        and "M=64 launch synchronized" in lines
        and "ERROR SUMMARY: 0 errors" in summary
    )
    if passed:
        print("PROBE PASS max_diff=n/a")
    elif re.search(r"ERROR SUMMARY: [1-9]\d* errors?", summary):
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
