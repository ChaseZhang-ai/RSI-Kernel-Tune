"""Check the seed's M=32 launch with CUDA memcheck."""

import os
import re
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SYNCED = "M=32 kernel synchronized"


def launch():
    sys.path.insert(0, str(ROOT))
    import torch

    from kernel import run

    a = torch.zeros((32, 4096), device="cuda", dtype=torch.float16)
    b = torch.zeros((4096, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty_like(a)
    run(a, b, c)
    torch.cuda.synchronize()
    print(SYNCED, flush=True)


def memcheck():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".m32-memcheck-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [
            "compute-sanitizer",
            "--tool", "memcheck",
            "--error-exitcode", "99",
            "--print-limit", "1",
            "--kernel-name", "kns=_matmul",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines = completed.stdout.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"^=========\s+Invalid ", line):
            for detail in lines[index:]:
                if detail.strip() == "=========" or not detail.startswith("========="):
                    break
                print(detail)
            break

    summary = re.search(r"^=========\s+ERROR SUMMARY:\s+(\d+) errors?\b", completed.stdout, re.M)
    if summary:
        print(summary.group(0))
    if summary and int(summary.group(1)):
        print("PROBE FAIL max_diff=n/a")
    elif summary and completed.returncode == 0 and SYNCED in lines:
        print("PROBE PASS max_diff=n/a")
    else:
        print(completed.stdout, end="")
        raise SystemExit(completed.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
