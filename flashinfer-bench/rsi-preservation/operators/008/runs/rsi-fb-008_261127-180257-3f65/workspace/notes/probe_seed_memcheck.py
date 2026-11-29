"""Check the seed's memory accesses on the shapes flagged by the grader."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


WORKSPACE = Path(__file__).resolve().parents[1]
ROWS = (7, 176, 208, 224, 972)
COMPLETED = "Completed all seed launches"


def launch():
    import torch

    sys.path.insert(0, str(WORKSPACE))
    from kernel import run

    options = {"dtype": torch.float16, "device": "cuda"}
    weights = torch.empty((4096, 14336), **options)
    for rows in ROWS:
        print(f"Checking M={rows}", flush=True)
        inputs = torch.empty((rows, 14336), **options)
        outputs = torch.empty((rows, 4096), **options)
        run(inputs, weights, outputs)
        torch.cuda.synchronize()
    print(COMPLETED, flush=True)


def memcheck():
    with TemporaryDirectory(prefix=".seed-memcheck-", dir=WORKSPACE) as scratch:
        env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0")
        env["TRITON_CACHE_DIR"] = scratch
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
             sys.executable, str(Path(__file__).resolve()), "--launch"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
            check=False, timeout=240,
        )

    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?", result.stdout, re.M)
    if result.returncode == 0 and COMPLETED in result.stdout and summary and int(summary[1]) == 0:
        print("PROBE PASS max_diff=n/a")
        return

    lines = result.stdout.splitlines()
    fault = next((i for i, line in enumerate(lines)
                  if line.startswith("=========") and "Invalid __" in line), None)
    if fault is not None:
        marker = next((line for line in reversed(lines[:fault])
                       if line.startswith("Checking M=")), None)
        if marker is not None:
            print(marker)
        for line in lines[fault:]:
            if line.strip() == "=========" or not line.startswith("========="):
                break
            print(line)
    else:
        print("\n".join(line for line in lines[-20:] if "ERROR SUMMARY" not in line))
    if summary:
        print(summary[0])
    if summary and int(summary[1]) > 0:
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
