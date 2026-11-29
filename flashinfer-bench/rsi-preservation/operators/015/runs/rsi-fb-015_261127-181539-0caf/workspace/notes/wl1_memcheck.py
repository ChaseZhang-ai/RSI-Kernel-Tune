import os
from pathlib import Path
import re
import subprocess
import sys


WORKSPACE = Path(__file__).resolve().parents[1]
COMPLETE = "Single-query attention launch synchronized"


def launch():
    sys.path.insert(0, str(WORKSPACE))
    import torch

    from kernel import run

    device = "cuda"
    q = torch.full((1, 32, 128), 0.5, dtype=torch.bfloat16, device=device)
    k = torch.full((51, 1, 8, 128), 0.25, dtype=torch.bfloat16, device=device)
    v = torch.full_like(k, 0.75)
    qo = torch.tensor([0, 1], dtype=torch.int32, device=device)
    ko = torch.tensor([0, 34], dtype=torch.int32, device=device)
    pages = torch.arange(34, dtype=torch.int32, device=device) * 7 % 51
    o = torch.empty_like(q)
    lse = torch.empty((1, 32), dtype=torch.float32, device=device)
    torch.cuda.synchronize()
    run(q, k, v, qo, ko, pages, 128 ** -0.5, o, lse)
    torch.cuda.synchronize()
    print(COMPLETE, flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(WORKSPACE / ".triton-wl1-memcheck")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=WORKSPACE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log = result.stdout
    fault = re.search(
        r"^========= Invalid .*?(?=^=========\s*$|\Z)", log, re.MULTILINE | re.DOTALL
    )
    if fault:
        print(fault.group().rstrip())
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?.*$", log, re.MULTILINE)
    if summary:
        print(summary.group())
    if result.returncode == 0 and COMPLETE in log and summary and int(summary[1]) == 0:
        print("PROBE PASS max_diff=n/a")
    else:
        if not fault:
            print("\n".join(log.splitlines()[-25:]))
        if fault or re.search(r"launch failed|illegal memory access", log, re.IGNORECASE):
            print("PROBE FAIL max_diff=n/a")
        sys.exit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
