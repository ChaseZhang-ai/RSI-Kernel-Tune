"""Memcheck the 107416 seed on its failing six-token workload."""

import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETED = "six-token launch synchronized"


def launch():
    sys.path.insert(0, str(ROOT))
    import torch
    from kernel import run

    torch.manual_seed(0)
    q = torch.randn((6, 32, 128), dtype=torch.bfloat16).cuda()
    k = torch.randn((6, 4, 128), dtype=torch.bfloat16).cuda()
    v = torch.randn((6, 4, 128), dtype=torch.bfloat16).cuda()
    qo = torch.tensor([0, 6], dtype=torch.int32, device="cuda")
    ko = torch.tensor([0, 6], dtype=torch.int32, device="cuda")
    output = torch.empty_like(q)
    lse = torch.empty((6, 32), dtype=torch.float32, device="cuda")
    run(q, k, v, qo, ko, 0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETED)


def memcheck():
    scratch = ROOT / "notes" / ".wl0_memcheck"
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", PYTHONDONTWRITEBYTECODE="1",
               TRITON_CACHE_DIR=str(scratch / "triton"), TMPDIR=str(scratch),
               CUDA_CACHE_PATH=str(scratch / "cuda"))
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    summary = re.search(r"ERROR SUMMARY:\s*(\d+) errors?", result.stdout)
    fault = re.search(r"(?m)^=========\s+(?:Invalid |Program hit ).*\n"
                      r"(?:^========= +[^\n]+\n)*", result.stdout)
    if fault:
        print(fault.group(0).rstrip())
    if summary:
        print(summary.group(0))
    if summary and int(summary.group(1)):
        print("PROBE FAIL max_diff=n/a")
    elif result.returncode == 0 and summary and LAUNCH_COMPLETED in result.stdout:
        print("PROBE PASS max_diff=n/a")
    else:
        print("\n".join(result.stdout.splitlines()[-24:]))
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
