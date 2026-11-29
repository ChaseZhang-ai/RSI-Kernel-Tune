import os
import re
import subprocess
import sys
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETED = "M32 GEMM launch synchronized"


def launch():
    import torch

    sys.path.insert(0, str(WORKSPACE))
    from kernel import run

    a = torch.randn((32, 4096), device="cuda", dtype=torch.float16)
    b = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((32, 4096), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETED, flush=True)


def memcheck():
    env = os.environ.copy()
    env.update(
        TRITON_CACHE_DIR=str(WORKSPACE / ".m32-memcheck-cache"),
        TRITON_DISABLE_LINE_INFO="0",
        TRITON_ALWAYS_COMPILE="1",
    )
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck",
            "--kernel-name", "kns=_matmul",
            "--check-exit-code", "no", "--error-exitcode", "97",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        cwd=WORKSPACE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    summary = re.search(r"^========= ERROR SUMMARY: (\d+).*$", result.stdout, re.MULTILINE)
    if summary and int(summary[1]) > 0:
        blocks = re.split(r"^=========\s*$", result.stdout, flags=re.MULTILINE)
        fault = next(
            (block.strip() for block in blocks if re.search(
                r"^========= (?:Invalid |Misaligned |Program hit |Hardware exception)",
                block, re.MULTILINE,
            )),
            "",
        )
        if fault:
            print(fault)
        print(summary[0])
        print("PROBE FAIL max_diff=n/a")
    elif result.returncode == 0 and summary and LAUNCH_COMPLETED in result.stdout:
        print("PROBE PASS max_diff=n/a")
    else:
        print(result.stdout, end="")
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
