"""Check the existing wl26 launch for a CUDA memory fault."""

import os
from pathlib import Path
import re
import subprocess
import sys


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from kernel import run

    m = 11006
    a = torch.empty((m, 4096), device="cuda", dtype=torch.float16)
    b = torch.empty((2048, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((m, 2048), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()


def memcheck():
    script = Path(__file__).resolve()
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(script.parent / ".wl26_triton_cache")
    command = [
        "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
        sys.executable, str(script), "--launch",
    ]
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    lines = result.stdout.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("=========") and re.search(r"\bInvalid\b", line):
            for detail in lines[index:]:
                if detail.strip() == "=========" or not detail.startswith("========="):
                    break
                print(detail)
            break
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    for line in summaries:
        print(line)
    clean = result.returncode == 0 and any("ERROR SUMMARY: 0 errors" in line for line in summaries)
    if not clean and not any(re.search(r"\bInvalid\b", line) for line in lines):
        for line in lines[-20:]:
            if line not in summaries:
                print(line)
    print(f"PROBE {'PASS' if clean else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
