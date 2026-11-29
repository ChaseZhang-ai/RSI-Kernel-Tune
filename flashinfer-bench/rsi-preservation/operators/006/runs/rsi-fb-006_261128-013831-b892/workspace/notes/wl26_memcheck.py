"""Sanitize the seed's large-M path after B200 submissions 106684 and 107809.

Submission 106684 reported 0.4687 SOL with 28/29 timed. Submission 107809
reported 0.389599 with 27/29 timed. Both reported RUNTIME_ERROR for wl26
(5ead6f71a44e46e2968fe3da8124b6af, M=11006).
"""

import os
from pathlib import Path
import re
import subprocess
import sys


_LAUNCH_COMPLETE = "Seed launch synchronized"
_LAUNCH_FAILED = "Seed CUDA launch failed"


def launch():
    import torch

    from kernel import run

    # Fourteen row tiles preserve the six-tile final group and its 126-row
    # boundary tile. The smaller grid forces reuse of both accumulator slots.
    rows = 1790
    os.environ["FK_TARGET_SMS"] = "32"
    a = torch.empty((rows, 4096), device="cuda", dtype=torch.float16)
    b = torch.empty((2048, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((rows, 2048), device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    try:
        run(a, b, c)
        torch.cuda.synchronize()
    except RuntimeError as error:
        if re.search(r"launch failed|launch failure|illegal memory access", str(error), re.I):
            print(f"{_LAUNCH_FAILED}: {error}", flush=True)
        raise
    print(_LAUNCH_COMPLETE, flush=True)


def memcheck():
    script = Path(__file__).resolve()
    workspace = script.parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(workspace), env.get("PYTHONPATH"))))
    env["TRITON_CACHE_DIR"] = str(script.parent / ".wl26-triton-cache")
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "42",
         sys.executable, str(script), "--launch"],
        cwd=workspace, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )

    lines = result.stdout.splitlines()
    summary = next((line for line in reversed(lines) if "ERROR SUMMARY" in line), "")
    first_fault = next(
        (index for index, line in enumerate(lines) if re.search(r"Invalid __(global|shared)__", line)),
        None,
    )
    if first_fault is not None:
        for line in lines[first_fault:]:
            if not line.removeprefix("=========").strip() or "ERROR SUMMARY" in line:
                break
            print(line)
    if summary:
        print(summary)

    errors = re.search(r"ERROR SUMMARY:\s*(\d+) errors?\b", summary)
    if first_fault is not None or (errors and int(errors[1])) or _LAUNCH_FAILED in result.stdout:
        failure = next((line for line in lines if line.startswith(_LAUNCH_FAILED)), "")
        if failure:
            print(failure)
        print("PROBE FAIL max_diff=n/a")
    elif errors and result.returncode == 0 and _LAUNCH_COMPLETE in lines:
        print("PROBE PASS max_diff=n/a")
    else:
        print("\n".join(lines[-18:]))
    return result.returncode


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        sys.exit(memcheck())
