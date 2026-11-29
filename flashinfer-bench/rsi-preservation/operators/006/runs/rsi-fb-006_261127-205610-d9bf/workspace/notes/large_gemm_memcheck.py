"""Check the supplied seed's grouped GEMM tail and accumulator reuse under memcheck."""

import os
from pathlib import Path
import re
import subprocess
import sys


LAUNCH_COMPLETE = "GEMM launch completed"


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from kernel import run

    # One eight-tile row group and one partial group, with the same 126-row
    # final tile as the failing 11006-row seed workload. With 24 workers, each
    # CTA visits three tiles, which exercises reuse of a double-buffered slot.
    m = 8 * 128 + 126
    a = torch.empty((m, 4096), device="cuda", dtype=torch.float16)
    b = torch.empty((2048, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((m, 2048), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(Path(__file__).resolve().parent / ".triton-memcheck")
    env["FK_TARGET_SMS"] = str(min(int(env.get("FK_TARGET_SMS") or 24), 24))
    cmd = [
        "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
        sys.executable, str(Path(__file__).resolve()), "--launch",
    ]
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, timeout=105)
    lines = result.stdout.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"=+\s+Invalid\s+__(?:global|shared)__", line):
            for fault_line in lines[index:]:
                if not fault_line.strip("= "):
                    break
                print(fault_line)
            break

    summary = re.search(r"^.*ERROR SUMMARY:\s*(\d+) errors?\b.*$", result.stdout, re.MULTILINE)
    if summary:
        print(summary.group(0))
        if int(summary.group(1)) != 0:
            print("PROBE FAIL max_diff=n/a")
            return
        if result.returncode == 0 and LAUNCH_COMPLETE in lines:
            print("PROBE PASS max_diff=n/a")
            return

    print("\n".join(lines[-30:]))
    raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
