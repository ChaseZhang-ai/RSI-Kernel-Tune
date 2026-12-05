"""Check the warm-start launch from official trial 106684 at its failing shape."""

import os
from pathlib import Path
import re
import subprocess
import sys


LAUNCH_COMPLETE = "SEED_LAUNCH_COMPLETE"
ERROR_SUMMARY = re.compile(r"ERROR SUMMARY:\s+(\d+)\s+errors?\b")


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch
    from kernel import run

    rows = 11006
    a = torch.zeros((rows, 4096), dtype=torch.float16, device="cuda")
    b = torch.zeros((2048, 4096), dtype=torch.float16, device="cuda")
    c = torch.empty((rows, 2048), dtype=torch.float16, device="cuda")
    torch.cuda.synchronize()
    run(a, b, c)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def main():
    script = Path(__file__).resolve()
    result = subprocess.run(
        [
            "compute-sanitizer",
            "--tool",
            "memcheck",
            "--error-exitcode",
            "99",
            sys.executable,
            str(script),
            "--launch",
        ],
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_DISABLE_LINE_INFO": "0",
            "TRITON_CACHE_DIR": str(script.parent / ".seed_m11006_triton_cache"),
        },
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    lines = result.stdout.splitlines()
    first_fault = next(
        (index for index, line in enumerate(lines) if "=========" in line and "Invalid " in line),
        None,
    )
    if first_fault is not None:
        for line in lines[first_fault:]:
            if line.strip() == "=========" or not line.startswith("========="):
                break
            print(line)
    summaries = [line for line in lines if ERROR_SUMMARY.search(line)]
    for line in summaries:
        print(line)

    found_error = first_fault is not None or any(
        int(ERROR_SUMMARY.search(line).group(1)) for line in summaries
    )
    completed = LAUNCH_COMPLETE in lines and bool(summaries)
    if first_fault is None and (result.returncode or not completed):
        print("\n".join(line for line in lines[-16:] if line not in summaries))
    if not completed and not found_error:
        raise RuntimeError("Memcheck did not certify a completed seed launch")

    passed = completed and not found_error and result.returncode == 0
    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        main()
