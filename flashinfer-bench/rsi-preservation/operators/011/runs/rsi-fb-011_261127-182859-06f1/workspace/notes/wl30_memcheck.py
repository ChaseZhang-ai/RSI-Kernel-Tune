import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETE = "wl30 launch synchronized"


def launch():
    sys.path.insert(0, str(ROOT))

    import torch

    from kernel import run

    options = {"device": "cuda", "dtype": torch.float16}
    activations = torch.empty((16, 4096), **options)
    weights = torch.empty((28672, 4096), **options)
    output = torch.empty((16, 28672), **options)
    run(activations, weights, output)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def memcheck():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".wl30-triton-cache")
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            sys.executable, str(Path(__file__).resolve()), "--launch",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    first_fault = re.search(
        r"^=+ Invalid __(?:global|shared)__[^\n]*\n(?:^=+ [^\n]+\n)*",
        result.stdout,
        re.MULTILINE,
    )
    summaries = re.findall(r"^=+ ERROR SUMMARY: (\d+) errors?[^\n]*", result.stdout, re.MULTILINE)
    passed = result.returncode == 0 and LAUNCH_COMPLETE in result.stdout and summaries == ["0"]
    if first_fault:
        print(first_fault.group().rstrip())
    elif not passed:
        print("\n".join(result.stdout.splitlines()[-18:]))
    if passed or first_fault:
        for line in result.stdout.splitlines():
            if "ERROR SUMMARY:" in line:
                print(line)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
