"""Check the current kernel for memory errors on the three failed board shapes."""

import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("wl10", (18,)),
    ("wl9", (35,)),
    ("wl19", (2063, 2580, 1036, 1813, 1815, 970, 1066, 1010, 20, 198)),
)


def launch_cases():
    import torch

    sys.path.insert(0, str(ROOT))
    from kernel import run

    for name, lengths in CASES:
        offsets = list(itertools.accumulate(lengths, initial=0))
        tokens = offsets[-1]
        q = torch.zeros((tokens, 32, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.zeros((tokens, 8, 128), dtype=torch.bfloat16, device="cuda")
        v = torch.zeros_like(k)
        qp = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        kp = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        lse = torch.empty((tokens, 32), dtype=torch.float32, device="cuda")
        print(f"{name} launch", flush=True)
        run(q, k, v, qp, kp, 128**-0.5, out, lse)
        torch.cuda.synchronize()
        print(f"{name} completed", flush=True)


def memcheck():
    with tempfile.TemporaryDirectory(prefix=".memcheck-", dir=ROOT) as cache:
        env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_CACHE_DIR=cache)
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
             sys.executable, str(Path(__file__).resolve()), "--launch"],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    summaries = []
    fault_found = False
    in_fault = False
    for line in result.stdout.splitlines():
        if line.startswith("========="):
            message = line.removeprefix("=========").strip()
            if message.startswith("ERROR SUMMARY:"):
                summaries.append(message)
                print(line)
                continue
            if not fault_found and message.startswith(("Invalid ", "Misaligned ")):
                fault_found = in_fault = True
            if not message:
                in_fault = False
            if not fault_found or in_fault:
                print(line)
        else:
            print(line)

    complete = all(f"{name} completed" in result.stdout.splitlines() for name, _ in CASES)
    clean = summaries == ["ERROR SUMMARY: 0 errors"]
    print(f"PROBE {'PASS' if result.returncode == 0 and complete and clean else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_cases()
    else:
        memcheck()
