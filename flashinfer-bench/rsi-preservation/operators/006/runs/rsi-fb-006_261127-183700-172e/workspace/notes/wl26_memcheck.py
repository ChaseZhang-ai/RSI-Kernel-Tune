"""Memcheck the seed's persistent GEMM path with the workload 26 tail geometry."""

import os
import re
import subprocess
import sys
from pathlib import Path


COMPLETED = "Persistent GEMM launch synchronized"
SCRIPT = Path(__file__).resolve()


def launch_repro():
    sys.path.insert(0, str(SCRIPT.parent.parent))
    import torch

    from kernel import run

    # M=11006 has 86 row tiles, a final group of six, and 126 valid
    # rows in the last tile. Keep one full group and the same final group.
    rows = 13 * 128 + 126
    a = torch.empty((rows, 4096), device="cuda", dtype=torch.float16)
    b = torch.empty((2048, 4096), device="cuda", dtype=torch.float16)
    c = torch.empty((rows, 2048), device="cuda", dtype=torch.float16)
    run(a, b, c)
    torch.cuda.synchronize()
    print(COMPLETED, flush=True)


def report(result):
    lines = result.stdout.splitlines()
    start = next(
        (index for index, line in enumerate(lines)
         if line.startswith(("========= Invalid __", "========= Hardware exception",
                             "========= Program hit"))),
        None,
    )
    if start is not None:
        for line in lines[start:]:
            if line.strip() == "=========":
                break
            print(line)
    summaries = [line for line in lines if line.startswith("========= ERROR SUMMARY:")]
    counts = [int(match[1]) for line in summaries
              if (match := re.search(r"ERROR SUMMARY: (\d+) errors?\b", line))]
    if start is not None or any(counts):
        print("\n".join(summaries))
        print("PROBE FAIL max_diff=n/a")
    elif result.returncode == 0 and COMPLETED in lines and counts == [0]:
        print(summaries[0])
        print("PROBE PASS max_diff=n/a")
    else:
        print("\n".join(lines[-20:]))


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_repro()
    else:
        env = os.environ.copy()
        env.update(
            # 112 tiles on 19 workers exercise the same six-wave maximum as
            # 688 tiles on the target cap and wrap both accumulator slots.
            FK_TARGET_SMS="19",
            PYTORCH_NO_CUDA_MEMORY_CACHING="1",
            TRITON_DISABLE_LINE_INFO="0",
            TRITON_CACHE_DIR=str(SCRIPT.parent / ".wl26_triton_cache"),
        )
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
             "--check-exit-code", "no", "--padding", "32", sys.executable,
             str(SCRIPT), "--launch"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        report(result)
