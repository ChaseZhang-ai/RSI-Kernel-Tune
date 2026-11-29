"""Trace the long-prefill misaligned-address failure with a three-CTA launch."""

import os
from pathlib import Path
import re
import subprocess
import sys


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    from kernel import _prefill

    # One tile per sequence. This keeps the failing workload's three-sequence
    # specialization, full and partial query tiles, and longest KV loop.
    qo = torch.tensor([0, 4, 5, 6], dtype=torch.int32, device="cuda")
    ko = torch.tensor([0, 133, 138, 1205], dtype=torch.int32, device="cuda")
    pages = torch.arange(1204, -1, -1, dtype=torch.int32).cuda()
    q = torch.zeros((6, 16, 512), dtype=torch.bfloat16).cuda()
    r = torch.zeros((6, 16, 64), dtype=torch.bfloat16).cuda()
    c = torch.zeros((1205, 512), dtype=torch.bfloat16).cuda()
    e = torch.zeros((1205, 64), dtype=torch.bfloat16).cuda()
    output = torch.empty_like(q)
    lse = torch.empty((6, 16), dtype=torch.float32, device="cuda")
    _prefill[(3,)](
        q, r, c, e, qo, ko, pages, output, lse, 0.06, 3, 4, 64, 64,
        num_warps=8, num_stages=2,
    )
    torch.cuda.synchronize()
    print("Prefill launch completed.", flush=True)


def report(result):
    lines = result.stdout.splitlines()
    fault_pattern = re.compile(
        r"Invalid __(?:global|shared|local)__|misaligned|hardware exception",
        re.IGNORECASE,
    )
    first = next(
        (i for i, line in enumerate(lines)
         if line.startswith("=========") and fault_pattern.search(line)),
        None,
    )
    if first is not None:
        for line in lines[first:]:
            if line.strip() == "=========" or not line.startswith("========="):
                break
            print(line)

    summaries = [line for line in lines if "========= ERROR SUMMARY:" in line]
    for line in summaries:
        print(line)

    if not summaries:
        print("\n".join(lines[-18:]))
        return
    complete = "Prefill launch completed." in lines
    clean = summaries[-1].split("ERROR SUMMARY:", 1)[1].strip().startswith("0 errors")
    if not complete and first is None:
        print("\n".join(lines[-12:]))
    print(f"PROBE {'PASS' if result.returncode == 0 and clean and complete else 'FAIL'} "
          "max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        script = Path(__file__).resolve()
        env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_ALWAYS_COMPILE="1",
                   TRITON_CACHE_DIR=str(script.parent / ".wl7-triton-cache"),
                   PYTHONDONTWRITEBYTECODE="1")
        report(subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
             sys.executable, "-B", str(script), "--launch"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            check=False,
        ))
