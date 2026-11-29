import os
from pathlib import Path
import re
import subprocess
import sys

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor


@triton.jit
def _copy_row_tail(a, out, BM: tl.constexpr, BK: tl.constexpr):
    # Start the load at the last M and K tile of the input.
    tile = a.load([BM, 2048 - BK])
    rows = tl.arange(0, BM)
    cols = tl.arange(0, BK)
    tl.store(out + rows[:, None] * BK + cols[None, :], tile)


def _run_copy():
    # M=14915 leaves 67 valid rows in the last 128-row tile. Retain that
    # remainder and a nonzero tile offset with a single 128-row copy.
    bm, bk, rows = 128, 128, 128 + 67
    coordinates = torch.arange(rows * 2048, dtype=torch.int32)
    host = (coordinates.reshape(rows, 2048) % 1021 + 1).to(torch.float16)
    expected = torch.zeros((bm, bk), dtype=torch.float16)
    expected[:rows - bm] = host[bm:, -bk:]

    a = host.cuda()
    out = torch.empty((bm, bk), device=a.device, dtype=a.dtype)
    _copy_row_tail[(1,)](TensorDescriptor.from_tensor(a, [bm, bk]), out, bm, bk)
    torch.cuda.synchronize(a.device)

    error = (out.cpu().float() - expected.float()).abs().max().item()
    result = "PASS" if error == 0.0 else "FAIL"
    print(f"PROBE {result} max_diff={error}", flush=True)


def _run_memcheck():
    path = Path(__file__).resolve()
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0",
               TRITON_CACHE_DIR=str(path.parent / ".tma_row_tail_cache"))
    run = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
         sys.executable, str(path), "--copy"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    summary = re.search(r"^========= ERROR SUMMARY: (\d+) errors?.*$", run.stdout, re.M)
    if summary and int(summary[1]):
        fault = re.search(r"^========= Invalid .*(?:\n========= .+)*", run.stdout, re.M)
        if fault:
            print(fault[0])
        print(summary[0])
        print("PROBE FAIL max_diff=n/a")
    elif not run.returncode and summary:
        for line in run.stdout.splitlines():
            if line.startswith("PROBE "):
                print(line)
    else:
        report = (line for line in run.stdout.splitlines() if not line.startswith("PROBE "))
        print("\n".join(report))
        sys.exit(run.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--copy"]:
        _run_copy()
    else:
        _run_memcheck()
