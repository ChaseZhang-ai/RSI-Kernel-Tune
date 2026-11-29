"""Check the TMA row origin and store mask for a 67-row tail."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import triton
import triton.language as tl


@triton.jit
def copy_tail(A, C, m, BM: tl.constexpr, BK: tl.constexpr):
    first_row = BM
    load_row = tl.minimum(first_row, m - BM)
    values = A.load([load_row, 0])
    rows = load_row + tl.arange(0, BM)
    cols = tl.arange(0, BK)
    tl.store(C + rows[:, None] * BK + cols[None, :], values, rows[:, None] >= first_row)


def child():
    import torch
    from triton.tools.tensor_descriptor import TensorDescriptor

    bm, bk, k, m = 128, 128, 2048, 195
    values = (torch.arange(m * k, dtype=torch.int32) % 251).reshape(m, k).half()
    source = values.cuda()
    output = torch.full((m, bk), -1, dtype=torch.float16, device=source.device)
    copy_tail[(1,)](TensorDescriptor.from_tensor(source, [bm, bk]), output, m, bm, bk)
    torch.cuda.current_stream(source.device).synchronize()
    expected = torch.full((m, bk), -1, dtype=torch.float16)
    expected[bm:] = values[bm:, :bk]
    error = (output.cpu() - expected).abs().max().item()
    verdict = "PASS" if error == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={error}")


def memcheck():
    script = Path(__file__).resolve()
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0")
    with tempfile.TemporaryDirectory(dir=script.parent, prefix="tma-memcheck-") as cache:
        env["TRITON_CACHE_DIR"] = cache
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "97",
             sys.executable, str(script), "--child"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    log = result.stdout
    if result.returncode:
        first_fault = re.search(
            r"^========= Invalid [^\n]*\n(?:^========= [^\n]+\n)*",
            log, re.MULTILINE,
        )
        summary = re.search(r"^========= ERROR SUMMARY:.*$", log, re.MULTILINE)
        if first_fault:
            print(first_fault.group().rstrip())
        if summary:
            print(summary.group())
        if result.returncode == 97:
            print("PROBE FAIL max_diff=n/a")
        else:
            print("\n".join(line for line in log.splitlines() if not line.startswith("PROBE ")))
        return
    for line in log.splitlines():
        if line.startswith("PROBE "):
            print(line)


if __name__ == "__main__":
    if "--child" in sys.argv:
        child()
    else:
        memcheck()
