"""Check that the replacement GEMM completes its launches without memory faults."""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def launch(shapes, *, include_strided=False):
    import torch

    from kernel import run

    b = torch.empty((4096, 14336), device="cuda", dtype=torch.float16).zero_()
    for m in shapes:
        a = torch.empty((m, 14336), device=b.device, dtype=b.dtype).zero_()
        c = torch.empty((m, 4096), device=b.device, dtype=b.dtype)
        run(a, b, c)
        torch.cuda.synchronize()
    if include_strided:
        a = torch.empty((3, 14337), device=b.device, dtype=b.dtype).zero_()[:, :14336]
        c = torch.empty((3, 4096), device=b.device, dtype=b.dtype)
        run(a, b, c)
        torch.cuda.synchronize()


def memcheck():
    with tempfile.TemporaryDirectory(prefix=".gemm-memcheck-", dir=Path.cwd()) as cache:
        env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_CACHE_DIR=cache)
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
             sys.executable, "-B", __file__, "--instrumented"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    fault = re.search(r"^========= (?:Invalid|Misaligned|Out of bounds|Hardware exception)"
                      r".*(?:\n========= .+)*", result.stdout, re.MULTILINE)
    summary = re.search(r"^========= ERROR SUMMARY:.*", result.stdout, re.MULTILINE)
    if fault:
        print(fault[0])
    if summary:
        print(summary[0])
    if result.returncode and not fault:
        print(result.stdout[-3500:])
    return result.returncode == 0 and summary is not None and "0 errors" in summary[0]


if __name__ == "__main__":
    if sys.argv[1:] == ["--instrumented"]:
        launch((129, 257))
    elif memcheck():
        try:
            launch((1, 2, 15, 24, 35, 70, 144, 208, 2053, 2379, 8192), include_strided=True)
        except RuntimeError as error:
            print(error)
            print("PROBE FAIL max_diff=n/a")
        else:
            print("PROBE PASS max_diff=n/a")
    else:
        print("PROBE FAIL max_diff=n/a")
