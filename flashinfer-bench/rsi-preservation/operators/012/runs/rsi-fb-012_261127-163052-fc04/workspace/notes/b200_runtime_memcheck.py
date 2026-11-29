import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CASES = ("wl10", "wl13", "wl19")


def launch(case):
    sys.path.insert(0, str(ROOT))
    import torch

    import kernel

    device = "cuda"
    bf16 = {"device": device, "dtype": torch.bfloat16}
    i32 = {"device": device, "dtype": torch.int32}
    fp32 = {"device": device, "dtype": torch.float32}
    scale = 128 ** -0.5 * kernel._LOG2_E

    if case in ("wl10", "wl13"):
        count = {"wl10": 72, "wl13": 87}[case]
        start_page = 9245
        q = torch.zeros((1, 32, 128), **bf16)
        k = torch.zeros((start_page + count, 1, 4, 128), **bf16)
        v = torch.zeros_like(k)
        indptr = torch.tensor([0, count], **i32)
        indices = torch.arange(start_page, start_page + count, **i32)
        out = torch.empty_like(q)
        lse = torch.empty((1, 32), **fp32)
        kernel._single_row[(1, 1, 2)](
            q, k, v, indptr, indices, out, lse, scale, 128, 64,
            num_warps=4, num_stages=1,
        )
        torch.cuda.synchronize()
    else:
        # Retain the batch-64 specialization and the first two row lengths.
        # The three resulting split slots cover a tail and an unaligned row.
        batch = 64
        first_end, end = 137, 257
        q = torch.zeros((batch, 32, 128), **bf16)
        k = torch.zeros((end, 1, 4, 128), **bf16)
        v = torch.zeros_like(k)
        indptr = torch.tensor([0, first_end] + [end] * (batch - 1), **i32)
        indices = torch.arange(end, **i32)
        split_cap = torch.cuda.get_device_properties(q.device).multi_processor_count
        override = os.environ.get("FK_TARGET_SMS")
        if override is not None:
            split_cap = min(split_cap, max(1, int(override)))
        stride = kernel._RECORD_STRIDE
        scratch = torch.empty((3, 32, stride), **fp32)
        out = torch.empty_like(q)
        lse = torch.empty((batch, 32), **fp32)
        kernel._split[(3, 1)](
            q, k, v, indptr, indices, scratch, scale, split_cap,
            batch, 128, stride, True, num_warps=4, num_stages=1,
        )
        torch.cuda.synchronize()
        kernel._merge[(2, 8)](
            indptr, scratch, out, lse, split_cap, 128, 32, stride,
            num_warps=4, num_stages=1,
        )
        torch.cuda.synchronize()
    print("LAUNCH COMPLETE", flush=True)


def summarize(report):
    lines = report.splitlines()
    for i, line in enumerate(lines):
        if re.match(r"^=+\s+(Invalid|Misaligned|Out of bounds)\b", line):
            for detail in lines[i:]:
                if not detail.strip("= "):
                    break
                print(detail)
            break
    else:
        if "LAUNCH COMPLETE" not in lines:
            print("\n".join(lines[-25:]))
    for line in lines:
        if "ERROR SUMMARY:" in line:
            print(line)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        launch(sys.argv[1])
    else:
        with tempfile.TemporaryDirectory(prefix=".memcheck-", dir=ROOT) as work:
            env = dict(
                os.environ,
                PYTHONDONTWRITEBYTECODE="1",
                TRITON_DISABLE_LINE_INFO="0",
                TRITON_CACHE_DIR=work,
                TMPDIR=work,
            )
            for case in CASES:
                print(f"Sanitizer workload {case}", flush=True)
                result = subprocess.run(
                    ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
                     sys.executable, __file__, case],
                    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                )
                summarize(result.stdout)
                passed = (result.returncode == 0 and "LAUNCH COMPLETE" in result.stdout
                          and "ERROR SUMMARY: 0 errors" in result.stdout)
                print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)
