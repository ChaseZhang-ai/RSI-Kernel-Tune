"""Memcheck the seed's fused dispatch at the reported failing launch geometries."""

import math
import os
from itertools import accumulate
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("cb90a0b7", 30, 4803, 66),
    ("daf49d35", 12, 1286, 35),
    ("d1b0b14d", 38, 7140, 97),
    ("25f2945c", 1, 1, 34),
)


def launch_cases():
    sys.path.insert(0, str(ROOT))
    import torch
    from kernel import run

    for label, requests, rows, keys in CASES:
        print(f"Checking {label}: requests={requests} rows={rows} pages={keys}", flush=True)
        queries_per_request, extra_queries = divmod(rows, requests)
        query_counts = [queries_per_request + (i < extra_queries) for i in range(requests)]
        nonempty = requests - requests // 4
        keys_per_request, extra_keys = divmod(keys, nonempty)
        key_counts = [keys_per_request + (i < extra_keys) for i in range(nonempty)]
        key_counts.extend([0] * (requests - nonempty))

        device = "cuda"
        query_offsets = torch.tensor(list(accumulate(query_counts, initial=0)),
                                     dtype=torch.int32, device=device)
        page_offsets = torch.tensor(list(accumulate(key_counts, initial=0)),
                                    dtype=torch.int32, device=device)
        page_indices = torch.arange(keys, dtype=torch.int32, device=device)
        q = torch.zeros((rows, 32, 128), dtype=torch.bfloat16, device=device)
        k = torch.zeros((keys, 1, 8, 128), dtype=torch.bfloat16, device=device)
        v = torch.zeros_like(k)
        output = torch.empty_like(q)
        lse = torch.empty((rows, 32), dtype=torch.float32, device=device)
        run(q, k, v, query_offsets, page_offsets, page_indices, 1 / math.sqrt(128), output, lse)
        torch.cuda.synchronize()
        print(f"Launch completed for {label}", flush=True)


def print_report(result):
    lines = result.stdout.splitlines()
    for line in lines:
        if line.startswith(("Checking ", "Launch completed ")):
            print(line)
    first_fault = next((i for i, line in enumerate(lines)
                        if re.search(r"Invalid __\w+__", line)), None)
    if first_fault is not None:
        for line in lines[first_fault:]:
            if line.strip() == "=========" or "ERROR SUMMARY:" in line:
                break
            print(line)
    elif result.returncode:
        print("\n".join(lines[-12:]))
    summary = next((line for line in reversed(lines) if "ERROR SUMMARY:" in line), None)
    if summary is not None:
        print(summary)
    complete = all(f"Launch completed for {label}" in lines for label, *_ in CASES)
    if result.returncode == 0 and complete and summary and "ERROR SUMMARY: 0 errors" in summary:
        print("PROBE PASS max_diff=n/a")
    elif first_fault is not None:
        print("PROBE FAIL max_diff=n/a")


def main():
    env = os.environ.copy()
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_ALWAYS_COMPILE"] = "1"
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".triton-paged-launch-cache")
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, "-B", str(Path(__file__).resolve()), "--launch"],
        env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    print_report(result)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_cases()
    else:
        main()
