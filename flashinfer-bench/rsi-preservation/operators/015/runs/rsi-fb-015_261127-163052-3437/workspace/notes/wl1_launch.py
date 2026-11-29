"""Check the seed's single-query, 34-page dispatch under CUDA memcheck."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def launch():
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from kernel import run

    device = torch.device("cuda")
    q = torch.zeros((1, 32, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((51, 1, 8, 128), dtype=q.dtype, device=device)
    v = torch.zeros_like(k)
    qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=device)
    kv_indptr = torch.tensor([0, 34], dtype=torch.int32, device=device)
    kv_indices = torch.tensor([1, *range(18, 51)], dtype=torch.int32, device=device)
    output = torch.empty_like(q)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=device)
    run(q, k, v, qo_indptr, kv_indptr, kv_indices, 0.08838834764831843, output, lse)
    torch.cuda.synchronize()


def memcheck():
    workspace = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix=".wl1-triton-", dir=workspace) as cache:
        env = dict(os.environ, TRITON_CACHE_DIR=cache, TRITON_DISABLE_LINE_INFO="0")
        result = subprocess.run(
            [
                "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99",
                sys.executable, "-B", __file__, "--launch",
            ],
            env=env,
            capture_output=True,
            text=True,
        )

    log = result.stdout + result.stderr
    lines = log.splitlines()
    summary = next((line for line in lines if "ERROR SUMMARY" in line), "")
    if result.returncode == 0 and "ERROR SUMMARY: 0 errors" in summary:
        print("PROBE PASS max_diff=n/a")
        return

    fault = next((i for i, line in enumerate(lines) if "Invalid __" in line), None)
    if fault is not None:
        for line in lines[fault:]:
            print(line)
            if line.strip() == "=========":
                break
        print(summary)
    else:
        print(log[-6000:])
    if result.returncode == 99:
        print("PROBE FAIL max_diff=n/a")
    else:
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
