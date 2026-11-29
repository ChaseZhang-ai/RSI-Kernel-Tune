"""Check one launch of B200 submission 107655's only failed workload.

Submission 107655 reported 0.852834 SOL with 20/21 timed and a RUNTIME_ERROR
for wl2 (bad384fa-037d-474f-9a09-0e9f1bb8f43e). The four other workloads
with the same tensor shapes and indptr values timed successfully.
"""

import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve()
LAUNCHED = "WL2_LAUNCH_COMPLETED"


def launch():
    import torch

    sys.path.insert(0, str(HERE.parent.parent))
    from kernel import run

    # Fresh contiguous allocations mirror the workload's strides.
    torch.manual_seed(0)
    q = torch.randn((35, 32, 128), dtype=torch.bfloat16).cuda()
    k = torch.randn((35, 8, 128), dtype=torch.bfloat16).cuda()
    v = torch.randn((35, 8, 128), dtype=torch.bfloat16).cuda()
    qo_indptr = torch.tensor([0, 35], dtype=torch.int32).cuda()
    kv_indptr = torch.tensor([0, 35], dtype=torch.int32).cuda()
    output = torch.empty_like(q)
    lse = torch.empty((35, 32), device=q.device, dtype=torch.float32)
    torch.cuda.synchronize()
    run(q, k, v, qo_indptr, kv_indptr, 0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print(LAUNCHED, flush=True)


def check_launch():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(HERE.parent / ".wl2-triton-cache")
    env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
    try:
        result = subprocess.run(
            ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
             sys.executable, str(HERE), "--launch"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(exc)
        print("PROBE FAIL max_diff=n/a")
        return

    lines = result.stdout.splitlines()
    clean = any("ERROR SUMMARY: 0 errors" in line for line in lines)
    if result.returncode == 0 and clean and LAUNCHED in lines:
        print("PROBE PASS max_diff=n/a")
        return

    first_fault = next(
        (i for i, line in enumerate(lines) if "========= Invalid " in line),
        None,
    )
    if first_fault is None:
        for line in lines[-25:]:
            print(line)
    else:
        for line in lines[first_fault:]:
            if line.strip() == "=========":
                break
            print(line)
        for line in lines:
            if "ERROR SUMMARY" in line:
                print(line)
    print("PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    if "--launch" in sys.argv:
        launch()
    else:
        check_launch()
