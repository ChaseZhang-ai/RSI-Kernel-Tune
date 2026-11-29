"""Launch the seed case that reported RUNTIME_ERROR in B200 submission 107655.

Workload bad384fa-037d-474f-9a09-0e9f1bb8f43e has one sequence with
35 queries and 35 keys. The check covers compilation, launch and memory access.
"""

import os
import re
import subprocess
import sys
from pathlib import Path


def launch(root):
    sys.path.insert(0, str(root))
    import torch

    from kernel import run

    q = torch.zeros((35, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((35, 8, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    qo_indptr = torch.tensor([0, 35], device="cuda", dtype=torch.int32)
    kv_indptr = qo_indptr.clone()
    output = torch.empty_like(q)
    lse = torch.empty((35, 32), device="cuda", dtype=torch.float32)
    run(q, k, v, qo_indptr, kv_indptr, 0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print("Kernel launch completed", flush=True)


def memcheck(root):
    scratch = root / "notes" / ".wl2_memcheck"
    scratch.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TRITON_DISABLE_LINE_INFO="0",
               TRITON_CACHE_DIR=str(scratch / "triton"), TMPDIR=str(scratch),
               CUDA_CACHE_PATH=str(scratch / "cuda"))
    command = [
        "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
        sys.executable, str(Path(__file__).resolve()), "--launch",
    ]
    result = subprocess.run(command, cwd=root, env=env, check=False,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = result.stdout.splitlines()
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    if not summaries:
        print("\n".join(lines[-20:]))
        return

    for i, line in enumerate(lines):
        if re.search(r"Invalid __(?:global|shared|local)__", line):
            for fault_line in lines[i:]:
                if fault_line.strip() == "=========":
                    break
                print(fault_line)
            break
    else:
        if result.returncode:
            print("\n".join(lines[-12:]))
    print(summaries[-1])

    if result.returncode == 0 and "Kernel launch completed" in lines and re.search(
        r"ERROR SUMMARY:\s+0 errors?\b", summaries[-1]
    ):
        print("PROBE PASS max_diff=n/a")
    elif result.returncode == 86:
        print("PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    workspace = Path(__file__).resolve().parents[1]
    if sys.argv[1:] == ["--launch"]:
        launch(workspace)
    else:
        memcheck(workspace)
