"""Check the seed's one-token launch under CUDA memcheck."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]


def launch():
    sys.path.insert(0, str(ROOT))
    import torch
    from kernel import run

    options = {"dtype": torch.bfloat16, "device": "cuda"}
    q = torch.ones((1, 32, 128), **options)
    k = torch.ones((1, 8, 128), **options)
    v = torch.ones_like(k)
    qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    kv_indptr = qo_indptr.clone()
    output = torch.empty_like(q)
    lse = torch.empty((1, 32), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    run(q, k, v, qo_indptr, kv_indptr, 128 ** -0.5, output, lse)
    torch.cuda.synchronize()
    print("wl1 launch completed", flush=True)


def memcheck():
    with TemporaryDirectory(prefix="wl1-triton-", dir=ROOT / "notes") as cache:
        result = subprocess.run(
            [
                "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
                sys.executable, str(Path(__file__).resolve()), "--launch",
            ],
            cwd=ROOT,
            env={
                **os.environ,
                "TRITON_ALWAYS_COMPILE": "1",
                "TRITON_CACHE_DIR": cache,
                "TRITON_DISABLE_LINE_INFO": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    lines = result.stdout.splitlines()
    summary = next((line for line in lines if "ERROR SUMMARY:" in line), "")
    if (
        result.returncode == 0
        and "wl1 launch completed" in lines
        and re.search(r"ERROR SUMMARY: 0 errors?$", summary)
    ):
        print("PROBE PASS max_diff=n/a")
        return
    for i, line in enumerate(lines):
        if re.search(r"Invalid __(?:global|shared)__", line):
            end = next(
                (j for j in range(i + 1, len(lines)) if lines[j].strip() == "========="),
                len(lines),
            )
            print("\n".join(lines[i:end]))
            if summary:
                print(summary)
            break
    else:
        print("\n".join(lines[-24:]))
    if re.search(r"ERROR SUMMARY: [1-9][0-9]* errors?$", summary):
        print("PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
