"""Run the seed's chunked decode under CUDA memcheck on the wl30 inputs."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_COMPLETE = "wl30 decode launch completed"


def launch():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    blob = ROOT / "eval" / "leaderboard" / "blob"
    path, = blob.rglob("*_aa57e877444b476b9f57fe99aa3556a2.safetensors")
    pages = load_file(str(path), device="cuda:0")
    q = torch.zeros((16, 32, 128), device="cuda", dtype=torch.bfloat16)
    key = torch.zeros((2052, 1, 8, 128), device="cuda", dtype=torch.bfloat16)
    value = torch.zeros_like(key)
    output = torch.empty_like(q)
    lse = torch.empty((16, 32), device="cuda", dtype=torch.float32)
    run(q, key, value, pages["kv_indptr"], pages["kv_indices"], 128**-0.5, output, lse)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE)


def memcheck():
    with tempfile.TemporaryDirectory(prefix=".memcheck-", dir=ROOT / "notes") as cache:
        result = subprocess.run(
            [
                "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
                sys.executable, "-B", str(Path(__file__).resolve()), "--launch",
            ],
            cwd=ROOT,
            env={**os.environ, "TRITON_DISABLE_LINE_INFO": "0", "TRITON_CACHE_DIR": cache},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    lines = result.stdout.splitlines()
    for index, line in enumerate(lines):
        if "Invalid __" in line:
            for detail in lines[index:]:
                if detail.strip() in ("", "========="):
                    break
                print(detail)
            break

    summary = re.search(r"ERROR SUMMARY: (\d+) errors?", result.stdout)
    if summary:
        print(summary.group(0))
    if summary and int(summary.group(1)) > 0:
        print("PROBE FAIL max_diff=n/a")
    elif result.returncode == 0 and summary and LAUNCH_COMPLETE in lines:
        print("PROBE PASS max_diff=n/a")
    else:
        print("\n".join(lines[-30:]))
        raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
