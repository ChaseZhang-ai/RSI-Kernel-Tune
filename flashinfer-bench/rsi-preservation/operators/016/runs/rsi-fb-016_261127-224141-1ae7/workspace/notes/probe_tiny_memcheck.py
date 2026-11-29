import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def launch():
    sys.path.insert(0, str(ROOT))
    import torch

    from kernel import run

    device = torch.device("cuda")
    q = torch.full((6, 32, 128), 0.125, device=device, dtype=torch.bfloat16)
    k = torch.full((6, 4, 128), 0.125, device=device, dtype=q.dtype)
    v = torch.full_like(k, 0.5)
    offsets = torch.tensor([0, 6], device=device, dtype=torch.int32)
    output = torch.empty_like(q)
    lse = torch.empty((6, 32), device=device, dtype=torch.float32)
    run(q.clone(), k.clone(), v.clone(), offsets.clone(), offsets.clone(),
        0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print("Tiny kernel synchronized", flush=True)


def memcheck():
    env = dict(os.environ, TRITON_DISABLE_LINE_INFO="0", TRITON_ALWAYS_COMPILE="1",
               TRITON_CACHE_DIR=str(ROOT / "__pycache__" / "tiny_memcheck"))
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1",
         sys.executable, "-B", str(Path(__file__).resolve()), "--launch"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, check=False,
    )
    fault = re.search(r"(?m)^========= .*Invalid __(?:global|shared)__.*\n"
                      r"(?:^========= .+\n)*", result.stdout)
    summary = re.search(r"(?m)^========= ERROR SUMMARY: (\d+) errors?\b.*", result.stdout)
    passed = (
        result.returncode == 0
        and "Tiny kernel synchronized" in result.stdout.splitlines()
        and summary is not None
        and summary[1] == "0"
    )
    if fault:
        print(fault[0].rstrip())
    elif not passed:
        print("\n".join(result.stdout.splitlines()[-12:]))
    if summary and (fault or passed):
        print(summary[0])
    print("PROBE PASS max_diff=n/a" if passed else "PROBE FAIL max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
