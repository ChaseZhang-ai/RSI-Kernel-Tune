import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DONE = "wl0 launch synchronized"


def launch():
    sys.path.insert(0, str(ROOT))
    import torch
    from kernel import run

    q = torch.zeros((6, 32, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((6, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    offsets = torch.tensor([0, 6], device="cuda", dtype=torch.int32)
    output = torch.empty_like(q)
    lse = torch.empty((6, 32), device="cuda", dtype=torch.float32)
    run(q, k, v, offsets, offsets.clone(), 0.0883883461356163, output, lse)
    torch.cuda.synchronize()
    print(DONE, flush=True)


def memcheck():
    env = dict(os.environ)
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".wl0_memcheck_cache")
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines = result.stdout.splitlines()
    for index, line in enumerate(lines):
        if re.match(r"^=========\s+Invalid\b", line):
            for fault_line in lines[index:]:
                if fault_line.rstrip() == "=========" or not fault_line.startswith("========="):
                    break
                print(fault_line)
            break

    for line in lines:
        summary = re.match(r"^========= ERROR SUMMARY: (\d+) errors?\b", line)
        if summary:
            print(line)
            if int(summary[1]) > 0:
                print("PROBE FAIL max_diff=n/a")
                return
            if result.returncode == 0 and DONE in lines:
                print("PROBE PASS max_diff=n/a")
                return

    print("\n".join(lines[-30:]))
    raise SystemExit(result.returncode or 1)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
