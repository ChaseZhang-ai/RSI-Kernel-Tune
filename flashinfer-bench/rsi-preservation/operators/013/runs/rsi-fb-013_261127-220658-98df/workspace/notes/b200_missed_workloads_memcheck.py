"""Check memory accesses in the seed's launches for the four B200 misses."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "eval" / "leaderboard"
CASES = ("wl7", "wl31", "wl16", "wl28")


def launch_cases():
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(ROOT))
    from kernel import run

    group = json.loads((CARD / "problem.json").read_text())["group"]
    workloads = {entry["name"]: entry["workload"] for entry in group}
    torch.manual_seed(13)
    for name in CASES:
        workload = workloads[name]
        axes = workload["axes"]
        specs = workload["inputs"]
        batch, pages = axes["batch_size"], axes["num_pages"]
        metadata = load_file(str(CARD / specs["kv_indptr"]["path"]))
        indptr = metadata[specs["kv_indptr"]["tensor_key"]].cuda()
        indices = metadata[specs["kv_indices"]["tensor_key"]].cuda()
        q = torch.randn((batch, 32, 128), dtype=torch.bfloat16).cuda()
        k = torch.randn((pages, 1, 8, 128), dtype=torch.bfloat16).cuda()
        v = torch.randn((pages, 1, 8, 128), dtype=torch.bfloat16).cuda()
        output = torch.empty_like(q)
        lse = torch.empty((batch, 32), dtype=torch.float32, device=q.device)
        print(f"Launch {name} {workload['uuid']}", flush=True)
        run(q, k, v, indptr, indices, specs["sm_scale"]["value"], output, lse)
        torch.cuda.synchronize()
        print(f"Completed {name}", flush=True)


def report(log, returncode):
    lines = log.splitlines()
    completed = [line.split()[1] for line in lines if line.startswith("Completed ")]
    print("Completed workloads:", ", ".join(completed))
    launches = [line for line in lines if line.startswith("Launch ")]
    if launches:
        print(launches[-1])
    summaries = [line for line in lines if "ERROR SUMMARY:" in line]
    summary = summaries[-1] if summaries else ""
    errors = re.search(r"ERROR SUMMARY: (\d+) errors?", summary)

    fault_prefixes = ("Invalid __global__", "Invalid __shared__", "Program hit ")
    for start, line in enumerate(lines):
        if line.removeprefix("=========").lstrip().startswith(fault_prefixes):
            for detail in lines[start:]:
                if detail.strip() == "=========" or "ERROR SUMMARY:" in detail:
                    break
                print(detail)
            break

    if summary:
        print(summary)
    if errors and int(errors[1]) > 0:
        print("PROBE FAIL max_diff=n/a")
    elif errors and returncode == 0 and tuple(completed) == CASES:
        print("PROBE PASS max_diff=n/a")
    else:
        print(f"memcheck exit status {returncode}")
        print("\n".join(lines[-14:]))


def memcheck():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / ".triton-memcheck-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            "compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
            sys.executable, "-u", str(Path(__file__).resolve()), "--launch",
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    report(result.stdout, result.returncode)


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_cases()
    else:
        memcheck()
