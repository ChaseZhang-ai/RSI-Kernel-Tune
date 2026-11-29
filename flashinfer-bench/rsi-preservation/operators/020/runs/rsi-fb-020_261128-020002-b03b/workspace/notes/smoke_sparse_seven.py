"""Memcheck submission 106686's dispatch for the workload missed by 107841.

The candidate keeps this dispatch and changes only the long-sequence row tile
from 32 to 64. Offline compilation of both 64-row projections emitted native
E4M3 MMA with 128/256 tensor-memory columns, 74,264/156,216 bytes of dynamic
shared memory, and 238/254 registers per thread for up/down respectively.
"""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = "b8f4f012-a32e-4356-b4e1-7665b3d598af"
SMOKE_MARKER = "seven-token launch synchronized"


def launch():
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import leaderboard
    from kernel import run

    card = leaderboard.load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    view = next(entry for entry in leaderboard.workload_views(card)
                if entry["workload"]["uuid"] == WORKLOAD)
    device = torch.device("cuda")
    torch.manual_seed(leaderboard.SOL_SEED)
    inputs = leaderboard.gen_inputs(view, device)
    outputs = leaderboard.allocate_outputs(view, device)
    with torch.no_grad():
        run(*inputs, *outputs)
    torch.cuda.synchronize()
    print(SMOKE_MARKER, flush=True)


def memcheck():
    env = dict(os.environ)
    env["TRITON_DISABLE_LINE_INFO"] = "0"
    env["TRITON_CACHE_DIR"] = str(ROOT / "notes" / ".sparse-seven-triton-cache")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        ["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "86",
         sys.executable, str(Path(__file__).resolve()), "--launch"],
        env=env, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines = result.stdout.splitlines()
    summary = [line for line in lines if "ERROR SUMMARY" in line]
    passed = (result.returncode == 0 and SMOKE_MARKER in lines
              and any("ERROR SUMMARY: 0 errors" in line for line in summary))
    if not passed:
        for i, line in enumerate(lines):
            if "Invalid " in line and line.startswith("========="):
                for fault_line in lines[i:]:
                    print(fault_line)
                    if fault_line.strip() == "=========":
                        break
                break
        else:
            print("\n".join(lines[-20:]))
    for line in summary:
        print(line)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        memcheck()
