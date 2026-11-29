"""Check the unmodified seed on the seven reported official cases."""

import hashlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ("wl18", "wl23", "wl22", "wl8", "wl21", "wl19", "wl7")


def check_workload(name):
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import kernel
    import leaderboard as card

    device = torch.device("cuda", torch.cuda.current_device())
    card._apply_b200_memory_cap()
    views = card.workload_views(card.load_problem())
    view = next(view for view in views if view["_wl_name"] == name)
    m = view["workload"]["axes"]["M"]
    branch = "unselected"
    stage = "before-input"
    completed = 0
    attempts = 0
    native = kernel._native
    staged = kernel._staged_launch

    def observe_native(a, b, c, variant):
        nonlocal branch
        branch = f"native-{variant}"
        return native(a, b, c, variant)

    def observe_staged(a, b, c):
        nonlocal branch
        branch = "staged-64" if a.shape[0] <= 9216 else "staged-128"
        return staged(a, b, c)

    def run(a, b, c):
        nonlocal stage, completed, attempts
        attempts += 1
        stage = "entry"
        stream = torch.cuda.current_stream(a.device)
        kernel.run(a, b, c)
        stage = "active-stream-sync"
        stream.synchronize()
        completed += 1
        stage = "card-judge"

    print(f"{name} M={m} checking on CC={torch.cuda.get_device_capability(device)}", flush=True)
    with patch.object(kernel, "_native", observe_native), patch.object(
        kernel, "_staged_launch", observe_staged
    ):
        verdict, _ = card.sol_correctness(view, run, True, device)

    status = verdict["status"]
    print(f"{name} M={m} {branch} sync={completed}/{attempts} judge={status} stage={stage}")
    if verdict.get("error"):
        print(f"{name} detail={' '.join(verdict['error'].split())[:350]}")

    passed = verdict["pass"] and completed == attempts == card.SOL_ROUNDS
    diff = verdict["max_abs"] if verdict["checks"] else "n/a"
    result = "PASS" if passed else "FAIL"
    print(f"PROBE {result} max_diff={diff}")


def main():
    if len(sys.argv) == 2:
        check_workload(sys.argv[1])
        return

    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"seed source_sha256={source_hash}", flush=True)
    for name in PRIORITY:
        try:
            child = subprocess.run(
                [sys.executable, "-u", __file__, name],
                timeout=120,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"{name} process timed out before completing its launch check")
            print("PROBE FAIL max_diff=n/a")
            continue
        if child.returncode:
            print(f"{name} process exited with status {child.returncode}")
            print("PROBE FAIL max_diff=n/a")
    print(f"seed source_sha256={source_hash}", flush=True)


if __name__ == "__main__":
    main()
