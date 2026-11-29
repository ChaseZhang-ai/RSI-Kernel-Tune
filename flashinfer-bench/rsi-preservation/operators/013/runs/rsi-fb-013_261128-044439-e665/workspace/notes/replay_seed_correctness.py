"""Run the frozen card judge in fresh processes for the official B200 failures."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c"
REPLAY_ORDER = (12, 9, 33, 39, 1, 7, 26, 41)
CRASH_MARKERS = ("cuda_error_launch_failed", "illegal memory access", "unspecified launch failure")


def judge(name):
    with TemporaryDirectory(prefix=".replay-triton-", dir=ROOT) as cache:
        env = dict(
            os.environ, FK_LB_WORKLOAD_SCOPE=name, TRITON_CACHE_DIR=cache,
            RSI_B200_MEMORY_CAP_BYTES="180000000000", PYTHONDONTWRITEBYTECODE="1",
        )
        completed = subprocess.run(
            [sys.executable, "eval/bench.py", "--mode", "correctness"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace",
        )
    _, marker, report = completed.stdout.rpartition("=== JSON ===")
    if completed.returncode or not marker:
        detail = " ".join(completed.stdout.splitlines()[-5:])[-550:]
        return False, None, f"process exit={completed.returncode} {detail}"
    result, _ = json.JSONDecoder().raw_decode(report.lstrip())
    if result.get("workload_scope", {}).get("rep") != name:
        return False, None, "card judge did not report the requested workload"
    verdict = result["correctness"]
    max_abs = verdict.get("max_abs")
    if not isinstance(max_abs, (int, float)) or not math.isfinite(max_abs):
        max_abs = None
    error = " ".join(str(verdict.get("error") or "").split())[-550:]
    return verdict["pass"], max_abs, f"{verdict['status']} {error}".rstrip()


def main():
    seed = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if seed != SEED_SHA256:
        print(f"Unexpected seed SHA-256 {seed}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return
    print(f"Seed {seed} matches official submission 107707 (0.814879 SOL, 44/48 timed).", flush=True)
    print("Submission 107804 (0.782132 SOL, 43/48 timed) also reported RUNTIME_ERROR on wl12.", flush=True)
    manifest = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    workloads = {entry["index"]: entry for entry in manifest["group"]}
    passed = 0
    errors = []
    for index in REPLAY_ORDER:
        entry = workloads[index]
        ok, max_abs, detail = judge(entry["name"])
        print(f"{entry['name']} {entry['workload']['uuid']} {detail}", flush=True)
        if ok:
            passed += 1
            if max_abs is not None:
                errors.append(max_abs)
        if any(marker in detail.lower() for marker in CRASH_MARKERS):
            break
    print(f"Scoped frozen-card correctness {passed}/{len(REPLAY_ORDER)}", flush=True)
    if passed == len(REPLAY_ORDER) and len(errors) == passed:
        print(f"PROBE PASS max_diff={max(errors)}", flush=True)
    else:
        print("PROBE FAIL max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
