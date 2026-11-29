"""Run the unchanged card judge on the two exact-CSR seed replay fixtures."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "6188a4876296420fd9bf3afa10789fce3ffb4ab3d0b0e8c5e98f6ead8f5e8c12"
REPLAYS = (
    ("wl37", "f4367b30-b3e2-4e11-8554-e10602245b1d", 107429),
    ("wl46", "1c3743b9-d48e-453a-a023-9b52b1b73989", 107813),
)


def replay(name, uuid, submission, scratch):
    env = {
        **os.environ,
        "FK_LB_WORKLOAD_SCOPE": name,
        "PYTHONDONTWRITEBYTECODE": "1",
        "TRITON_CACHE_DIR": scratch,
        "TMPDIR": scratch,
    }
    print(f"{name} {uuid}, official submission {submission}", file=sys.stderr, flush=True)
    result = subprocess.run(
        [sys.executable, "eval/bench.py", "--mode", "correctness"],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        _, marker, payload = result.stdout.rpartition("\n=== JSON ===\n")
        if not marker:
            raise ValueError("missing judge JSON")
        report = json.JSONDecoder().raw_decode(payload.lstrip())[0]
        correctness = report["correctness"]
        if correctness["status"] in ("COMPILE_ERROR", "RUNTIME_ERROR"):
            raise RuntimeError(correctness.get("error", correctness["status"]))
        difference = correctness.get("max_diff")
        passed = (
            result.returncode == 0
            and report["workload_scope"]["rep"] == name
            and correctness["status"] == "PASSED"
            and correctness["pass"] is True
            and isinstance(difference, (int, float))
            and math.isfinite(difference)
            and 0 <= difference <= 1_000
        )
    except (KeyError, ValueError, TypeError, RuntimeError):
        print(result.stdout[-4_000:], file=sys.stderr, flush=True)
        raise
    if not passed:
        print(result.stdout[-4_000:], file=sys.stderr, flush=True)
    if not isinstance(difference, (int, float)) or not math.isfinite(difference):
        difference = "n/a"
    verdict = "PASS" if passed else "FAIL"
    return f"PROBE {verdict} max_diff={difference}"


if __name__ == "__main__":
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_SHA
    with TemporaryDirectory(prefix=".seed-replay-", dir=ROOT) as scratch:
        verdicts = [replay(name, uuid, submission, scratch) for name, uuid, submission in REPLAYS]
    print(*verdicts, sep="\n", flush=True)
