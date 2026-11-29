"""Validate the official seed on the priority workload through the DPS entry."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "2686d9d2a4cf13114fd6f47d63c36952398dbeed2ecde12d55e12f742fdfbd00"
PRIORITY = "wl5"


def smoke(batch, width):
    sys.path.insert(0, str(ROOT))
    import torch
    import kernel

    launched = []
    original = kernel._rmsnorm

    class ObserveLaunch:
        def __getitem__(self, grid):
            launcher = original[grid]

            def launch(*args, **kwargs):
                compiled = launcher(*args, **kwargs)
                launched.append((grid, kwargs["num_warps"], compiled))
                return compiled

            return launch

    print(f"{PRIORITY} stage=input allocation", file=sys.stderr, flush=True)
    device = torch.cuda.current_device()
    limit = int(os.environ.get("RSI_B200_MEMORY_CAP_BYTES", "180000000000"))
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), device)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    hidden_states = torch.ones((batch, width), **opts)
    weight = torch.ones((width,), **opts)
    output = torch.empty_like(hidden_states)
    stream = torch.cuda.current_stream()
    stream.synchronize()

    kernel._rmsnorm = ObserveLaunch()
    try:
        print(f"{PRIORITY} stage=DPS dispatch and launch", file=sys.stderr, flush=True)
        kernel.run(hidden_states, weight, output)
        print(f"{PRIORITY} stage=stream synchronization", file=sys.stderr, flush=True)
        stream.synchronize()
    finally:
        kernel._rmsnorm = original

    footprint = [(grid, warps) for grid, warps, _ in launched]
    if footprint != [((batch,), 4)]:
        print(f"{PRIORITY} unexpected Triton launch footprint {footprint}", file=sys.stderr)
        return False
    compiled = launched[0][2]
    shared = getattr(getattr(compiled, "metadata", None), "shared", None)
    registers = getattr(compiled, "n_regs", None)
    print(f"{PRIORITY} synchronized _rmsnorm grid={footprint[0][0]} warps=4 "
          f"shared_bytes={shared} registers_per_thread={registers}", file=sys.stderr)
    return True


def scoped_correctness():
    print(f"{PRIORITY} stage=board correctness", file=sys.stderr, flush=True)
    result = subprocess.run(
        ["bash", "gpu_entry.sh", "correctness"],
        cwd=ROOT,
        env={**os.environ, "FK_LB_WORKLOAD_SCOPE": PRIORITY},
        stdout=subprocess.PIPE,
        text=True,
    )
    _, marker, payload = result.stdout.partition("\n=== JSON ===\n")
    if result.returncode or not marker:
        print(result.stdout, file=sys.stderr)
        print(f"{PRIORITY} board command exit={result.returncode}", file=sys.stderr)
        return False
    report, _ = json.JSONDecoder().raw_decode(payload.lstrip())
    verdict = report["correctness"]
    scope = report.get("workload_scope", {}).get("rep")
    print(f"{PRIORITY} board scope={scope} status={verdict.get('status')} "
          f"error={verdict.get('error')}", file=sys.stderr)
    return scope == PRIORITY and verdict["pass"] is True and verdict["status"] == "PASSED"


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"Seed digest mismatch: {digest}", file=sys.stderr)
        return False
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    workload = next(row["workload"] for row in card["group"] if row["name"] == PRIORITY)
    batch = workload["axes"]["batch_size"]
    width = card["definition"]["axes"]["hidden_size"]["value"]
    print(f"{PRIORITY} uuid={workload['uuid']} shape=({batch},{width}) seed_sha256={digest}",
          file=sys.stderr, flush=True)
    return smoke(batch, width) and scoped_correctness()


if __name__ == "__main__":
    print(f"PROBE {'PASS' if main() else 'FAIL'} max_diff=n/a")
