"""Check lowering and synchronized launches at the frozen workload shapes."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {"seed": ROOT / "prior/submission.py", "candidate": ROOT / "kernel.py"}
PRIORITY = ("wl10", "wl11", "wl13")


def smoke(source, cases):
    import torch

    spec = importlib.util.spec_from_file_location(f"smoke_{source}", SOURCES[source])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel_run = module._rmsnorm.run
    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)

    for case in cases:
        name = case["name"]
        workload = case["workload"]
        batch = workload["axes"]["batch_size"]
        config = "dispatch=unobserved"
        lowering, launch, error = "unrun", "unrun", "none"

        def lower(*args, grid, warmup, **kwargs):
            nonlocal config
            _, _, _, _, rows, warps, vector, full = args
            config = f"grid={grid[0]} rows={rows} warps={warps} vec={vector} full={int(full)}"
            # Use the entry point's real pointers and launch options for specialization.
            compiled = kernel_run(*args, grid=grid, warmup=True, **kwargs)
            if hasattr(compiled, "result"):
                compiled = compiled.result()
            if compiled is None:
                raise RuntimeError("Triton did not return a compiled specialization")
            return compiled

        try:
            x = torch.randn((batch, 128), device=device, dtype=torch.bfloat16)
            w = torch.randn((128,), device=device, dtype=torch.bfloat16)
            y = torch.empty_like(x)
            torch.cuda.synchronize(device)
            lowering = "FAIL"
            with patch.object(module._rmsnorm, "run", lower):
                module.run(x, w, y)
            if config == "dispatch=unobserved":
                raise RuntimeError("no kernel selected")
            lowering = "PASS"
            launch = "FAIL"
            module.run(x, w, y)
            torch.cuda.synchronize(device)
            launch = "PASS"
        except Exception as exc:
            lines = str(exc).strip().splitlines()
            error = f"{type(exc).__name__}: {lines[-1] if lines else ''}"

        print(
            f"{source} {name} {workload['uuid']} batch={batch} {config} "
            f"cc={major}.{minor} lowering={lowering} launch+sync={launch} error={error}",
            flush=True,
        )
        if launch != "PASS":
            return 1
    return 0


def main(group):
    others = [case["name"] for case in group if case["name"] not in PRIORITY]
    jobs = [("candidate", others)]
    # Separate processes keep a priority-case CUDA failure from masking any other case.
    jobs.extend((source, [name]) for name in PRIORITY for source in SOURCES)
    counts = dict.fromkeys(SOURCES, 0)
    for source, names in jobs:
        print(f"Checking {source} {','.join(names)}", flush=True)
        result = subprocess.run([sys.executable, "-B", __file__, source, *names], cwd=ROOT)
        if result.returncode == 0:
            counts[source] += len(names)
        else:
            print(f"{source} {','.join(names)} child_exit={result.returncode}", flush=True)

    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("FK_JOB_ID", "runner-log")
    print(f"job={job} clocks={os.environ.get('LB_CLOCK_STATE', 'unreported')}")
    for source, path in SOURCES.items():
        expected = len(group) if source == "candidate" else len(PRIORITY)
        print(f"{source} sha256={hashlib.sha256(path.read_bytes()).hexdigest()} "
              f"lowered_and_synchronized={counts[source]}/{expected}")
    passed = counts["candidate"] == len(group) and counts["seed"] == len(PRIORITY)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    group = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())["group"]
    if len(sys.argv) > 1:
        source, *names = sys.argv[1:]
        sys.exit(smoke(source, [case for case in group if case["name"] in names]))
    main(group)
