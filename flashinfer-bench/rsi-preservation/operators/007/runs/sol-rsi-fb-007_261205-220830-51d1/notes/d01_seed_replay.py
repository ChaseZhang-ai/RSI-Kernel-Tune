"""Locate the first failing stage of the archived GEMM on the active runtime."""

import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda"
CASES = (32, 24, 72, 40, 80)


def replay(arm, m):
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    stage = "setup"
    maximum = 0.0
    try:
        import torch
        import triton
        from triton.compiler.errors import CompilationError
        import leaderboard as card

        device = "cuda"
        view = next(
            v for v in card.workload_views(card.load_problem())
            if v["workload"]["axes"]["M"] == m
        )
        dists = importlib.metadata.packages_distributions().get("triton", [])
        providers = ",".join(f"{name}={importlib.metadata.version(name)}" for name in dists)
        print(
            f"arm={arm} M={m} uuid={view['workload']['uuid']} seed_sha256={SEED_SHA} "
            f"gpu={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()} "
            f"torch={torch.__version__} cuda={torch.version.cuda} "
            f"triton={triton.__version__} distributions={providers} module={triton.__file__}",
            flush=True,
        )
        if arm == "seed":
            from kernel import run
        else:
            def run(a, b, c):
                torch.mm(a, b.T, out=c)

        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        tol = card.sol_tolerance(view)
        (c,) = card.allocate_outputs(view, device)
        for trial in range(card.SOL_ROUNDS):
            stage = "setup"
            a, b = card.gen_inputs(view, device)
            c.fill_(float("nan"))
            torch.cuda.synchronize()
            stage = "dispatch"
            if trial == 0:
                print(f"enter_stage={stage}", flush=True)
            try:
                run(a, b, c)
            except CompilationError:
                stage = "lowering"
                raise
            stage = "synchronize"
            if trial == 0:
                print(f"enter_stage={stage}", flush=True)
            torch.cuda.synchronize()
            stage = "complete_write"
            unwritten = int(torch.isnan(c).sum().item())
            if unwritten:
                raise RuntimeError(f"round={trial} unwritten={unwritten}")
            stage = "correctness"
            ref = torch.mm(a.float(), b.float().T).to(c.dtype)
            stats, exceeds = card.sol_error_stats(c, ref, tol)
            maximum = max(maximum, stats["max_abs"])
            if exceeds:
                raise RuntimeError(f"round={trial} stats={stats}")

        stage = "cold_l2_cupti"
        print(f"enter_stage={stage}", flush=True)
        ms = card._time_once(
            view["suite"], "cupti", run, [a, b], [c], device,
            warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED,
        )
        if not math.isfinite(ms) or ms <= 0:
            raise RuntimeError(f"invalid timing {ms}")
        print(f"replay=complete max_abs={maximum} cold_l2_cupti_ms={ms}", flush=True)
        print(f"PROBE PASS max_diff={maximum}", flush=True)
        return 0
    except Exception:
        print(f"first_failure={stage} max_abs_through_correctness={maximum}", flush=True)
        traceback.print_exc()
        diff = maximum if stage in ("correctness", "cold_l2_cupti") else "n/a"
        print(f"PROBE FAIL max_diff={diff}", flush=True)
        return 1


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA:
        print(f"seed_hash_mismatch={digest}", flush=True)
        print("PROBE FAIL max_diff=n/a")
        return

    env = dict(os.environ, TRITON_ALWAYS_COMPILE="1")
    for m in CASES:
        for repeat in (1, 2):
            for arm in ("seed", "library"):
                print(f"replay_start arm={arm} M={m} repeat={repeat}", flush=True)
                try:
                    result = subprocess.run(
                        [sys.executable, "-u", __file__, arm, str(m)],
                        env=env,
                        timeout=75,
                        check=False,
                    )
                    if result.returncode not in (0, 1):
                        print(f"replay_exit={result.returncode}", flush=True)
                        print("PROBE FAIL max_diff=n/a", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"watchdog_expired arm={arm} M={m} repeat={repeat}", flush=True)
                    print("PROBE FAIL max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(replay(sys.argv[1], int(sys.argv[2])))
    main()
