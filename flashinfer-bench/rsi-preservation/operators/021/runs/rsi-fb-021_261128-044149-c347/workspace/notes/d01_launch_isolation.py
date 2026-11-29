"""Check the authorized RMSNorm seed against the card's launch inputs."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"
PRIORITY = ("wl6", "wl12", "wl13")


class LaunchCapture:
    def __init__(self, kernel):
        self.kernel = kernel
        self.lower_only = True

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.grid = grid
            self.tile = args[4:]
            if self.lower_only:
                self.compiled = self.kernel.warmup(*args, grid=grid, **kwargs)
            else:
                self.compiled = self.kernel[grid](*args, **kwargs)

        return launch


def alignment(tensor):
    addr = tensor.data_ptr()
    return addr & -addr


def smoke(name):
    phase = "imports"
    try:
        import hashlib
        import random

        sys.path.insert(0, str(ROOT / "eval"))
        import leaderboard as card
        import torch
        import triton

        phase = "candidate import"
        path = ROOT / "kernel.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != SEED_SHA256:
            raise RuntimeError("kernel.py does not match the official control")
        run = card.load_entry(path, "run")
        launch = LaunchCapture(run.__globals__["_rmsnorm"])
        run.__globals__["_rmsnorm"] = launch

        phase = "card allocation"
        problem = next(w for w in card.workload_views(card.load_problem()) if w["_wl_name"] == name)
        device = "cuda"
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        torch.cuda.manual_seed_all(card.SOL_SEED)
        args = card.gen_inputs(problem, device) + card.allocate_outputs(problem, device)
        torch.cuda.synchronize()
        target = triton.runtime.driver.active.get_current_target()
        print(
            f"{name} {problem['workload']['uuid']} {target} Triton {triton.__version__} "
            f"tensors={[(tuple(t.shape), t.stride(), str(t.dtype), alignment(t)) for t in args]}",
            flush=True,
        )

        phase = "Triton lowering"
        run(*args)
        meta = launch.compiled.metadata
        print(f"{name} grid={launch.grid} tile={launch.tile} shared={meta.shared}", flush=True)

        phase = "synchronized first launch"
        launch.lower_only = False
        run(*args)
        torch.cuda.synchronize()
        regs = launch.compiled.n_regs
        warps = meta.num_warps
        tmem = getattr(meta, "tmem_size", 0) or 0
        phase = "compiled resource check"
        registers_per_cta = ((regs + 7) // 8) * 8 * 32 * warps
        if not (regs <= 255 and registers_per_cta <= 65536 and warps * 32 <= 1024
                and meta.shared <= 227 * 1024 and meta.num_ctas == 1 and tmem == 0):
            raise RuntimeError(f"resource bounds exceeded: {meta}, registers={regs}")

        phase = "shifted pool allocation"
        calls = card.SOL_WARMUP + card.SOL_ITERS + 1
        pool = card._Shifted(args, calls, card.SOL_SEED)
        min_alignment = [alignment(t) for t in args]
        for call in range(calls):
            phase = f"shifted input preparation {call}"
            shifted = pool.next()
            torch.cuda.synchronize()
            min_alignment = [min(a, alignment(t)) for a, t in zip(min_alignment, shifted)]
            phase = f"synchronized shifted launch {call}"
            run(*shifted)
            torch.cuda.synchronize()

        print(f"{name} arch={target.arch} grid={launch.grid[0]} tile={launch.tile} "
              f"regs={regs} shared={meta.shared} tmem={tmem} align={min_alignment} calls={calls + 1}",
              flush=True)
        return 0
    except Exception as exc:
        traceback.print_exc()
        message = str(exc).strip().partition("\n")[0]
        print(f"{name} phase={phase} {type(exc).__name__}: {message}", flush=True)
        return 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return smoke(sys.argv[2])
    if len(sys.argv) == 2:
        result = smoke(sys.argv[1])
        print(f"PROBE {'FAIL' if result else 'PASS'} max_diff=n/a {sys.argv[1]}")
        return result

    problem = json.loads((ROOT / "eval" / "leaderboard" / "problem.json").read_text())
    names = [group["name"] for group in problem["group"]]
    ordered = [*PRIORITY, *(name for name in names if name not in PRIORITY)]
    results = []
    with tempfile.TemporaryDirectory(prefix="d01_", dir=Path(__file__).resolve().parent) as scratch:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TMPDIR=scratch,
                   TRITON_CACHE_DIR=str(Path(scratch) / "triton"))
        for name in ordered:
            try:
                child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", name],
                                       env=env, text=True, capture_output=True, timeout=90)
                print(child.stdout, end="", flush=True)
                if child.stderr:
                    print(child.stderr, end="", flush=True)
                detail = child.stdout.strip().splitlines()[-1] if child.stdout.strip() else f"rc={child.returncode}"
                results.append((name, child.returncode, detail))
            except subprocess.TimeoutExpired as exc:
                partial = (exc.stdout or b"").decode(errors="replace").strip()
                print(partial, flush=True)
                results.append((name, 1, f"{name} timed out after {exc.timeout}s"))

    print("B200 107784 (0.584153, wl6) and 107871 (0.555174, wl12/wl13): exact sources unavailable.")
    print("B200 106241 (0.64291, 14/14): hash-verified control. Probe checks launch completion only.")
    for name, result, detail in results:
        print(f"PROBE {'FAIL' if result else 'PASS'} max_diff=n/a {detail}")
    return int(any(result for _, result, _ in results))


if __name__ == "__main__":
    sys.exit(main())
