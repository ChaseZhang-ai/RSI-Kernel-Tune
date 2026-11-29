"""Launch the exact installed seed with the card's real inputs, without an oracle."""

import hashlib
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"
PRIORITY = ("wl10", "wl11", "wl13")
EXPECTED_CTAS = (48, 6, 8, 1, 136, 34, 316, 79, 32508, 2032, 24766, 1548, 256, 64)


def run_workloads(scope):
    stage = "import"
    workload = scope
    try:
        sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
        import kernel
        import leaderboard as card
        import torch
        import triton
        from triton.compiler.compiler import CompiledKernel

        stage = "device initialization"
        device = torch.device("cuda:0")
        capability = torch.cuda.get_device_capability(device)
        print(f"{scope} cc={capability} torch={torch.__version__} "
              f"CUDA={torch.version.cuda} triton={triton.__version__}", flush=True)

        stage = "card metadata"
        views = card.workload_views(card.load_problem())
        if scope != "group":
            views = [view for view in views if view["_wl_name"] == scope]
        if len(views) != (len(EXPECTED_CTAS) if scope == "group" else 1):
            raise ValueError(f"Unexpected workload count for {scope}: {len(views)}")

        launch_metadata = CompiledKernel.launch_metadata
        launches = []

        def observe_launch(compiled, grid, stream, *args):
            nonlocal stage
            stage = "launch"
            launches.append((compiled, tuple(grid)))
            return launch_metadata(compiled, grid, stream, *args)

        for view in views:
            workload = view["_wl_name"]
            stage = "card input allocation"
            random.seed(card.SOL_SEED)
            torch.manual_seed(card.SOL_SEED)
            torch.cuda.manual_seed_all(card.SOL_SEED)
            inputs = card.gen_inputs(view, device)
            outputs = card.allocate_outputs(view, device)
            torch.cuda.synchronize(device)

            launches.clear()
            stage = "dispatch/lowering"
            with patch.object(CompiledKernel, "launch_metadata", observe_launch):
                kernel.run(*inputs, *outputs)
            stage = "synchronize"
            torch.cuda.synchronize(device)

            stage = "launch metadata"
            if len(launches) != 1:
                print(f"{workload} launches={len(launches)}, expected 1", flush=True)
                return False
            compiled, grid = launches[0]
            constants = compiled.src.constants
            names = compiled.src.fn.arg_names
            rows, warps, vector, full = (
                constants[(names.index(name),)] for name in ("ROWS", "WARPS", "VECTOR", "FULL")
            )
            batch = inputs[0].shape[0]
            tail = "full" if full else "masked"
            # The metadata hook sees the supplied grid, with implicit unit dimensions.
            grid += (1,) * (3 - len(grid))
            print(f"{workload} b={batch} grid={grid} r/w/v={rows}/{warps}/{vector} "
                  f"{tail} regs={compiled.n_regs} spill={compiled.n_spills} "
                  f"smem={compiled.metadata.shared}", flush=True)

            if batch <= 512:
                expected_tile = (4, 2, 16)
            elif batch <= 4096:
                expected_tile = (8, 4, 16)
            elif batch <= 131072:
                expected_tile = (32, 2, 8)
            else:
                expected_tile = (16, 4, 8)
            expected_grid = (EXPECTED_CTAS[int(workload[2:])], 1, 1)
            expected_full = workload not in ("wl9", "wl11")
            if (grid != expected_grid or (rows, warps, vector) != expected_tile
                    or compiled.metadata.num_warps != warps
                    or bool(full) != expected_full):
                print(f"{workload} launch metadata mismatch: expected grid={expected_grid} "
                      f"tile={expected_tile} full={expected_full}, "
                      f"compiled num_warps={compiled.metadata.num_warps}", flush=True)
                return False
    except Exception:
        print(f"{workload} failed at {stage}", flush=True)
        raise
    return True


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"Seed hash mismatch: {digest}", flush=True)
        return 1

    if len(sys.argv) == 2:
        if run_workloads(sys.argv[1]):
            return 0
        print("PROBE FAIL max_diff=n/a", flush=True)
        return 1

    print(f"seed_sha256={digest} priority={','.join(PRIORITY)} group={len(EXPECTED_CTAS)}",
          flush=True)
    for scope in (*PRIORITY, "group"):
        child = subprocess.run([sys.executable, "-B", __file__, scope], cwd=ROOT, timeout=120)
        if child.returncode:
            return 1
    print("PROBE PASS max_diff=n/a", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
