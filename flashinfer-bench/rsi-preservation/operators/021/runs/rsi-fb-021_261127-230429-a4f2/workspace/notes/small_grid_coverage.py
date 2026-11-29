"""Verify D2.1's paired launch geometry under the B200 SM-count cap.

Official submission 106090 measured wl13 at 0.002624 ms. The same
workload returned RUNTIME_ERROR on submission 106726.
"""

import hashlib
import os
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA = "97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3"
SEED_CONFIG = (4, 2, 16)
CANDIDATE_CONFIGS = ((2, 1, 8), (1, 1, 4))
# Workload: (batch, seed grid, selected rows, selected grid).
CASES = {
    "wl13": (256, 64, 1, 256),
    "wl0": (192, 48, 1, 192),
    "wl7": (316, 79, 2, 158),
    "wl3": (4, 1, 4, 1),
}


def main():
    digest = hashlib.sha256((ROOT / "prior" / "submission.py").read_bytes()).hexdigest()
    if digest != SEED_SHA:
        raise RuntimeError(f"unexpected seed SHA-256 {digest}")

    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import triton

    from prior import submission as seed
    import leaderboard

    device = torch.device("cuda")
    physical_sms = torch.cuda.get_device_properties(device).multi_processor_count
    target_sms = min(physical_sms, int(os.environ.get("FK_TARGET_SMS", "148")))
    print(
        f"device={torch.cuda.get_device_name(device)} triton={triton.__version__} "
        f"physical_sms={physical_sms} target_sms={target_sms} seed_sha256={digest}",
        flush=True,
    )
    views = {
        view["_wl_name"]: view
        for view in leaderboard.workload_views(leaderboard.load_problem())
    }
    if views["wl13"]["workload"]["uuid"] != "d48fe9d2-1e43-418c-835c-0948ee76535b":
        raise RuntimeError("unexpected wl13 workload UUID")

    original_run = seed._rmsnorm.run
    launches = []

    def observe_launch(*args, grid, warmup, **kwargs):
        compiled = original_run(*args, grid=grid, warmup=warmup, **kwargs)
        launches.append((args[3:], grid, compiled))
        return compiled

    seed._rmsnorm.run = observe_launch

    def check_launch(name, batch, config, expected_grid):
        rows, warps, vector = config
        full = batch % rows == 0
        if len(launches) != 1:
            raise RuntimeError(f"{name}: observed {len(launches)} launches")
        args, grid, compiled = launches.pop()
        if (args, grid) != ((batch, rows, warps, vector, full), (expected_grid,)):
            raise RuntimeError(f"{name}: unexpected launch args={args} grid={grid}")

        meta = compiled.metadata
        regs = compiled.n_regs
        regs_per_warp = triton.cdiv(regs * 32, 256) * 256
        if (
            (meta.num_warps, meta.num_ctas) != (warps, 1)
            or regs > 255 or 2 * warps * regs_per_warp > 65536
            or compiled.n_spills != 0 or meta.shared != 0
            or getattr(meta, "tmem_size", 0) != 0
            or getattr(meta, "global_scratch_size", 0) != 0
        ):
            raise RuntimeError(f"{name}: unexpected resources regs={regs} metadata={meta}")
        print(
            f"{name} batch={batch} grid={grid[0]} threads={warps * 32} tile_rows={rows} "
            f"vector={vector} full={full} registers={regs} spills={compiled.n_spills} "
            f"shared={meta.shared}",
            flush=True,
        )

    def compare(name, tensors, batch, seed_grid, selected_rows, selected_grid):
        if tensors[0].shape[0] != batch:
            raise RuntimeError(f"{name}: unexpected batch {tensors[0].shape[0]}")
        seed.run(*tensors)
        torch.cuda.synchronize(device)
        check_launch(f"{name}/seed", batch, SEED_CONFIG, seed_grid)

        config = SEED_CONFIG
        if seed_grid < target_sms <= batch:
            config = next(cfg for cfg in CANDIDATE_CONFIGS if triton.cdiv(batch, cfg[0]) >= target_sms)
        rows, warps, vector = config
        grid = triton.cdiv(batch, rows)
        if (rows, grid) != (selected_rows, selected_grid):
            raise RuntimeError(f"{name}: unexpected selected tile/grid {(rows, grid)}")
        seed._rmsnorm[(grid,)](
            *tensors, batch, rows, warps, vector, batch % rows == 0, num_warps=warps,
        )
        torch.cuda.synchronize(device)
        check_launch(f"{name}/candidate", batch, config, selected_grid)

    for name, expected in CASES.items():
        torch.manual_seed(leaderboard.SOL_SEED)
        inputs = leaderboard.gen_inputs(views[name], device)
        outputs = leaderboard.allocate_outputs(views[name], device)
        compare(name, (*inputs, *outputs), *expected)

    # This extent reaches the cap only by launching the masked final two-row CTA.
    batch = 2 * target_sms - 1
    x = torch.zeros((batch, 128), device=device, dtype=torch.bfloat16)
    w = torch.ones((128,), device=device, dtype=torch.bfloat16)
    y = torch.empty_like(x)
    compare("odd_tail", (x, w, y), batch, triton.cdiv(batch, 4), 2, target_sms)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
