"""Verify D1.1's paired full-tile launch and compiled weight reuse."""

import re
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"wl10": (396256, 24766, 12383), "wl8": (520128, 32508, 16254)}


def weight_loads(ptx):
    """Count static global load sites addressed through the second kernel argument."""
    weight_addresses = set()
    loads = []
    for line in ptx.splitlines():
        param = re.search(r"\bld\.param\.\w+\s+(%rd\d+),\s*\[\w+_param_1\]", line)
        if param:
            weight_addresses.add(param[1])
            continue

        load = re.search(r"\b(ld\.global[\w.]*)\s+[^;]*\[\s*(%rd\d+)", line)
        if load and load[2] in weight_addresses:
            loads.append(load[1])
            continue

        address = re.match(r"\s*[\w.]+\s+(%rd\d+),\s*([^;]+);", line)
        if address:
            inputs = set(re.findall(r"%rd\d+", address[2]))
            if inputs & weight_addresses:
                weight_addresses.add(address[1])
            else:
                weight_addresses.discard(address[1])
    return loads


def main():
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import triton

    import kernel
    import leaderboard

    device = torch.device("cuda")
    print(f"device={torch.cuda.get_device_name(device)} triton={triton.__version__}")
    views = {view["_wl_name"]: view for view in leaderboard.workload_views(leaderboard.load_problem())}
    original_run = kernel._rmsnorm.run
    launches = []

    def observe_launch(*args, grid, warmup, **kwargs):
        compiled = original_run(*args, grid=grid, warmup=warmup, **kwargs)
        launches.append((args[3:], grid, compiled))
        return compiled

    kernel._rmsnorm.run = observe_launch
    for name, (batch, seed_grid, candidate_grid) in TARGETS.items():
        torch.manual_seed(leaderboard.SOL_SEED)
        inputs = leaderboard.gen_inputs(views[name], device)
        outputs = leaderboard.allocate_outputs(views[name], device)
        if inputs[0].shape[0] != batch:
            raise RuntimeError(f"{name}: unexpected card batch")

        launches.clear()
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize(device)
        kernel._rmsnorm[(triton.cdiv(batch, 32),)](
            *inputs, *outputs, batch, 32, 4, 8, True, num_warps=4,
        )
        torch.cuda.synchronize(device)
        if len(launches) != 2:
            raise RuntimeError(f"{name}: expected two single-kernel calls, got {len(launches)} launches")

        for (args, grid, compiled), rows, expected_grid in zip(
            launches, (16, 32), (seed_grid, candidate_grid),
        ):
            if (args, grid) != ((batch, rows, 4, 8, True), (expected_grid,)):
                raise RuntimeError(f"{name}: unexpected launch args={args} grid={grid}")
            meta = compiled.metadata
            if (meta.num_warps, meta.num_ctas) != (4, 1):
                raise RuntimeError(f"{name}: unexpected launch resources {meta}")

            # Round to the warp's register allocation granularity and require two resident CTAs.
            registers_per_warp = triton.cdiv(compiled.n_regs * 32, 256) * 256
            if (
                compiled.n_regs > 255 or 2 * 4 * registers_per_warp > 65536
                or compiled.n_spills != 0 or meta.shared != 0
                or getattr(meta, "tmem_size", 0) != 0
                or getattr(meta, "global_scratch_size", 0) != 0
            ):
                raise RuntimeError(f"{name}: resource limit exceeded for {rows} rows")

            loads = weight_loads(compiled.asm["ptx"])
            if loads != ["ld.global.v4.b32"]:
                raise RuntimeError(f"{name}: expected one vector weight load site, got {loads}")
            print(
                f"{name} tile={rows} grid={grid[0]} warps=4 vector=8 full=True "
                f"weight_load_sites={len(loads)} registers={compiled.n_regs} "
                f"spills={compiled.n_spills} shared={meta.shared}",
                flush=True,
            )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
