"""Replay the singleton that returned RUNTIME_ERROR in B200 submission 106672."""

import math
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from triton.compiler.compiler import CompiledKernel


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import leaderboard as card


def check_launch(run, args, device):
    launches = []
    original = CompiledKernel.launch_metadata

    def observe(kernel, grid, stream, *arguments):
        # Triton versions may omit trailing unit dimensions from launch metadata.
        dimensions = tuple(grid)
        launches.append((kernel, dimensions + (1,) * (3 - len(dimensions))))
        return original(kernel, grid, stream, *arguments)

    with patch.object(CompiledKernel, "launch_metadata", observe):
        run(*args)
        torch.cuda.synchronize(device)

    valid = len(launches) == 1
    for kernel, grid in launches:
        meta = kernel.metadata
        threads = 32 * meta.num_warps
        tmem = getattr(meta, "tmem_size", 0) or 0
        scratch = getattr(meta, "global_scratch_size", 0) or 0
        registers = kernel.n_regs
        allocated_registers = threads * ((registers + 7) // 8) * 8
        print(
            f"kernel={kernel.name} grid={grid} threads={threads} cluster={meta.num_ctas} "
            f"registers_per_thread={registers} shared_bytes={meta.shared} "
            f"tmem_columns={tmem} scratch_bytes={scratch}",
            file=sys.stderr,
        )
        valid &= (
            kernel.name == "_rms_rows"
            and grid == (1, 4, 1)
            and threads == 256
            and meta.num_ctas == 1
            and 0 < registers <= 255
            and allocated_registers <= 65536
            and meta.shared <= 48 * 1024
            and tmem == scratch == 0
        )
    return valid


def main():
    problem = card.load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    uuid = "b8b3dda7-8959-4a11-bd6a-59863bc6fffc"
    view = next(v for v in card.workload_views(problem) if v["workload"]["uuid"] == uuid)
    print(f"B200 trial=106672 workload={view['_wl_name']} uuid={uuid}", file=sys.stderr)
    device = torch.device("cuda")
    run = card.load_entry(ROOT / problem["kernel_file"], problem["entry"])
    reference, custom_inputs = card.reference_callables(view)
    torch.manual_seed(card.SOL_SEED)
    for _ in range(card.SOL_ROUNDS):
        inputs = card.gen_inputs(view, device, custom_inputs_fn=custom_inputs)
    args = inputs + card.allocate_outputs(view, device)
    expected = reference(*inputs)

    valid = True
    worst = 0.0
    numerical_pass = True
    pool = card._Shifted(args, 2, card.SOL_SEED)
    pool_base = pool.next()
    for layout, operands in (("ordinary", args), ("shifted", pool.next())):
        for name, tensor in zip(("hidden_states", "weight", "output"), operands):
            alignment = tensor.data_ptr() % card.SOL_POOL_ALIGNMENT
            print(
                f"{layout} {name} shape={tuple(tensor.shape)} strides={tensor.stride()} "
                f"dtype={tensor.dtype} ptr_mod_{card.SOL_POOL_ALIGNMENT}={alignment}",
                file=sys.stderr,
            )
            valid &= alignment == 0
        if layout == "shifted":
            valid &= all(tensor.data_ptr() != base.data_ptr()
                         for tensor, base in zip(operands, pool_base))

        valid &= check_launch(run, operands, device)
        stats, exceeds = card.sol_error_stats(operands[-1], expected, card.sol_tolerance(view))
        print(f"{layout} judge={stats}", file=sys.stderr)
        diff = stats["max_abs"]
        if not math.isfinite(diff):
            worst = math.inf
        else:
            worst = max(worst, diff)
        numerical_pass &= not exceeds

    if not valid:
        print("PROBE FAIL max_diff=n/a")
    elif numerical_pass and math.isfinite(worst) and worst <= 1e3:
        print(f"PROBE PASS max_diff={worst}")
    else:
        print(f"PROBE FAIL max_diff={worst}")


if __name__ == "__main__":
    main()
