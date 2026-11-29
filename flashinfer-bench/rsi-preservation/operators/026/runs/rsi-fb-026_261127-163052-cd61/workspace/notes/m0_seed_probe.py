"""Smoke and inspect the staged RMSNorm seed on every card workload."""

import random
from unittest.mock import patch

import torch
from triton.compiler.compiler import CompiledKernel

import leaderboard as lb


# batch: (expected resolved grid, threads per block, register ceiling)
EXPECTED = {
    7: ((7, 7, 1), 512, 32),
    1: ((1, 14, 1), 512, 32),
    32: ((32, 4, 1), 512, 32),
    18: ((18, 4, 1), 512, 32),
    539: ((539, 1, 1), 256, 56),
    14521: ((14521, 1, 1), 128, 80),
    11949: ((11949, 1, 1), 128, 80),
    64: ((64, 2, 1), 512, 32),
}


def trace_kernels(call):
    if not lb._cupti_python():
        return [name for name, _, _ in lb._profile(call)]

    from cupti import cupti

    with lb._cupti_collect(cupti, [cupti.ActivityKind.CONCURRENT_KERNEL]) as records:
        call()
        torch.cuda.synchronize()
    return [name for name, _, _ in records]


def main():
    lb._apply_b200_memory_cap()
    problem = lb.load_problem()
    candidate, _ = lb._impl(problem, "kernel")
    eager, custom_inputs = lb.reference_callables(problem)
    random.seed(lb.SOL_SEED)
    torch.manual_seed(lb.SOL_SEED)

    launches = []
    original_launch_metadata = CompiledKernel.launch_metadata

    def record_launch(compiled, grid, stream, *args):
        launches.append((tuple(grid), compiled))
        return original_launch_metadata(compiled, grid, stream, *args)

    passed = True
    seen = set()
    for view in lb.workload_views(problem):
        inputs = lb.gen_inputs(view, "cuda", custom_inputs_fn=custom_inputs)
        outputs = lb.allocate_outputs(view, "cuda")
        batch = inputs[0].shape[0]
        seen.add(batch)
        expected_grid, expected_threads, register_ceiling = EXPECTED[batch]

        candidate(*inputs, *outputs)
        torch.cuda.synchronize()
        eager(*inputs)
        torch.cuda.synchronize()

        launches.clear()
        with patch.object(CompiledKernel, "launch_metadata", record_launch):
            candidate_kernels = trace_kernels(lambda: candidate(*inputs, *outputs))
        eager_kernels = trace_kernels(lambda: eager(*inputs))

        label = view["_wl_name"]
        counts = f"candidate={len(candidate_kernels)} eager={len(eager_kernels)}"
        if len(launches) != 1 or len(candidate_kernels) != 1:
            print(f"{label} batch={batch} smoke=complete {counts} launch_records={len(launches)}")
            passed = False
            continue

        launch_grid, compiled = launches[0]
        # Triton exposes the grid before padding omitted CUDA dimensions.
        grid = launch_grid + (1,) * (3 - len(launch_grid))
        meta = compiled.metadata
        block = (meta.num_warps * meta.target.warp_size, 1, 1)
        print(f"{label} batch={batch} smoke=complete {counts} grid={grid} block={block} "
              f"regs={compiled.n_regs} spills={compiled.n_spills} shared_B={meta.shared}")
        checks = {
            "kernel_name": compiled.name in candidate_kernels[0],
            "eager_count": len(eager_kernels) > 1,
            "grid": grid == expected_grid,
            "block": block == (expected_threads, 1, 1),
            "registers": 0 < compiled.n_regs <= register_ceiling,
            "spills": compiled.n_spills == 0,
            "shared": 0 <= meta.shared <= 48 * 1024,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            print(f"{label} failed_checks={failed} compiled_name={compiled.name!r} "
                  f"activity_name={candidate_kernels[0]!r}")
            passed = False

    if seen != EXPECTED.keys():
        print(f"workload_coverage observed={sorted(seen)} expected={sorted(EXPECTED)}")
        passed = False
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
