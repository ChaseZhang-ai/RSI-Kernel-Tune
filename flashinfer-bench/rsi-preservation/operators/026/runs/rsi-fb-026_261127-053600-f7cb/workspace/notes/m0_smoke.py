"""Check launch completion, geometry, and register budgets for the RMSNorm seed."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card


EXPECTED = {
    "wl0": (kernel._small, (7, 7, 1), 16),
    "wl1": (kernel._small, (1, 14, 1), 16),
    "wl2": (kernel._small, (32, 4, 1), 16),
    "wl3": (kernel._small, (18, 4, 1), 16),
    "wl4": (kernel._medium, (539, 1, 1), 8),
    "wl5": (kernel._large, (14521, 1, 1), 4),
    "wl6": (kernel._large, (11949, 1, 1), 4),
    "wl7": (kernel._small, (64, 2, 1), 16),
}

REGISTER_CEILINGS = {
    kernel._small: 32,
    kernel._medium: 56,
    kernel._large: 80,
}


def cuda_kernels(call, cupti):
    if cupti is None:
        return [None] * len(card._profile(call))

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    register_callbacks = cupti.activity_register_callbacks
    metadata = []

    def register_with_metadata(request, complete):
        def save(activities):
            activities = list(activities)
            for act in activities:
                if act.kind == kind:
                    metadata.append(tuple(getattr(act, field, None) for field in (
                        "grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z",
                        "registers_per_thread", "static_shared_memory", "dynamic_shared_memory",
                    )))
            complete(activities)

        return register_callbacks(request, save)

    # Keep the card's activity collector and retain the launch fields it discards.
    with patch.object(cupti, "activity_register_callbacks", register_with_metadata):
        with card._cupti_collect(cupti, [kind]) as events:
            call()
            torch.cuda.synchronize()
    if len(events) != len(metadata):
        raise RuntimeError("CUPTI launch metadata and kernel activity counts differ")
    return metadata


def verify_workload(view, reference, custom_inputs, device, cupti):
    name = view["_wl_name"]
    jit, expected_grid, expected_warps = EXPECTED[name]
    inputs = card.gen_inputs(view, device, custom_inputs)
    outputs = card.allocate_outputs(view, device)

    def candidate():
        kernel.run(*inputs, *outputs)

    def eager():
        reference(*inputs)

    candidate()
    torch.cuda.synchronize()
    eager()
    torch.cuda.synchronize()

    launch_records = []
    run_jit = jit.run

    def record_launch(*args, grid, **kwargs):
        compiled = run_jit(*args, grid=grid, **kwargs)
        resolved = tuple(grid)
        launch_records.append((resolved + (1,) * (3 - len(resolved)), compiled))
        return compiled

    with patch.object(jit, "run", record_launch):
        candidate_kernels = cuda_kernels(candidate, cupti)
    eager_kernels = cuda_kernels(eager, cupti)
    counts_ok = len(candidate_kernels) == 1 and len(eager_kernels) >= 2
    if len(candidate_kernels) != 1 or len(launch_records) != 1:
        print(f"{name}: smoke=ok kernel_count={len(candidate_kernels)} "
              f"eager_kernel_count={len(eager_kernels)} launch_records={len(launch_records)}")
        return False

    resolved_grid, compiled = launch_records[0]
    record = candidate_kernels[0]
    source = "triton"
    grid = resolved_grid
    block = (32 * compiled.metadata.num_warps, 1, 1)
    if record is not None and None not in record[:6]:
        grid, block, source = record[:3], record[3:6], "cupti"
    regs = compiled.n_regs
    spills = compiled.n_spills
    activity_regs = None
    shared = compiled.metadata.shared
    if record is not None:
        activity_regs = record[6]
        if None not in record[7:]:
            shared = sum(record[7:])

    warps = compiled.metadata.num_warps
    reg_ceiling = REGISTER_CEILINGS[jit]
    regs_per_warp = 256 * ((regs + 7) // 8)
    resources_ok = (0 < regs <= reg_ceiling and spills == 0
                    and (activity_regs is None or activity_regs == regs)
                    and warps * regs_per_warp <= 65536 and 0 <= shared <= 48 * 1024)
    geometry_ok = (grid == expected_grid and resolved_grid == expected_grid
                   and block == (32 * expected_warps, 1, 1) and warps == expected_warps)
    print(f"{name}: smoke=ok kernel_count={len(candidate_kernels)} "
          f"eager_kernel_count={len(eager_kernels)} grid={grid} block={block} "
          f"src={source} regs_per_thread={regs} reg_ceiling={reg_ceiling} "
          f"activity_regs_per_thread={activity_regs} n_spills={spills} "
          f"local_B_per_thread={4 * spills} shared_B={shared} resources_ok={resources_ok}")
    return counts_ok and geometry_ok and resources_ok


def main():
    cupti = None
    if card._cupti_python():
        from cupti import cupti

    card._apply_b200_memory_cap()
    device = torch.device("cuda")
    problem = card.load_problem()
    reference, custom_inputs = card.reference_callables(problem)
    views = card.workload_views(problem)
    if [view["_wl_name"] for view in views] != list(EXPECTED):
        raise RuntimeError("The card workloads differ from the M0 workload group")
    with torch.no_grad():
        results = [verify_workload(view, reference, custom_inputs, device, cupti) for view in views]
    print(f"PROBE {'PASS' if all(results) else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
