"""Smoke-test M1 and count visits under the seed and persistent GEMM grids."""

from contextlib import ExitStack
import os
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


@triton.jit
def _record_visit(A, AS, B, BS, Counts, Plan, Tiles, Tokens, Mixture, Visits,
                  T, CAP, tile, col_tile, M: tl.constexpr, N: tl.constexpr,
                  K: tl.constexpr, DOWN: tl.constexpr, STAGES: tl.constexpr,
                  SWAP: tl.constexpr):
    columns: tl.constexpr = N // 128
    capacity = tl.cdiv(CAP, M) + 32
    valid = (tile >= 0) & (tile < capacity) & (col_tile >= 0) & (col_tile < columns)
    slot = tl.where(valid, tile * columns + col_tile, capacity * columns)
    tl.atomic_add(Visits + slot, 1, sem="relaxed")


def instrument_dispatch():
    # Compile the actual dispatch body with a counted tile visit as its callee.
    original = kernel._gemm.fn
    namespace = dict(original.__globals__, _gemm_tile=_record_visit)
    return triton.jit(FunctionType(original.__code__, namespace, original.__name__))


class ObserveLaunch:
    def __init__(self, stage, launches):
        self.stage = stage
        self.launches = launches
        self.launcher = getattr(kernel, stage)

    def __getitem__(self, grid):
        def launch(*args, **knobs):
            compiled = self.launcher[grid](*args, **knobs)
            self.launches.append((self.stage, grid, args, knobs, compiled))
            return compiled

        return launch


def check_visits(name, dispatch, projection, route_counts, effective_sms):
    _, worker_grid, args, knobs, _ = projection
    rows, width = args[12:14]
    columns = width // 128
    capacity = triton.cdiv(args[11], rows) + 32
    active = sum(triton.cdiv(count, rows) for count in route_counts)
    live_pairs = active * columns
    seed_grid = (capacity * columns,)
    assert args[-1] is True and worker_grid == (4 * effective_sms,)
    assert args[6].numel() == capacity and active <= capacity

    visits = torch.empty((seed_grid[0] + 1,), device=args[5].device, dtype=torch.int32)
    expected = torch.zeros(visits.shape, dtype=torch.int32)
    expected[:live_pairs] = 1
    counted_args = (*args[:9], visits, *args[10:-1])
    errors = []
    visit_totals = []
    for grid, persistent in ((seed_grid, False), (worker_grid, True)):
        visits.zero_()
        dispatch[grid](*counted_args, persistent, **knobs)
        actual = visits.cpu()
        errors.append(float((actual - expected).abs().max().item()))
        visit_totals.append(f"{int(actual[:live_pairs].sum())}/"
                            f"{int(actual[live_pairs:].sum())}")

    direction = "down" if args[15] else "up"
    print(f"FACT {name} {direction} seed_grid={seed_grid[0]} worker_grid={worker_grid[0]} "
          f"live_tiles={active} live_pairs={live_pairs} "
          f"seed_live/outside={visit_totals[0]} worker_live/outside={visit_totals[1]} "
          f"max_diff={max(errors)}")
    return max(errors)


def check_workload(name, view, device, dispatch, effective_sms):
    stages = ("_clear", "_route", "_plan", "_gemm", "_swiglu", "_gemm", "_finish")
    inputs = gen_inputs(view, device)
    outputs = allocate_outputs(view, device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated = torch.cuda.memory_allocated(device)
    launches = []
    with ExitStack() as stack:
        for stage in dict.fromkeys(stages):
            stack.enter_context(patch.object(kernel, stage, ObserveLaunch(stage, launches)))
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize(device)

    assert tuple(launch[0] for launch in launches) == stages
    assert torch.cuda.max_memory_reserved(device) <= 180_000_000_000
    scratch = torch.cuda.max_memory_allocated(device) - allocated
    projections = [launch for launch in launches if launch[0] == "_gemm"]
    resources = []
    for stage, grid, _, _, compiled in launches:
        meta = compiled.metadata
        tensor_columns = getattr(meta, "tmem_size", 0) or 0
        assert 32 * meta.num_warps <= 1024 and meta.num_ctas == 1
        assert 0 < compiled.n_regs <= 255
        assert meta.shared <= 227 * 1024 and tensor_columns <= 512
        if stage == "_gemm":
            resources.append(f"{grid[0]}/{compiled.n_regs}/{meta.shared}/"
                             f"{tensor_columns}/{compiled.n_spills}")
    print(f"FACT {name} launch_complete stages={len(launches)} scratch_bytes={scratch} "
          f"gemm_grid/regs/shared/tmem/spills={','.join(resources)}")

    errors = []
    if name in ("wl3", "wl4"):
        for _, grid, args, _, _ in projections:
            assert args[-1] is False and grid == (args[6].numel() * (args[13] // 128),)
    else:
        route_counts = projections[0][2][4].tolist()
        errors.extend(check_visits(name, dispatch, p, route_counts, effective_sms)
                      for p in projections)
    if name == "wl8":
        _, plan_grid, plan_args, plan_knobs, _ = launches[2]
        counts, plan, tiles = (torch.empty_like(tensor) for tensor in plan_args[:3])
        empty, ragged = [0] * 32, [0] * 32
        ragged[7], ragged[31] = 33, 64
        for label, route_counts in (("empty", empty), ("ragged", ragged)):
            counts.copy_(torch.tensor(route_counts, dtype=torch.int32))
            kernel._plan[plan_grid](counts, plan, tiles, *plan_args[3:], **plan_knobs)
            for stage, grid, args, knobs, compiled in projections:
                edge_args = (*args[:4], counts, plan, tiles, *args[7:])
                edge = (stage, grid, edge_args, knobs, compiled)
                errors.append(check_visits(label, dispatch, edge, route_counts, effective_sms))
    return errors


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    device = torch.device("cuda")
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    effective_sms = max(1, min(device_sms, int(os.environ["FK_TARGET_SMS"])))
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    dispatch = instrument_dispatch()
    errors = []
    for name in ("wl3", "wl4", "wl8", "wl9"):
        errors.extend(check_workload(name, views[name], device, dispatch, effective_sms))
    print("PROBE PASS max_diff=n/a")
    max_diff = max(errors)
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"Dispatch or resource contract failed: {error}", file=sys.stderr)
        print("PROBE FAIL max_diff=n/a")
