"""Check the provisioned D0.1 launch graph and the CSR tail and empty-row contract."""

import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import (
    allocate_outputs,
    gen_inputs,
    load_problem,
    sol_error_stats,
    sol_tolerance,
    workload_views,
)


class LaunchRecorder:
    def __init__(self, original, launches):
        self.original = original
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.original[grid]

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            metadata = compiled.metadata
            grid_xyz = grid + (1,) * (3 - len(grid))
            self.launches.append(
                (self.original.__name__, grid_xyz, metadata.num_warps,
                 metadata.num_stages, metadata.shared, compiled.n_spills)
            )
            return compiled

        return record


def check_launches(views):
    # Workloads collectively exercise all 14 active compiled specializations.
    # wl37 is the runtime-error regression from official B200 submission 107429.
    cases = {
        "wl0": ("_small", 16, 8192, None),
        "wl1": ("_decode", 1, 56576, None),
        "wl2": ("_decode", 7, 83968, (1, 16, 8)),
        "wl4": ("_decode", 13, 83968, (1, 16, 8)),
        "wl6": ("_decode", 20, 83968, (1, 16, 8)),
        "wl9": ("_decode", 43, 56576, (1, 16, 8)),
        "wl10": ("_decode", 30, 56576, (1, 16, 8)),
        "wl19": ("_decode", 129, 56576, (16, 16, 1)),
        "wl22": ("_decode", 91, 56576, (16, 16, 1)),
        "wl37": ("_decode", 439, 56576, (64, 16, 1)),
        "wl41": ("_decode", 651, 56576, (64, 16, 1)),
    }
    launches = []
    originals = {name: getattr(kernel, name) for name in ("_small", "_decode", "_merge")}
    for name, original in originals.items():
        setattr(kernel, name, LaunchRecorder(original, launches))

    passed = True
    try:
        for name, (reader, grid_x, shared, merge_grid) in cases.items():
            view = views[name]
            inputs = gen_inputs(view, "cuda")
            outputs = allocate_outputs(view, "cuda")
            launches.clear()
            kernel.run(*inputs, *outputs)
            torch.cuda.synchronize()
            expected = [(reader, (grid_x, 1, 1), 4, 3, shared, 0)]
            if merge_grid:
                one_pass = merge_grid[0] == 1
                expected.append(("_merge", merge_grid, 4, 1 if one_pass else 3,
                                 1024 if one_pass else 4096, 0))
            if launches != expected:
                print(f"{name}: expected {expected}, observed {launches}", file=sys.stderr)
                passed = False
            del inputs, outputs
    finally:
        for name, original in originals.items():
            setattr(kernel, name, original)

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


def check_csr_tail_and_empty_rows(view):
    device = "cuda"
    bf16 = torch.bfloat16
    q = torch.zeros((16, 16, 512), device=device, dtype=bf16)
    qp = torch.zeros((16, 16, 64), device=device, dtype=bf16)
    ckv = torch.tensor([40.0, 2.0, -3.0], device=device, dtype=bf16)
    ckv = ckv[:, None, None].expand(3, 1, 512).contiguous()
    kpe = torch.zeros((3, 1, 64), device=device, dtype=bf16)
    indptr = torch.tensor([0, 0, 65, 65] + [68] * 13, device=device, dtype=torch.int32)
    indices = torch.tensor([1] * 64 + [2] * 4, device=device, dtype=torch.int32)
    output = torch.full_like(q, math.nan)
    lse = torch.full((16, 16), math.nan, device=device, dtype=torch.float32)
    kernel.run(q, qp, ckv, kpe, indptr, indices, 0.125, output, lse)
    torch.cuda.synchronize()

    expected_output = torch.zeros_like(output)
    expected_output[1].fill_(125 / 65)
    expected_output[3].fill_(-3)
    expected_lse = torch.full_like(lse, -math.inf)
    expected_lse[1].fill_(math.log2(65))
    expected_lse[3].fill_(math.log2(3))
    empty = [0, 2, *range(4, 16)]
    empty_rows_pass = (torch.equal(output[empty], expected_output[empty])
                       and torch.equal(lse[empty], expected_lse[empty]))
    tol = sol_tolerance(view)
    out_stats, out_bad = sol_error_stats(output, expected_output, tol)
    lse_stats, lse_bad = sol_error_stats(lse, expected_lse, tol)
    max_diff = max(out_stats["max_abs"], lse_stats["max_abs"])
    passed = empty_rows_pass and not (out_bad or lse_bad)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}", flush=True)


if __name__ == "__main__":
    views = {view["_wl_name"]: view for view in workload_views(load_problem())}
    check_launches(views)
    check_csr_tail_and_empty_rows(views["wl19"])
