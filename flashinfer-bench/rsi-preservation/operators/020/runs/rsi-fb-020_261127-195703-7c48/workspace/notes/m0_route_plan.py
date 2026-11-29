"""Check the M0 route plan and projection gather with a CPU recount."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import gen_inputs, load_problem, workload_views


@triton.jit
def _gather_projection_rows(Counts, Plan, Tiles, Tokens, Rows, Gathered,
                            T, M: tl.constexpr, COL_TILES: tl.constexpr):
    # This is the row lookup at the start of both seed projections.
    flat = tl.program_id(0)
    tile = flat // COL_TILES
    if tile >= tl.load(Plan + 64):
        return
    if flat % COL_TILES == 0:
        expert = tl.load(Tiles + tile)
        tile_start = tl.load(Plan + 32 + expert)
        count = tl.load(Counts + expert)
        row_start = tl.load(Plan + expert)
        lane = tl.arange(0, M)
        local_row = (tile - tile_start) * M + lane
        valid = local_row < count
        row = row_start + local_row
        route_slot = expert * T + local_row
        token = tl.load(Tokens + route_slot, valid, -1)
        tl.store(Rows + tile * M + lane, tl.where(valid, row, -1))
        tl.store(Gathered + tile * M + lane, token)


class ProjectionGather:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(_a, _a_scale, _b, _b_scale, counts, plan, tiles, tokens,
                   _mixture, _out, t, capacity, m, n, _k, down, _stages,
                   _swap, *, num_warps):
            assert n == (7168 if down else 4096)
            col_tiles = n // 128
            tile_capacity = (capacity + m - 1) // m + 32
            assert capacity == 8 * t and tiles.numel() == tile_capacity
            assert grid == (tile_capacity * col_tiles,)
            rows = torch.full((tile_capacity, m), -1, device=tokens.device,
                              dtype=torch.int32)
            gathered = torch.full_like(rows, -1)
            _gather_projection_rows[grid](counts, plan, tiles, tokens, rows,
                                          gathered, t, m, col_tiles,
                                          num_warps=num_warps)
            self.launches.append((down, m, counts, plan, tiles, tokens, rows, gathered))

        return launch


class RouteWithSentinels:
    def __init__(self, route):
        self.route = route

    def __getitem__(self, grid):
        def launch(logits, bias, counts, tokens, *args, **kwargs):
            tokens.fill_(-1)
            return self.route[grid](logits, bias, counts, tokens, *args, **kwargs)

        return launch


class SkipStage:
    def __getitem__(self, _grid):
        def launch(*args, **kwargs):
            pass

        return launch


def check(logits, bias, local_start, routing_scale, expected_counts=None):
    gather = ProjectionGather()
    unused = torch.empty((0,), device=logits.device)
    with (
        patch.object(kernel, "_route", RouteWithSentinels(kernel._route)),
        patch.object(kernel, "_gemm", gather),
        patch.object(kernel, "_swiglu", SkipStage()),
        patch.object(kernel, "_finish", SkipStage()),
    ):
        kernel.run(logits, bias, *([unused] * 6), local_start, routing_scale, unused)

    assert [launch[0] for launch in gather.launches] == [False, True]
    _, m, counts, plan, tiles, tokens, rows, gathered = gather.launches[0]
    records = tokens.cpu().numpy()
    valid = records >= 0
    row_counts = valid.sum(axis=1)
    tile_counts = (row_counts + m - 1) // m
    assert np.array_equal(valid, np.arange(records.shape[1]) < row_counts[:, None])
    if expected_counts is not None:
        np.testing.assert_array_equal(row_counts, expected_counts)

    row_prefix = np.cumsum(row_counts) - row_counts
    tile_prefix = np.cumsum(tile_counts) - tile_counts
    expected_plan = np.r_[row_prefix, tile_prefix, tile_counts.sum(), row_counts.sum()]
    expected_tiles = np.repeat(np.arange(32), tile_counts)
    expected_rows = np.full(rows.shape, -1, dtype=np.int32)
    expected_tokens = np.full(gathered.shape, -1, dtype=np.int32)
    for expert in range(32):
        count = row_counts[expert]
        destination = slice(tile_prefix[expert], tile_prefix[expert] + tile_counts[expert])
        ids = records[expert, :count]
        assert np.all(ids < len(logits)) and np.unique(ids).size == count
        expected_rows[destination].flat[:count] = row_prefix[expert] + np.arange(count)
        expected_tokens[destination].flat[:count] = ids

    comparisons = [
        (counts.cpu().numpy(), row_counts),
        (plan.cpu().numpy(), expected_plan),
        (tiles[:len(expected_tiles)].cpu().numpy(), expected_tiles),
    ]
    for _, block_m, _, _, _, _, actual_rows, actual_tokens in gather.launches:
        assert block_m == m
        comparisons.extend([
            (actual_rows.cpu().numpy(), expected_rows),
            (actual_tokens.cpu().numpy(), expected_tokens),
        ])
    return max(float(np.max(np.abs(actual.astype(np.int64) - expected), initial=0))
               for actual, expected in comparisons)


def main():
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    routing_names = {"routing_logits", "routing_bias", "local_expert_offset",
                     "routed_scaling_factor"}
    definitions = problem["definition"]["inputs"]
    problem["definition"]["inputs"] = {
        name: spec for name, spec in definitions.items() if name in routing_names
    }
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    device = torch.device("cuda")
    errors = [check(*gen_inputs(views[name], device)) for name in ("wl3", "wl4", "wl8", "wl9")]

    logits = torch.full((80, 256), -10.0, device=device)
    logits[:, 32:40] = torch.arange(1, 9, device=device)
    bias = torch.zeros(256, device=device)
    expected = np.zeros(32, dtype=np.int32)
    errors.append(check(logits, bias, 0, 1.0, expected))
    logits[:33, 7] = 12.0
    expected[7] = 33
    errors.append(check(logits, bias, 0, 1.0, expected))
    max_diff = max(errors)
    verdict = "PASS" if max_diff == 0 else "FAIL"
    print(f"PROBE {verdict} max_diff={max_diff}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"Route or launch contract failed: {error}", file=sys.stderr)
        print("PROBE FAIL max_diff=n/a")
