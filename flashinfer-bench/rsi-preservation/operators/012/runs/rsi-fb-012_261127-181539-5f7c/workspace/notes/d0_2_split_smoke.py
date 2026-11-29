"""Check half-width split allocation and the terminal split's handoff."""

import ctypes
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


TILE = 64
TARGET_SMS = 148
RECORD_WORDS = 136


class RecordLaunch:
    def __init__(self, jit, launches):
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.jit[grid](*args, **kwargs)
            self.launches.append((grid, args, compiled))
            return compiled

        return launch


def cuda_metrics(compiled):
    driver = ctypes.CDLL("libcuda.so.1")
    get_attr = driver.cuFuncGetAttribute
    occupancy = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
    get_attr.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p)
    occupancy.argtypes = (
        ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
    )
    static = ctypes.c_int()
    blocks = ctypes.c_int()
    dynamic = compiled.metadata.shared
    threads = compiled.metadata.num_warps * 32
    if get_attr(ctypes.byref(static), 1, compiled.function):
        raise RuntimeError("Could not query static shared memory")
    if occupancy(ctypes.byref(blocks), compiled.function, threads, dynamic):
        raise RuntimeError("Could not query CTA residency")
    return static.value, dynamic, blocks.value


def smoke(label, args, outputs, split_cap):
    launches = []
    with patch.multiple(
        kernel,
        _split=RecordLaunch(kernel._split, launches),
        _merge=RecordLaunch(kernel._merge, launches),
    ):
        kernel.run(*args, *outputs)
    torch.cuda.synchronize(args[0].device)

    batch, heads, _ = args[0].shape
    tokens = args[4].numel()
    slots = tokens // TILE + batch
    actual_grids = [entry[0] for entry in launches]
    if actual_grids != [(slots, args[1].shape[2]), (batch, heads)]:
        print(f"{label} unexpected grids {actual_grids}", file=sys.stderr)
        return False
    (_, split_args, split), (_, merge_args, merge) = launches
    scratch = split_args[5]
    overflow = (tokens + TILE - 1) // TILE > split_cap
    passed = (
        split_args[7:] == (split_cap, batch, TILE, RECORD_WORDS, overflow)
        and merge_args[1] is scratch
        and merge_args[4:6] == (split_cap, TILE)
        and merge_args[7] == RECORD_WORDS
        and scratch.shape == (slots, heads, RECORD_WORDS)
        and scratch.dtype == torch.float32
        and scratch.nbytes == slots * heads * RECORD_WORDS * 4
    )
    print(f"{label} grids={actual_grids} scratch_bytes={scratch.nbytes} "
          f"continuation_enabled={overflow}", file=sys.stderr)
    for name, compiled in (("producer", split), ("merge", merge)):
        static, dynamic, residency = cuda_metrics(compiled)
        meta = compiled.metadata
        passed &= (static + dynamic <= 48 * 1024 and meta.tmem_size == 0
                   and meta.num_warps == 4 and meta.num_stages == 1
                   and compiled.n_spills == 0 and residency >= 3)
        print(f"{label} {name} smem_static={static} smem_dynamic={dynamic} "
              f"regs={compiled.n_regs} spills={compiled.n_spills} "
              f"resident_ctas_per_sm={residency}", file=sys.stderr)
    return passed


def terminal_fixture(device, split_cap):
    batch, heads, groups, width = 64, 32, 4, 128
    tail = 37
    first = (split_cap + 1) * TILE + tail
    total = first + 101
    dtype = torch.bfloat16
    q = torch.zeros((batch, heads, width), device=device, dtype=dtype)
    k = torch.zeros((total, 1, groups, width), device=device, dtype=dtype)
    v = torch.zeros_like(k)
    indptr = torch.tensor([0, first] + [total] * (batch - 1),
                          device=device, dtype=torch.int32)
    indices = torch.arange(total - 1, -1, -1, device=device, dtype=torch.int32)
    # Reverse page order. The final 37 tokens of row zero carry weight 8.
    q[0, :, 0] = 1
    k[101:101 + tail, 0, :, 0] = 3
    v[101:101 + tail] = 128
    v[:101] = 3
    output = torch.full_like(q, float("nan"))
    lse = torch.full((batch, heads), float("nan"), device=device, dtype=torch.float32)
    args = (q, k, v, indptr, indices, math.log(2))
    launched = smoke("terminal", args, (output, lse), split_cap)

    weight_sum = first - tail + 8 * tail
    expected_output = torch.zeros_like(output)
    expected_output[0] = 128 * 8 * tail / weight_sum
    expected_output[1] = 3
    expected_lse = torch.tensor([math.log2(weight_sum), math.log2(101)], device=device)
    output_error = (output.float() - expected_output.float()).abs().amax().item()
    lse_error = (lse[:2] - expected_lse[:, None]).abs().amax().item()
    empty = torch.isneginf(lse[2:]).all().item()
    errors = (output_error, lse_error)
    error = max(errors) if all(map(math.isfinite, errors)) else math.inf
    return launched and empty, error


def main():
    device = torch.device("cuda")
    split_cap = min(TARGET_SMS, torch.cuda.get_device_properties(device).multi_processor_count)
    names = {"wl18", "wl19", "wl20"}
    cases = {p["_wl_name"]: p for p in workload_views(load_problem()) if p["_wl_name"] in names}
    passed = set(cases) == names
    with patch.dict(os.environ, {"FK_TARGET_SMS": str(TARGET_SMS)}):
        for label, problem in cases.items():
            args = gen_inputs(problem, device)
            outputs = allocate_outputs(problem, device)
            passed &= smoke(label, args, outputs, split_cap)
        terminal_ok, error = terminal_fixture(device, split_cap)

    smoke_ok = passed and terminal_ok
    tail_ok = error <= 1e-4
    print(f"PROBE {'PASS' if smoke_ok else 'FAIL'} max_diff=n/a")
    print(f"PROBE {'PASS' if tail_ok else 'FAIL'} max_diff={error}")
    return 0 if smoke_ok and tail_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
