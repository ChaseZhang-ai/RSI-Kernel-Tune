"""Certify the M1 packed-stage change against the seed-depth B200 control."""
import hashlib
import math
import random
import socket
import statistics
from pathlib import Path

from probe_m0_routes import LaunchRecorder

import torch
import triton

import kernel
from leaderboard import (
    BASIS_CUPTI, _protocol, _time_once, allocate_outputs, choose_timer,
    clock_state, gen_inputs, load_problem, workload_views,
)

ROUTES = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
BUCKET = 4096
PAIRS = 8


def smoke(args):
    launches = []
    original = {name: getattr(kernel, name) for name in ROUTES}
    for name, function in original.items():
        setattr(kernel, name, LaunchRecorder(function, launches))
    try:
        kernel.run(*args)
        torch.cuda.synchronize()
    finally:
        for name, function in original.items():
            setattr(kernel, name, function)
    assert len(launches) == (1 if args[0].shape[0] else 0), launches
    return launches[0] if launches else None


def report_lowering(label, launch, expected_stages):
    compiled, grid = launch
    metadata = compiled.metadata
    assert compiled.name == "_packed", compiled.name
    assert metadata.num_stages == expected_stages, metadata
    ir = compiled.asm["ttgir"]
    assert "ttng.tc_gen5_mma " in ir, "packed route lost TCGEN05"
    binary = hashlib.sha256(compiled.asm["cubin"]).hexdigest()[:12]
    print(f"{label} {compiled.name} {binary} grid={grid} stages={metadata.num_stages} "
          f"warps={metadata.num_warps} shared_bytes={metadata.shared}")
    for line in ir.splitlines():
        if "ttg.local_alloc" in line or "ttg.async_copy_global_to_local" in line:
            print(f"  {line.strip()}")
    return grid, metadata.num_warps, ir


def paired_timings(case, timer, inputs, outputs, device, control, trial):
    results = []
    proto = _protocol(case)
    for pair in range(PAIRS):
        readings = {}
        order = (("control", control), ("trial", trial))
        if pair % 2:
            order = order[::-1]
        for label, config in order:
            kernel._PACKED_CONFIGS[BUCKET] = config
            readings[label] = _time_once(
                case["suite"], timer, kernel.run, inputs, outputs, device,
                warmup=proto["warmup"], iters=proto["iters"], seed=proto["seed"] + pair,
            )
            assert math.isfinite(readings[label]) and readings[label] > 0, readings
        control_ms, trial_ms = readings["control"], readings["trial"]
        print(f"{case['_wl_name']} pair={pair + 1} first={order[0][0]} "
              f"control_ms={control_ms:.6f} trial_ms={trial_ms:.6f} "
              f"speedup={control_ms / trial_ms:.6f}", flush=True)
        results.append(math.log(control_ms / trial_ms))
    return results


def paired_ci(by_case):
    rng = random.Random(0)
    draws = sorted(
        statistics.mean(statistics.mean(rng.choices(pairs, k=len(pairs))) for pairs in by_case)
        for _ in range(10000)
    )
    point = statistics.mean(statistics.mean(pairs) for pairs in by_case)
    return tuple(math.exp(x) for x in (point, draws[250], draws[9749]))


def main():
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name(device)
    clocks = clock_state()
    source_hash = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    assert "B200" in gpu, gpu
    assert clocks.startswith("locked sm=1500 mem=3996 (read "), clocks

    problem = load_problem()
    timer, basis = choose_timer(problem["suite"])
    assert basis == BASIS_CUPTI and timer in ("cupti", "upstream"), (timer, basis)
    print(f"host={socket.gethostname()} kernel_sha256={source_hash} gpu={gpu} triton={triton.__version__} "
          f"col_stride={kernel._HAS_TMEM_COL_STRIDE} clocks={clocks} timer={timer} basis={basis}")

    trial = kernel._PACKED_CONFIGS[BUCKET]
    assert trial[2] == 2, trial
    control = (*trial[:2], 3, *trial[3:])
    views = workload_views(problem)
    targeted = []
    routes = set()
    try:
        empty_q = torch.empty((0, 32, 128), device=device, dtype=torch.bfloat16)
        empty_kv = torch.empty((0, 4, 128), device=device, dtype=torch.bfloat16)
        offsets = torch.zeros((2,), device=device, dtype=torch.int32)
        empty_lse = torch.empty((0, 32), device=device, dtype=torch.float32)
        assert smoke((empty_q, empty_kv, empty_kv, offsets, offsets, 1.0, empty_q, empty_lse)) is None
        print("Empty query returned without launching")
        for case in views:
            inputs = gen_inputs(case, device)
            outputs = allocate_outputs(case, device)
            launch = smoke((*inputs, *outputs))
            assert launch is not None, case["_wl_name"]
            compiled, grid = launch
            routes.add(compiled.name)
            print(f"{case['_wl_name']} smoke {compiled.name} grid={grid} "
                  f"stages={compiled.metadata.num_stages}", flush=True)
            if inputs[0].shape[0] >= BUCKET and compiled.name == "_packed":
                targeted.append(case)
        if not kernel._HAS_TMEM_COL_STRIDE:
            assert routes == set(ROUTES) - {"_gluon_long"}, routes
            print("_gluon_long N/A on this compiler")
        assert targeted, "no frozen workload dispatches to the highest packed bucket"
        print(f"Smoke completed {len(views)}/{len(views)} full-card launches")
        for case in targeted:
            inputs = gen_inputs(case, device)
            args = (*inputs, *allocate_outputs(case, device))
            kernel._PACKED_CONFIGS[BUCKET] = control
            c_grid, c_warps, c_ir = report_lowering(
                case["_wl_name"] + " control", smoke(args), 3,
            )
            kernel._PACKED_CONFIGS[BUCKET] = trial
            t_grid, t_warps, t_ir = report_lowering(
                case["_wl_name"] + " trial", smoke(args), 2,
            )
            assert (c_grid, c_warps) == (t_grid, t_warps)
            assert c_ir != t_ir, "no difference in lowered TTGIR"
        print("PROBE PASS max_diff=n/a", flush=True)

        timings = []
        for case in targeted:
            inputs = gen_inputs(case, device)
            outputs = allocate_outputs(case, device)
            timings.append(paired_timings(case, timer, inputs, outputs, device, control, trial))
        point, lo, hi = paired_ci(timings)
        print(f"Equal-case geometric mean speedup={point:.6f} paired 95% CI=[{lo:.6f}, {hi:.6f}]")
        print(f"PROBE {'PASS' if lo > 1.0 else 'FAIL'} max_diff=n/a")
    finally:
        kernel._PACKED_CONFIGS[BUCKET] = trial


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"M1 certificate check failed: {exc}")
        print("PROBE FAIL max_diff=n/a")
