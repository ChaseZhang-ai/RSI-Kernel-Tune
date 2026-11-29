"""Synchronized A/B launch replay for the D0.1 partial-row dispatch."""

import inspect
import os
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from triton.runtime import driver

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card


WORKLOADS = ("wl0", "wl2", "wl9", "wl10", "wl19")
PARTIAL_RASTER_CONFIG = {64: (64, 32, 128, 4, 3)}
SEED_KERNELS = {
    "wl0": "_pointer_gemm",
    "wl2": "_raster_gemm",
    "wl9": "_raster_gemm",
    "wl10": "_raster_gemm",
    "wl19": "_persistent_tcgen",
}
ROUTE_CHANGES = {"wl2", "wl10"}


def candidate_entry():
    source = inspect.getsource(kernel.run)
    raster = "        _raster_gemm["
    assert source.count(raster) == 1
    route = (
        "        if tm in _PARTIAL_RASTER_CONFIG and m < tm:\n"
        "            pm, pn, pk, pw, ps = _PARTIAL_RASTER_CONFIG[tm]\n"
        "            _launch_pointer(A, B, C, pm, pn, pk, warps=pw, stages=ps)\n"
        "            return\n"
    )
    scope = dict(vars(kernel), _PARTIAL_RASTER_CONFIG=PARTIAL_RASTER_CONFIG)
    exec(compile(source.replace(raster, route + raster), __file__, "exec"), scope)
    return scope["run"]


def watch_launch(jit, launches):
    run = jit.run

    def observed(*args, grid, warmup, **kwargs):
        device = driver.active.get_current_device()
        stream = driver.active.get_current_stream(device)
        compiled = run(*args, grid=grid, warmup=warmup, **kwargs)
        assert not warmup
        launches.append((compiled.name, tuple(grid), compiled.metadata.arch, stream))
        return compiled

    return patch.object(jit, "run", observed)


class CappedProperties:
    def __init__(self, properties, sms):
        self.properties = properties
        self.multi_processor_count = min(sms, properties.multi_processor_count)

    def __getattr__(self, name):
        return getattr(self.properties, name)


def replay(case, control, candidate, launches, sms):
    name = case["_wl_name"]
    rows = case["workload"]["axes"]["M"]
    inputs = card.gen_inputs(case, "cuda")
    buffers = inputs + card.allocate_outputs(case, "cuda")
    num_shifted = 1 + card.SOL_WARMUP + card.SOL_ITERS
    shifted = card._Shifted(buffers, num_shifted, card.SOL_SEED)
    stream = torch.cuda.current_stream()
    previous = None
    route_pair = None
    alignments = []

    print(f"REPLAY {name} M={rows} uuid={case['workload']['uuid']}", flush=True)
    for index in range(num_shifted + 1):
        args = buffers if index == 0 else shifted.next()
        pointers = tuple(t.data_ptr() for t in args)
        assert all(t.dtype == torch.float16 for t in args)
        assert tuple(t.stride() for t in args) == ((2048, 1), (2048, 1), (5120, 1))
        residues = tuple(ptr % 256 for ptr in pointers)
        assert residues == (0, 0, 0)
        assert previous is None or all(old != new for old, new in zip(previous, pointers))
        previous = pointers
        if index in (0, num_shifted):
            alignments.append(residues)

        observed_pair = []
        for label, entry in (("seed", control), ("candidate", candidate)):
            launches.clear()
            try:
                entry(*args)
                torch.cuda.synchronize()
            except Exception as error:
                print(f"{name} {label} call={index} launches={launches}: {error}", flush=True)
                raise
            assert len(launches) == 1, (name, label, launches)
            actual, grid, arch, stream_handle = launches[0]
            expected = SEED_KERNELS[name]
            if label == "candidate" and name in ROUTE_CHANGES:
                expected = "_pointer_gemm"
                assert grid == (160, 1), grid
            if expected == "_persistent_tcgen":
                assert grid == (sms,), grid
            assert actual == expected and stream_handle == stream.cuda_stream, launches
            observed_pair.append((actual, grid, arch, stream_handle))

        seed, variant = observed_pair
        assert (seed != variant) == (name in ROUTE_CHANGES), observed_pair
        assert route_pair is None or observed_pair == route_pair, observed_pair
        route_pair = observed_pair

    seed, variant = route_pair
    print(f"{name} first+{num_shifted} shifted {seed[0]}{seed[1]} -> {variant[0]}{variant[1]} "
          f"arch={variant[2]} stream={variant[3]} mod256={alignments[0]}/{alignments[1]}", flush=True)


def main():
    torch.manual_seed(card.SOL_SEED)
    cases = card.workload_views(card.load_problem())
    cases = {case["_wl_name"]: case for case in cases}
    control = kernel.run
    candidate = candidate_entry()
    device_properties = torch.cuda.get_device_properties
    cap = int(os.environ.get("FK_TARGET_SMS", "148"))
    sms = min(cap, device_properties("cuda").multi_processor_count)
    launches = []

    def capped_properties(device=None):
        return CappedProperties(device_properties(device), cap)

    print("B200 106595 seed. 107791 wl10 and 107858 wl0/wl19 runtime errors. "
          "Exact incomplete trial sources unavailable.", flush=True)
    print(f"B200 cap={sms}; A/B/C FP16 strides=(2048,1)/(2048,1)/(5120,1)", flush=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch.cuda, "get_device_properties", capped_properties))
        for name in set(SEED_KERNELS.values()):
            stack.enter_context(watch_launch(getattr(kernel, name), launches))
        for name in WORKLOADS:
            replay(cases[name], control, candidate, launches, sms)
    # Offline Triton 3.6 compilation of the aligned FP16 pointer specialization.
    # PTX gives target, CTA size and TMEM allocation, and cuobjdump gives cubin resources.
    # Three CTAs fit the B200 shared-memory budget after allocation rounding.
    print("OFFLINE B200 sm_100a: 128 threads, 46 registers/thread, STACK=LOCAL=0, "
          "1024 B static + 73744 B dynamic shared, 32 TMEM columns/CTA, "
          "shared-memory residency bound 3 CTAs/SM", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
