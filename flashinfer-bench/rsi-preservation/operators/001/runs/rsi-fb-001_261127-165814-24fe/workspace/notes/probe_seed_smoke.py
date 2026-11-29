"""Trace one synchronized DPS call per card workload and the alignment fallback."""

import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card


SEED_SHA256 = "e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d"
FLAGGED = "1602b8db-16e2-4d3f-b63d-68d4ee32e2cc"
# Expected kernel, grid width and preferred cluster width in the milestone.
EXPECTED = {
    "wl0": ("small", 12, 4),
    "wl1": ("small", 16, 4),
    "wl2": ("small", 68, 4),
    "wl3": ("small", 158, 1),
    "wl4": ("row_pair", 8127, 1),
    "wl5": ("row_pair", 6192, 1),
    "wl6": ("small", 128, 1),
    "wl6-offset": ("_unaligned_row", 64, 1),
}


def offset_tensor(tensor):
    return torch.empty(tensor.numel() + 1, dtype=tensor.dtype, device=tensor.device)[1:].view(tensor.shape)


def native_resources(fn, threads):
    driver = kernel.driver
    fields = driver.CUfunction_attribute

    def attr(name):
        return kernel._checked(driver.cuFuncGetAttribute(getattr(fields, name), fn))

    regs = attr("CU_FUNC_ATTRIBUTE_NUM_REGS")
    static_shared = attr("CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES")
    local_bytes = attr("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES")
    blocks = kernel._checked(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, threads, 0))
    return regs, static_shared, local_bytes, blocks


def b200_residency(regs, static_shared, dynamic_shared, threads, cluster, tmem):
    shared = static_shared + dynamic_shared
    assert 0 < regs <= 255 and 0 < threads <= 1024 and threads % 32 == 0
    assert static_shared <= 48 * 1024 and shared <= 227 * 1024
    assert 1 <= cluster <= 8 and tmem == 0
    warps = threads // 32
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    shared_per_cta = ((shared + 255) // 256) * 256
    shared_limit = (228 * 1024) // shared_per_cta if shared_per_cta else 32
    blocks = min(32, 64 // warps, 2048 // threads, 65536 // (regs_per_warp * warps), shared_limit)
    assert blocks >= 1
    return blocks


def smoke(view, device, arch, trace_file, *, offset=False):
    name = view["_wl_name"] + ("-offset" if offset else "")
    expected_kernel, grid, preferred = EXPECTED[name]
    workload = view["workload"]
    batch = workload["axes"]["batch_size"]
    inputs = card.gen_inputs(view, device)
    outputs = card.allocate_outputs(view, device)
    if offset:
        inputs = [offset_tensor(t).copy_(t) for t in inputs]
        outputs = [offset_tensor(t) for t in outputs]
    args = inputs + outputs
    assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in args)
    assert all(t.data_ptr() % 32 == (2 if offset else 0) for t in args)

    stream = torch.cuda.current_stream(device)
    stream.synchronize()
    print(f"{name} uuid={workload['uuid']} B={batch} path={expected_kernel} stage=lowering/module_load", flush=True)
    stage = "lowering/module_load"
    try:
        if offset:
            compiled = kernel._unaligned_row.warmup(*args, grid=(batch,), num_warps=4)
            # Accessing the launcher loads the JIT module before entering the trace.
            assert callable(compiled.run)
        else:
            context = kernel._checked(kernel.driver.cuCtxGetCurrent())
            _, small, pair = kernel._compile(*arch, int(context))
            native = small if expected_kernel == "small" else pair

        stage = "profiler startup"
        with patch.object(kernel, "_launch_attributes", wraps=kernel._launch_attributes) as launch_attributes:
            with profile(activities=[ProfilerActivity.CUDA]) as trace:
                stage = "dispatch"
                kernel.run(*args)
                stage = "synchronize"
                stream.synchronize()
                print(f"{name} stage=synchronized", flush=True)
                stage = "profiler teardown"
            stage = "launch trace"
            if offset:
                launch_attributes.assert_not_called()
            else:
                launch_attributes.assert_called_once_with(preferred)
                ids = kernel.driver.CUlaunchAttributeID
                attrs = kernel._launch_attributes(preferred)
                assert attrs[0].id == ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
                assert tuple(getattr(attrs[0].value.clusterDim, k) for k in "xyz") == (1, 1, 1)
                if preferred > 1:
                    assert attrs[1].id == ids.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION
                    dims = attrs[1].value.preferredClusterDim
                    assert (dims.x, dims.y, dims.z) == (preferred, 1, 1)

        trace.export_chrome_trace(str(trace_file))
        events = json.loads(trace_file.read_text())["traceEvents"]
        launches = [ev for ev in events if ev.get("cat") == "kernel"]
        assert len(launches) == 1, [ev["name"] for ev in launches]
        launch = launches[0]
        footprint = launch["args"]
        assert launch["name"] == expected_kernel, launch["name"]
        assert footprint["grid"] == [grid, 1, 1], footprint
        assert footprint["block"] == [128, 1, 1], footprint

        stage = "resource metadata"
        if offset:
            regs = compiled.n_regs
            static_shared = 0
            dynamic_shared = compiled.metadata.shared
            local_bytes = compiled.n_spills * 4
            tmem = getattr(compiled.metadata, "tmem_size", 0) or 0
            assert compiled.metadata.num_warps == 4 and compiled.metadata.num_ctas == 1
            local_residency = "n/a"
        else:
            regs, static_shared, local_bytes, local_residency = native_resources(native, 128)
            dynamic_shared = tmem = 0
            assert local_residency > 0
        assert footprint.get("registers per thread", regs) == regs, footprint
        assert footprint.get("shared memory", static_shared + dynamic_shared) == static_shared + dynamic_shared, footprint
        resident = b200_residency(regs, static_shared, dynamic_shared, 128, preferred, tmem)
        return (f"{name} sync=ok launches=1 {expected_kernel} {grid}x128 cluster=1/{preferred} "
                f"regs={regs} smem={static_shared}+{dynamic_shared} localB/thread={local_bytes} "
                f"CTAs/SM(local/B200-bound)={local_residency}/{resident}")
    except Exception:
        print(f"{name} failed stage={stage}", flush=True)
        raise


def main():
    source_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_hash == SEED_SHA256, source_hash
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    arch = torch.cuda.get_device_capability(device)
    torch.manual_seed(card.SOL_SEED)
    random.seed(card.SOL_SEED)
    problem = card.load_problem()
    views = card.workload_views(problem)
    flagged = next(view for view in views if view["workload"]["uuid"] == FLAGGED)
    assert flagged["_wl_name"] == "wl6" and problem["dps"]
    header = f"seed_sha256={source_hash} device={props.name} cc={arch[0]}.{arch[1]} SMs={props.multi_processor_count}"
    print(header, flush=True)
    with TemporaryDirectory(dir=ROOT / "notes") as scratch:
        trace_file = Path(scratch) / "launch.json"
        rows = []
        for view in [flagged, *(view for view in views if view is not flagged)]:
            row = smoke(view, device, arch, trace_file)
            rows.append(row)
            print(row, flush=True)
        rows.append(smoke(flagged, device, arch, trace_file, offset=True))
    print(header)
    print(f"flagged={FLAGGED} {rows[0]}")
    print("\n".join(rows[1:]))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
