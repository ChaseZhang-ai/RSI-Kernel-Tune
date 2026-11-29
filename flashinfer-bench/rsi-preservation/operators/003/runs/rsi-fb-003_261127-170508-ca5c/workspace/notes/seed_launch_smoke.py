"""Certify the M0 seed's launch footprint without reading its output."""

import hashlib
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from cuda.bindings import driver
from cupti import cupti


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


SEED_SHA256 = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
PRIORITY_UUID = "042aaf83-e452-482a-844f-0267918beaf2"
KIND = cupti.ActivityKind.CONCURRENT_KERNEL
ACTIVITY_FIELDS = (
    "name", "context_id", "stream_id", "registers_per_thread",
    "static_shared_memory", "dynamic_shared_memory", "local_memory_per_thread",
    "grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z",
    "cluster_x", "cluster_y", "cluster_z", "cluster_scheduling_policy",
)


def expected_launch(batch, guarded):
    if guarded:
        return "_unaligned_row", (batch, 1, 1), (256, 1, 1), (1, 1, 1)
    if batch <= 40:
        return "split_four", (batch, 4, 1), (448, 1, 1), (1, 4 if batch <= 24 else 1, 1)
    if batch <= 64:
        return "split_two", (batch, 2, 1), (448, 1, 1), (1, 1, 1)
    return "whole_row", (batch, 1, 1), (224, 1, 1), (1, 1, 1)


def smoke_case(view, guarded, device, stream, activities):
    workload = view["workload"]
    batch = workload["axes"]["batch_size"]
    route = "guarded" if guarded else "aligned"
    label = f"{view['_wl_name']} uuid={workload['uuid']} batch={batch} route={route}"
    name, grid, block, cluster = expected_launch(batch, guarded)

    with torch.cuda.stream(stream):
        torch.manual_seed(SOL_SEED)
        inputs = gen_inputs(view, device)
        if guarded:
            hidden = inputs[0]
            backing = torch.empty(hidden.numel() + 1, dtype=hidden.dtype, device=device)
            inputs[0] = backing[1:].view_as(hidden)
            inputs[0].copy_(hidden)
        outputs = allocate_outputs(view, device)
        stream.synchronize()
        misaligned = [value.data_ptr() % 32 != 0 for value in inputs + outputs]
        assert misaligned == [guarded, False, False, False], (label, misaligned)
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in inputs + outputs)
        assert inputs[0].shape == inputs[1].shape == outputs[0].shape == (batch, 7168)
        assert inputs[2].shape == (7168,)

        status, context = driver.cuCtxGetCurrent()
        assert int(status) == 0 and int(context), (label, status)
        context_id = cupti.get_context_id(int(context))
        stream_id = cupti.get_stream_id_ex(int(context), stream.cuda_stream, 0)
        print(f"BEGIN {label} capability={torch.cuda.get_device_capability(device)} "
              f"context={context_id} stream={stream_id} expected_cluster={cluster}", flush=True)

        extended_launches = []
        launch_ex = driver.cuLaunchKernelEx

        def capture_launch_ex(config, function, parameters, extra):
            ids = driver.CUlaunchAttributeID
            attrs = {attr.id: attr.value for attr in config.attrs}
            dim = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
            policy = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE]
            extended_launches.append(((dim.x, dim.y, dim.z),
                                      policy.clusterSchedulingPolicyPreference))
            return launch_ex(config, function, parameters, extra)

        activities.clear()
        cupti.activity_enable(KIND)
        try:
            with patch.object(driver, "cuLaunchKernelEx", capture_launch_ex):
                try:
                    kernel.run(*inputs, *outputs)
                except Exception as exc:
                    print(f"ERROR {label} stage=compile_or_launch {exc}", flush=True)
                    raise
            try:
                stream.synchronize()
            except Exception as exc:
                print(f"ERROR {label} stage=stream_synchronize {exc}", flush=True)
                raise
            cupti.activity_flush_all(0)
        finally:
            cupti.activity_disable(KIND)

    assert len(activities) == 1, (label, activities)
    actual = activities[0]
    actual_grid = tuple(actual[f"grid_{axis}"] for axis in "xyz")
    actual_block = tuple(actual[f"block_{axis}"] for axis in "xyz")
    # CUPTI can encode an ordinary, unclustered launch with zero cluster dimensions.
    actual_cluster = tuple(actual[f"cluster_{axis}"] or 1 for axis in "xyz")
    assert name in actual["name"], (label, name, actual)
    assert (actual_grid, actual_block, actual_cluster) == (grid, block, cluster), (label, actual)
    assert (actual["context_id"], actual["stream_id"]) == (context_id, stream_id), (label, actual)
    balancing = driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
    assert extended_launches == ([(cluster, balancing)] if grid[1] > 1 else []), (
        label, extended_launches,
    )

    threads = math.prod(actual_block)
    warps = threads // 32
    registers = actual["registers_per_thread"]
    static = actual["static_shared_memory"]
    dynamic = actual["dynamic_shared_memory"]
    if not guarded:
        assert (static, dynamic) == (4 * warps, 0), (label, actual)
    assert 0 < registers <= 255 and threads <= 1024, (label, actual)
    assert static + dynamic <= 48 * 1024 and math.prod(actual_cluster) <= 8, (label, actual)
    cta_registers = math.ceil(registers * 32 / 256) * 256 * warps
    cta_bound = min(32, 64 // warps, 2048 // threads, 65536 // cta_registers,
                    228 * 1024 // max(1, static + dynamic))
    assert cta_bound >= 1, (label, actual)
    return (f"{view['_wl_name']} {route} {actual['name']} launches=1 grid={actual_grid} "
            f"block={actual_block} cluster={actual_cluster} "
            f"policy={actual['cluster_scheduling_policy']} regs/thread={registers} "
            f"smem={static}/{dynamic} local={actual['local_memory_per_thread']} "
            f"cta_bound={cta_bound}")


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert digest == SEED_SHA256, digest
    print(f"SEED sha256={digest}", flush=True)
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    views = workload_views(load_problem())
    priority, = [view for view in views if view["workload"]["uuid"] == PRIORITY_UUID]
    activities = []

    def request():
        return 8 * 1024 * 1024, 0

    def complete(records):
        for record in records:
            if record.kind == KIND:
                activities.append({key: getattr(record, key) for key in ACTIVITY_FIELDS})

    cupti.activity_register_callbacks(request, complete)
    cases = [(priority, False)]
    cases.extend((view, False) for view in views if view is not priority)
    cases.append((priority, True))
    readings = []
    for view, guarded in cases:
        try:
            readings.append(smoke_case(view, guarded, device, stream, activities))
        except AssertionError:
            print("PROBE FAIL max_diff=n/a", flush=True)
            raise
    print("[MEASURED] Launch metadata (smem static/dynamic in bytes, local bytes/thread); "
          "[ESTIMATE] cta_bound is the B200 resource CTA/SM upper bound", flush=True)
    for reading in readings:
        print(reading, flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
