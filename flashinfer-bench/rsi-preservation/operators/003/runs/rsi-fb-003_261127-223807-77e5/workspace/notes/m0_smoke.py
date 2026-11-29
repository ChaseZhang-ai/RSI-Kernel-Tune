"""Smoke the retained seed's dispatch with the frozen card input generator."""

import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from cuda.bindings import driver
from cupti import cupti

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import kernel
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


FIRST_UUID = "042aaf83-e452-482a-844f-0267918beaf2"
SEED_DIGEST = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
EXPECTED = {
    "wl0": (7, "split_four", 4, 448, 4),
    "wl1": (1, "split_four", 4, 448, 4),
    "wl2": (32, "split_four", 4, 448, 1),
    "wl3": (18, "split_four", 4, 448, 4),
    "wl4": (539, "whole_row", 1, 224, 1),
    "wl5": (14521, "whole_row", 1, 224, 1),
    "wl6": (11949, "whole_row", 1, 224, 1),
    "wl7": (64, "split_two", 2, 448, 1),
    "fallback": (7, "_unaligned_row", 1, 256, 1),
}


def tensor_layout(tensor):
    return (tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype),
            tensor.data_ptr() % 32)


def shifted_storage(tensor):
    return tensor.new_empty(tensor.numel() + 1)[1:].view(tensor.shape)


def launch_record(activity):
    return {
        "entry": activity.name,
        "grid": (activity.grid_x, activity.grid_y, activity.grid_z),
        "block": (activity.block_x, activity.block_y, activity.block_z),
        "cluster": (activity.cluster_x or 1, activity.cluster_y or 1, activity.cluster_z or 1),
        "policy": activity.cluster_scheduling_policy,
        "stream": activity.stream_id,
        "registers": activity.registers_per_thread,
        "static_shared": activity.static_shared_memory,
        "dynamic_shared": activity.dynamic_shared_memory,
        "local_per_thread": activity.local_memory_per_thread,
    }


def check_record(label, layout, records, stream_id):
    batch, entry, stripes, threads, cluster_y = EXPECTED[label]
    assert len(records) == 1, (label, records)
    record = records[0]
    assert record["entry"] == entry, record
    assert record["grid"] == (batch, stripes, 1), record
    assert record["block"] == (threads, 1, 1), record
    assert record["cluster"] == (1, cluster_y, 1), record
    assert record["stream"] == stream_id, record
    if cluster_y > 1:
        policy = driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
        assert record["policy"] == int(policy), record
    assert len(layout) == 4, layout
    for index, (shape, strides, dtype, alignment) in enumerate(layout):
        assert (shape, strides) == (
            ((7168,), (1,)) if index == 2 else ((batch, 7168), (7168, 1))
        ), layout
        assert dtype == "torch.bfloat16", layout
        assert alignment == (2 if label == "fallback" else 0), layout

    resident_ctas = 4 if entry == "whole_row" else 2
    if entry != "_unaligned_row":
        assert record["static_shared"] == 4 * (threads // 32), record
        assert record["dynamic_shared"] == 0, record
    assert record["local_per_thread"] == 0, record
    registers = record["registers"]
    assert 0 < registers <= 255, record
    rounded_warps = ((threads // 32 + 3) // 4) * 4
    registers_per_warp = ((registers * 32 + 255) // 256) * 256
    assert resident_ctas * rounded_warps * registers_per_warp <= 65536, record
    assert resident_ctas * rounded_warps <= 64, record
    shared_bytes = record["static_shared"] + record["dynamic_shared"]
    assert shared_bytes <= 48 * 1024, record
    rounded_shared = ((shared_bytes + 1024 + 255) // 256) * 256
    assert resident_ctas * rounded_shared <= 228 * 1024, record


def main():
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert digest == SEED_DIGEST, digest
    problem = load_problem()
    assert problem["definition"]["custom_inputs_entrypoint"] is None
    views = workload_views(problem)
    assert {view["_wl_name"] for view in views} == EXPECTED.keys() - {"fallback"}
    views.sort(key=lambda view: view["workload"]["uuid"] != FIRST_UUID)
    assert views[0]["workload"]["uuid"] == FIRST_UUID
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    print(f"sha256={digest} compile_capability={capability}", flush=True)

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def complete(activities):
        for activity in activities:
            if activity.kind == kind:
                records.append(launch_record(activity))

    stream = torch.cuda.Stream(device=device)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
    cupti.activity_enable(kind)
    try:
        with torch.cuda.stream(stream):
            batch_seven = next(view for view in views if view["_wl_name"] == "wl0")
            cases = [(view["_wl_name"], view) for view in views]
            for label, view in [*cases, ("fallback", batch_seven)]:
                random.seed(SOL_SEED)
                torch.manual_seed(SOL_SEED)
                torch.cuda.manual_seed_all(SOL_SEED)
                inputs = gen_inputs(view, device)
                outputs = allocate_outputs(view, device)
                if label == "fallback":
                    inputs = [shifted_storage(tensor).copy_(tensor) for tensor in inputs]
                    outputs = [shifted_storage(tensor) for tensor in outputs]
                context = int(kernel._checked(driver.cuCtxGetCurrent()))
                stream_id = cupti.get_stream_id_ex(context, stream.cuda_stream, 0)
                layout = [tensor_layout(tensor) for tensor in (*inputs, *outputs)]
                stream.synchronize()
                cupti.activity_flush_all(0)
                records.clear()
                print(f"{label} uuid={view['workload']['uuid']} ctx={context:#x} "
                      f"stream={stream.cuda_stream:#x} args={layout}", flush=True)
                kernel.run(*inputs, *outputs)
                stream.synchronize()
                cupti.activity_flush_all(0)
                print(json.dumps({"case": label, "launches": records}), flush=True)
                check_record(label, layout, records, stream_id)
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"Smoke contract mismatch: {exc}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1) from exc
    print("PROBE PASS max_diff=n/a", flush=True)
