"""Smoke the staged RMSNorm through its public destination-passing entry."""

import sys
import traceback
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from cuda.bindings import driver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kernel
from eval.leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views


SINGLE_ROW_UUID = "88f9970d-0b80-4ccf-9b9a-7790fd916b48"
EXPECTED_KERNEL = "rmsnorm_split_pdl"


def verify_seed_launch(args, device):
    assert [tuple(t.shape) for t in args] == [(1, 1536), (1536,), (1, 1536)]
    assert [t.stride() for t in args] == [(1536, 1), (1,), (1536, 1)]
    assert all(t.dtype == torch.bfloat16 and t.data_ptr() % 16 == 0 for t in args)

    launches = []
    launch_ex = driver.cuLaunchKernelEx
    ids = driver.CUlaunchAttributeID
    attrs = driver.CUfunction_attribute

    def record_launch(config, function, *launch_args):
        launch_attrs = {attr.id: attr.value for attr in config.attrs}
        cluster = launch_attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        pdl = launch_attrs[ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION]
        name = kernel._checked(driver.cuFuncGetName(function)).decode()
        static = kernel._checked(driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
        registers = kernel._checked(driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
        grid = (config.gridDimX, config.gridDimY, config.gridDimZ)
        block = (config.blockDimX, config.blockDimY, config.blockDimZ)
        assert int(config.hStream) == torch.cuda.current_stream(device).cuda_stream
        launches.append((name, grid, block, (cluster.x, cluster.y, cluster.z),
                         static, config.sharedMemBytes, pdl.programmaticStreamSerializationAllowed,
                         registers))
        return launch_ex(config, function, *launch_args)

    # Profile one warmed eager call. The CUDA driver records cluster and PDL attributes.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        with patch.object(driver, "cuLaunchKernelEx", record_launch):
            kernel.run(*args)
            torch.cuda.synchronize(device)

    expected = (EXPECTED_KERNEL, (2, 1, 1), (96, 1, 1), (2, 1, 1), 192, 0, 1)
    assert len(launches) == 1 and launches[0][:-1] == expected, launches
    device_events = [event.name for event in profile.events()
                     if event.device_type == torch.autograd.DeviceType.CUDA]
    assert device_events.count(EXPECTED_KERNEL) == 1, device_events

    stream = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        kernel.run(*args)
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()

    name, grid, block, cluster, static, dynamic, pdl, registers = launches[0]
    print(f"{SINGLE_ROW_UUID} {name} grid={grid} block={block} cluster={cluster} "
          f"static_smem={static} dynamic_smem={dynamic} pdl={pdl} registers={registers} "
          "graph_replay=completed", file=sys.stderr)


def main():
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    device = torch.device("cuda", torch.cuda.current_device())
    completed = []
    for workload in workload_views(problem):
        args = gen_inputs(workload, device) + allocate_outputs(workload, device)
        kernel.run(*args)
        torch.cuda.synchronize(device)
        if workload["workload"]["uuid"] == SINGLE_ROW_UUID:
            verify_seed_launch(args, device)
        completed.append(workload["_wl_name"])

    assert completed == [f"wl{i}" for i in range(8)], completed
    digest = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"kernel_sha256={digest} workloads_completed={','.join(completed)}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except AssertionError:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
