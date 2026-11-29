"""Certify the unchanged seed's dispatch and synchronized launches."""

import hashlib
import json
import math
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kernel
import torch
from cuda.bindings import driver
from triton.compiler.compiler import CompiledKernel


SEED_SHA256 = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
LOAD_BALANCING = driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING
# Workload order matters: exercise the coverage-sensitive path on a cold seed.
CASES = (
    ("wl2", 32, "split_four", "extended", 4, 448, 1),
    ("wl0", 7, "split_four", "extended", 4, 448, 4),
    ("wl1", 1, "split_four", "extended", 4, 448, 4),
    ("wl3", 18, "split_four", "extended", 4, 448, 4),
    ("wl4", 539, "whole_row", "ordinary", 1, 224, 1),
    ("wl5", 14521, "whole_row", "ordinary", 1, 224, 1),
    ("wl6", 11949, "whole_row", "ordinary", 1, 224, 1),
    ("wl7", 64, "split_two", "extended", 2, 448, 1),
    ("unaligned", 32, "_unaligned_row", "triton", 1, 256, 1),
)


def checked(result):
    status, value = result
    if int(status):
        raise RuntimeError(str(status))
    return value


def resource_usage(function, threads, dynamic_smem):
    attr = driver.CUfunction_attribute
    regs = checked(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
    static = checked(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
    local = checked(driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function))
    occupancy = checked(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        function, threads, dynamic_smem,
    ))
    warps = threads // 32
    regs_per_cta = warps * ((regs + 7) // 8) * 256
    shared = static + dynamic_smem
    ceiling = min(32, 2048 // threads, 64 // warps, 65536 // max(1, regs_per_cta),
                  (228 * 1024) // max(1, shared))
    if not (0 < regs <= 255 and static <= 48 * 1024 and shared <= 227 * 1024
            and threads <= 1024 and 0 < occupancy <= ceiling):
        raise ValueError(f"resource limits: {threads=} {regs=} {static=} {shared=} {occupancy=}")
    return f"regs/thread={regs} static_smem={static} local/thread={local} cta/sm={occupancy}"


def smoke(case, stream, hidden_size):
    name, batch, expected_route, api, stripes, threads, cluster = case
    unaligned = api == "triton"
    stage = "allocation"
    calls = []
    native = driver.cuLaunchKernel
    extended = driver.cuLaunchKernelEx
    triton_run = CompiledKernel.run

    def record(api, function, grid, block, cluster, shared, stream_ptr, policy=None):
        nonlocal stage
        stage = "launch submission"
        calls.append((api, function, grid, block, cluster, shared, int(stream_ptr), policy))
        print(f"SMOKE {name} submit api={api} grid={grid} block={block} cluster={cluster} "
              f"dynamic_smem={shared} stream={int(stream_ptr):#x} policy={policy}", flush=True)

    def launch_native(function, gx, gy, gz, bx, by, bz, shared, stream_ptr, params, extra):
        record("ordinary", function, (gx, gy, gz), (bx, by, bz), (1, 1, 1), shared, stream_ptr)
        return native(function, gx, gy, gz, bx, by, bz, shared, stream_ptr, params, extra)

    def launch_extended(config, function, params, extra):
        ids = driver.CUlaunchAttributeID
        attrs = {attr.id: attr.value for attr in config.attrs}
        dim = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        policy = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE]
        record("extended", function, (config.gridDimX, config.gridDimY, config.gridDimZ),
               (config.blockDimX, config.blockDimY, config.blockDimZ), (dim.x, dim.y, dim.z),
               config.sharedMemBytes, config.hStream, policy.clusterSchedulingPolicyPreference)
        return extended(config, function, params, extra)

    def get_triton_launcher(compiled):
        launch = triton_run.fget(compiled)

        def capture(gx, gy, gz, stream_ptr, function, *args):
            meta = compiled.metadata
            if meta.num_ctas != 1 or (getattr(meta, "tmem_size", 0) or 0) != 0:
                raise ValueError("unexpected Triton CTA cluster or tensor memory")
            record("triton", driver.CUfunction(function), (gx, gy, gz),
                   (32 * meta.num_warps, 1, 1), (1, 1, 1), meta.shared, stream_ptr)
            return launch(gx, gy, gz, stream_ptr, function, *args)

        return capture

    try:
        shapes = [(batch, hidden_size), (batch, hidden_size), (hidden_size,), (batch, hidden_size)]
        offset = int(unaligned)
        tensors = [torch.empty(math.prod(shape) + offset, device=stream.device, dtype=torch.bfloat16)
                   [offset:].view(shape) for shape in shapes]
        for tensor in tensors[:-1]:
            tensor.fill_(1)
        if not all((tensor.data_ptr() % 32 != 0) == unaligned for tensor in tensors):
            raise ValueError("unexpected input or output alignment")
        stream.synchronize()

        stage = "lowering or module load"
        with patch.object(driver, "cuLaunchKernel", launch_native), \
             patch.object(driver, "cuLaunchKernelEx", launch_extended), \
             patch.object(CompiledKernel, "run", property(get_triton_launcher)):
            kernel.run(*tensors)
        stage = "synchronization"
        stream.synchronize()

        stage = "launch contract"
        if len(calls) != 1:
            raise ValueError(f"expected one kernel, observed {len(calls)}")
        observed_api, function, grid, block, dims, shared, observed_stream, policy = calls[0]
        route = checked(driver.cuFuncGetName(function)).decode()
        expected_policy = LOAD_BALANCING if api == "extended" else None
        observed = (observed_api, route, grid, block, dims, observed_stream, policy)
        expected = (api, expected_route, (batch, stripes, 1), (threads, 1, 1),
                    (1, cluster, 1), stream.cuda_stream, expected_policy)
        if observed != expected or (not unaligned and shared != 0) or math.prod(dims) > 8:
            raise ValueError(f"dispatch observed={observed} expected={expected} dynamic_smem={shared}")
        resources = resource_usage(function, threads, shared)
        print(f"SMOKE {name} route={route} launches=1 submit=success sync=success {resources}", flush=True)
    except Exception:
        print(f"SMOKE {name} failed during {stage}", flush=True)
        raise


def main():
    source = Path(kernel.__file__)
    sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if source.resolve() != ROOT / "kernel.py" or sha256 != SEED_SHA256:
        raise ValueError(f"unexpected seed SHA-256 {sha256}")
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    card_sizes = {row["name"]: row["workload"]["axes"]["batch_size"] for row in card["group"]}
    if card_sizes != {case[0]: case[1] for case in CASES[:-1]}:
        raise ValueError("smoke sizes differ from the official workload group")
    hidden_size = card["definition"]["axes"]["hidden_size"]["value"]
    stream = torch.cuda.default_stream()
    print(f"SMOKE seed_sha256={sha256} capability={torch.cuda.get_device_capability()}", flush=True)
    with torch.cuda.stream(stream):
        for case in CASES:
            smoke(case, stream, hidden_size)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        sys.exit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
