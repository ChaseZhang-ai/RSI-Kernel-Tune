"""Check the supplied seed's lowering and dispatch without invoking the judge."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True


def compile_b200(seed, scratch):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource, compile as triton_compile

    nvrtc = seed.nvrtc
    checked = seed._checked
    program = checked(nvrtc.nvrtcCreateProgram(seed._CUDA.encode(), b"fused_rmsnorm.cu", 0, [], []))
    try:
        flags = [b"--gpu-architecture=sm_100", b"--std=c++17"]
        result = nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]
        if int(result):
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\x00"))
        cubin = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))

    native = scratch / "seed.cubin"
    native.write_bytes(cubin)
    resources = subprocess.check_output(["cuobjdump", "-res-usage", str(native)], text=True)
    for name, warps, min_blocks in (("split_four", 14, 2), ("split_two", 14, 2), ("whole_row", 7, 4)):
        match = re.search(rf"Function\s+{name}:\s*([^\n]+)", resources)
        assert match, resources
        attributes = {key: int(value) for key, value in re.findall(r"(\w+):(\d+)", match[1])}
        registers_per_warp = math.ceil(attributes["REG"] * 32 / 256) * 256
        # cuobjdump includes the 1 KiB system reservation in the static total.
        assert attributes["SHARED"] in (warps * 4, 1024 + warps * 4), (name, attributes)
        assert attributes["LOCAL"] == attributes["STACK"] == 0, (name, attributes)
        assert min_blocks * warps * registers_per_warp <= 65_536, (name, attributes)
        assert min_blocks * warps <= 64, (name, attributes)
        print(f"B200 {name} resources={attributes}", flush=True)

    fallback = seed._unaligned_row
    # Compile the least-aligned specialization used by the offset-one smoke case.
    source = ASTSource(fallback, dict.fromkeys(fallback.arg_names, "*bf16"))
    compiled = triton_compile(source, target=GPUTarget("cuda", 100, 32), options={"num_warps": 8})
    assert compiled.asm["cubin"] and compiled.metadata.shared <= 48 * 1024
    print(f"B200 {fallback.__name__} warps={compiled.metadata.num_warps} "
          f"shared={compiled.metadata.shared}", flush=True)


def smoke(seed):
    import torch

    with (ROOT / "eval/leaderboard/problem.json").open() as file:
        card = json.load(file)
    width = card["definition"]["axes"]["hidden_size"]["value"]
    driver = seed.driver
    ordinary, extended = driver.cuLaunchKernel, driver.cuLaunchKernelEx
    fallback = seed._unaligned_row
    fallback_run = fallback.run
    launches = []

    def trace_ordinary(function, gx, gy, gz, bx, by, bz, shared, *args):
        launches.append(((gx, gy, gz), (bx, by, bz), shared, None, None))
        return ordinary(function, gx, gy, gz, bx, by, bz, shared, *args)

    def trace_extended(config, *args):
        cluster, policy = config.attrs
        dim = cluster.value.clusterDim
        preference = policy.value.clusterSchedulingPolicyPreference
        launches.append(((config.gridDimX, config.gridDimY, config.gridDimZ),
                         (config.blockDimX, config.blockDimY, config.blockDimZ),
                         config.sharedMemBytes, (dim.x, dim.y, dim.z), int(preference)))
        return extended(config, *args)

    def trace_fallback(*args, grid, **kwargs):
        compiled = fallback_run(*args, grid=grid, **kwargs)
        launches.append((grid, (compiled.metadata.num_warps * 32, 1, 1),
                         compiled.metadata.shared, None, None))
        return compiled

    def tensor(shape, unaligned=False, output=False):
        size = math.prod(shape)
        allocate = torch.empty if output else torch.randn
        base = allocate(size + int(unaligned), device="cuda", dtype=torch.bfloat16)
        return base[int(unaligned):].view(shape)

    def check(name, uuid, batch, unaligned=False):
        row_shape = (batch, width)
        buffers = (tensor(row_shape, unaligned), tensor(row_shape, unaligned),
                   tensor((width,), unaligned), tensor(row_shape, unaligned, output=True))
        alignment = tuple(t.data_ptr() % 32 for t in buffers)
        assert alignment == ((2,) * 4 if unaligned else (0,) * 4), alignment
        launches.clear()
        print(f"{name} uuid={uuid} shape={row_shape} dtype={buffers[0].dtype} "
              f"strides={tuple(t.stride() for t in buffers)} ptr_mod_32={alignment}", flush=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            seed.run(*buffers)
        stream.synchronize()
        if batch == 0:
            assert not launches, launches
            print(f"{name} launch=none", flush=True)
            return
        if unaligned:
            assert len(launches) == 1 and launches[0][:2] == ((batch,), (256, 1, 1)), launches
        else:
            if batch <= 24:
                expected = ((batch, 4, 1), (448, 1, 1), 0, (1, 4, 1), balance)
            elif batch <= 40:
                expected = ((batch, 4, 1), (448, 1, 1), 0, (1, 1, 1), balance)
            elif batch <= 64:
                expected = ((batch, 2, 1), (448, 1, 1), 0, (1, 1, 1), balance)
            else:
                expected = ((batch, 1, 1), (224, 1, 1), 0, None, None)
            assert launches == [expected], (launches, expected)
        print(f"{name} launch={launches[0]}", flush=True)

    balance = int(driver.CUclusterSchedulingPolicy.CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING)
    with (patch.object(driver, "cuLaunchKernel", trace_ordinary),
          patch.object(driver, "cuLaunchKernelEx", trace_extended),
          patch.object(fallback, "run", trace_fallback)):
        for case in card["group"]:
            workload = case["workload"]
            check(case["name"], workload["uuid"], workload["axes"]["batch_size"])
        check("unaligned", "offset-one", 32, unaligned=True)
        check("empty", "zero-rows", 0)


if __name__ == "__main__":
    with TemporaryDirectory(prefix="seed-smoke-", dir=ROOT / "notes") as tmp:
        os.environ["TRITON_CACHE_DIR"] = str(Path(tmp) / "cache")
        import kernel

        compile_b200(kernel, Path(tmp))
        if sys.argv[1:] != ["--compile-only"]:
            smoke(kernel)
            print("PROBE PASS max_diff=n/a")
