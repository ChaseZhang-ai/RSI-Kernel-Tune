"""Qualify the checked-in seed through run() without timing or reading outputs."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import driver as triton_driver

import kernel
from kernel import driver, nvrtc


def checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"{code.name} code={int(code)}")
    return values[0] if len(values) == 1 else None


def compiler_log(program):
    log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
    checked(nvrtc.nvrtcGetProgramLog(program, log))
    return log.decode(errors="replace").rstrip("\x00\n")


def resource_bounds(registers, shared, threads, cluster, tmem=0):
    assert 0 < registers <= 255 and 0 < threads <= 1024
    registers_per_warp = ((registers * 32 + 255) // 256) * 256
    assert registers_per_warp * (threads // 32) <= 65536
    assert 0 <= shared <= 227 * 1024 and 1 <= cluster <= 8
    assert tmem == 0


def dump_resources(cubin, target, threads, directory):
    path = Path(directory) / "check.cubin"
    path.write_bytes(cubin)
    result = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(path)],
        check=True, capture_output=True, text=True,
    )
    resources = {}
    for name, registers, shared in re.findall(
        r"Function\s+(\w+):\s+REG:(\d+)[^\n]*\bSHARED:(\d+)", result.stdout
    ):
        resource_bounds(int(registers), int(shared), threads, 1)
        resources[name] = (int(registers), int(shared))
    print(f"compile-only target={target} cuobjdump (registers/thread, SHARED bytes)={resources}")
    assert resources, result.stdout
    return resources


def cross_compile(directory):
    target = "sm_100"
    program = checked(nvrtc.nvrtcCreateProgram(
        kernel._CUDA.encode(), b"fused_rmsnorm.cu", 0, [], []
    ))
    try:
        flags = [f"--gpu-architecture={target}".encode(), b"--std=c++17"]
        result = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
        if int(result[0]):
            print(compiler_log(program))
        checked(result)
        cubin = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))
    resources = dump_resources(cubin, target, 128, directory)
    assert set(resources) == {"small", "row_pair"}

    jit = kernel._unaligned_row
    source = ASTSource(jit, signature={name: "*bf16" for name in jit.arg_names})
    compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                              options={"num_warps": 4})
    registers, static = dump_resources(compiled.asm["cubin"], "10.0/Triton", 128,
                                       directory)[compiled.name]
    resource_bounds(registers, static + compiled.metadata.shared, 128,
                    compiled.metadata.num_ctas, getattr(compiled.metadata, "tmem_size", 0) or 0)
    print(f"compile-only target=10.0/Triton num_ctas={compiled.metadata.num_ctas} "
          f"dynamic_shared={compiled.metadata.shared}")


def make_tensors(batch, unaligned, device):
    def allocate(shape):
        offset = int(unaligned)
        return torch.ones(math.prod(shape) + offset, device=device,
                          dtype=torch.bfloat16)[offset:].view(shape)

    tensors = tuple(allocate(shape) for shape in ((batch, 2048), (batch, 2048),
                                                (2048,), (batch, 2048)))
    assert all(t.data_ptr() % 32 == (2 if unaligned else 0) for t in tensors)
    return tensors


class LaunchTrace:
    def __init__(self, capability, stream):
        self.target = f"sm_{capability[0]}{capability[1]}"
        self.capability = capability[0] * 10 + capability[1]
        self.stream = stream
        self.compiles = 0
        self.loads = 0
        self.launches = []
        self.functions = {}
        self.resources = None
        self.stage = "dispatch"

    def get_native_functions(self, original, major, minor, context):
        assert major * 10 + minor == self.capability
        result = original(major, minor, context)
        _, small, pair = result
        self.functions = {int(small): "small", int(pair): "row_pair"}
        return result

    def compile_native(self, original, program, count, flags):
        self.stage = "native compilation"
        assert f"--gpu-architecture={self.target}".encode() in flags
        result = original(program, count, flags)
        if int(result[0]):
            print(compiler_log(program))
        checked(result)
        self.compiles += 1
        print(f"native compilation=ok target={self.target}")
        return result

    def load_native(self, original, cubin):
        self.stage = "native module load"
        result = original(cubin)
        checked(result)
        self.loads += 1
        print("native module load=ok")
        self.stage = "native function lookup/launch preparation"
        return result

    def launch_native(self, original, config, function, params, extra):
        self.stage = "native launch configuration"
        path = self.functions[int(function)]
        grid = (config.gridDimX, config.gridDimY, config.gridDimZ)
        block = (config.blockDimX, config.blockDimY, config.blockDimZ)
        ids = driver.CUlaunchAttributeID
        attrs = {attr.id: attr.value for attr in config.attrs}
        required = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        preferred = attrs.get(ids.CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION)
        required = (required.x, required.y, required.z)
        preferred = ((preferred.preferredClusterDim.x, preferred.preferredClusterDim.y,
                      preferred.preferredClusterDim.z) if preferred is not None else None)
        keys = driver.CUfunction_attribute
        registers = checked(driver.cuFuncGetAttribute(keys.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
        static = checked(driver.cuFuncGetAttribute(keys.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
        local = checked(driver.cuFuncGetAttribute(keys.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, function))
        resource_bounds(registers, static + config.sharedMemBytes, math.prod(block),
                        math.prod(preferred or required))
        self.resources = (registers, static + config.sharedMemBytes)
        assert int(config.hStream) == self.stream
        print(f"path={path} target={self.target} grid={grid} block={block} "
              f"cluster_required={required} cluster_preferred={preferred} "
              f"regs={registers} static_shared={static} dynamic_shared={config.sharedMemBytes} "
              f"local_bytes={local}")
        self.stage = "native launch submission"
        result = original(config, function, params, extra)
        checked(result)
        self.launches.append((path, grid, block, required, preferred))
        print("native launch submission=ok")
        return result

    def load_triton(self, original, name, binary, shared, device):
        print(f"Triton compilation=ok cc={self.capability} kernel={name}")
        self.compiles += 1
        self.stage = "Triton module load"
        result = original(name, binary, shared, device)
        self.loads += 1
        self.stage = "Triton launch submission"
        print("Triton module load=ok")
        return result

    def launch_triton(self, original, *args, grid, **kwargs):
        self.stage = "Triton compilation"
        compiled = original(*args, grid=grid, **kwargs)
        self.stage = "Triton launch metadata"
        metadata = compiled.metadata
        assert metadata.target.arch == self.capability
        block = (32 * metadata.num_warps, 1, 1)
        cluster = (metadata.num_ctas, 1, 1)
        resource_bounds(compiled.n_regs, metadata.shared, block[0], cluster[0],
                        getattr(metadata, "tmem_size", 0) or 0)
        self.resources = (compiled.n_regs, metadata.shared)
        grid = tuple(grid) + (1,) * (3 - len(grid))
        self.launches.append(("_unaligned_row", grid, block, cluster, None))
        print(f"path=_unaligned_row target={metadata.target.arch} grid={grid} block={block} "
              f"cluster_required={cluster} cluster_preferred=None "
              f"regs={compiled.n_regs} dynamic_shared={metadata.shared} spills={compiled.n_spills}")
        print("Triton launch submission=ok")
        return compiled


def smoke():
    data = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    batches = {item["name"]: item["workload"]["axes"]["batch_size"] for item in data["group"]}
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    stream = torch.cuda.Stream(device=device)
    expected = {
        "wl6": ("small", 128, 1),
        "wl0": ("small", 12, 4),
        "wl1": ("small", 16, 4),
        "wl2": ("small", 68, 4),
        "wl3": ("small", 158, 1),
        "wl4": ("row_pair", 8127, 1),
        "wl5": ("row_pair", 6192, 1),
        "wl6_unaligned": ("_unaligned_row", 64, 1),
    }
    assert set(batches) | {"wl6_unaligned"} == set(expected)
    summaries = []
    with torch.cuda.stream(stream):
        for name, (path, blocks, width) in expected.items():
            unaligned = name.endswith("_unaligned")
            batch = batches[name.removesuffix("_unaligned")]
            print(f"workload={name} batch={batch} unaligned={unaligned} device_cc={capability}")
            tensors = make_tensors(batch, unaligned, device)
            handle = driver.CUstream(stream.cuda_stream)
            checked(driver.cuStreamSynchronize(handle))
            trace = LaunchTrace(capability, stream.cuda_stream)
            try:
                if unaligned:
                    jit = kernel._unaligned_row
                    utils = triton_driver.active.utils
                    load_binary = utils.load_binary
                    triton_run = jit.run
                    with (patch.object(utils, "load_binary",
                                       lambda *a: trace.load_triton(load_binary, *a)),
                          patch.object(jit, "run",
                                       lambda *a, **kw: trace.launch_triton(triton_run, *a, **kw))):
                        kernel.run(*tensors)
                else:
                    get_functions = kernel._compile
                    compile_program = nvrtc.nvrtcCompileProgram
                    load_module = driver.cuModuleLoadData
                    launch_kernel = driver.cuLaunchKernelEx
                    with (patch.object(kernel, "_compile",
                                       lambda *a: trace.get_native_functions(get_functions, *a)),
                          patch.object(nvrtc, "nvrtcCompileProgram",
                                       lambda *a: trace.compile_native(compile_program, *a)),
                          patch.object(driver, "cuModuleLoadData",
                                       lambda *a: trace.load_native(load_module, *a)),
                          patch.object(driver, "cuLaunchKernelEx",
                                       lambda *a: trace.launch_native(launch_kernel, *a))):
                        kernel.run(*tensors)
                trace.stage = "stream completion"
                checked(driver.cuStreamSynchronize(handle))
                print("stream completion=ok")
                trace.stage = "launch contract"
                preferred = (width, 1, 1) if width > 1 else None
                assert trace.launches == [(path, (blocks, 1, 1), (128, 1, 1), (1, 1, 1), preferred)]
                cold = name in ("wl6", "wl6_unaligned")
                assert (trace.compiles, trace.loads) == ((1, 1) if cold else (0, 0))
                _, grid, block, required, preferred = trace.launches[0]
                registers, shared = trace.resources
                summaries.append(
                    f"{name} {path} grid={grid[0]} block={block[0]} "
                    f"cluster={required[0]}/{preferred[0] if preferred else '-'} "
                    f"regs={registers} shared={shared} build/load={'ok' if cold else 'reuse'} "
                    f"launch/stream=ok count=1"
                )
            except Exception:
                print(f"first_failure workload={name} stage={trace.stage}")
                raise
    print(f"runtime target={capability} grid/block/cluster dimensions Y and Z are 1")
    print("\n".join(summaries))


if __name__ == "__main__":
    compile_only = "--compile-only" in sys.argv
    with tempfile.TemporaryDirectory(prefix="seed_smoke_", dir=ROOT / "notes") as directory:
        os.environ["TMPDIR"] = tempfile.tempdir = directory
        os.environ["TRITON_CACHE_DIR"] = str(Path(directory) / "triton-cache")
        if not compile_only:
            smoke()
        cross_compile(directory)
    print("COMPILE-ONLY PASS" if compile_only else "PROBE PASS max_diff=n/a")
