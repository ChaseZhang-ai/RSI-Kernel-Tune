"""D0.1 build and synchronized dispatch smoke for the shipped seed.

Official B200 submission 107674 scored 0.62966 with 16/17 workloads timed.
Its M=14 workload 3c3312fb-b5c2-41f0-b455-9d03ef097fdc reported RUNTIME_ERROR.
This probe qualifies seed 106581 (0.669531, 17/17) and its M=15 and M=16 controls.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card
import torch
import triton
from cuda.bindings import driver, nvrtc
from triton.backends.compiler import GPUTarget


TARGET = GPUTarget("cuda", 100, 32)
COMPACT = "mma_16_8_7_8_normal"
FOCUS = ("wl6", "wl5", "wl4")


class ContractMismatch(Exception):
    pass


def require(condition, detail):
    if not condition:
        raise ContractMismatch(detail)


def check_resources(label, threads, shared, registers, tmem=0):
    require(0 < threads <= 1024 and shared <= 227 * 1024, (label, threads, shared))
    require(tmem <= 512, (label, tmem))
    limits = [32, 2048 // threads, 64 // triton.cdiv(threads, 32)]
    if shared:
        limits.append(228 * 1024 // shared)
    if registers:
        require(registers <= 255, (label, registers))
        regs_per_warp = triton.cdiv(registers * 32, 256) * 256
        limits.append(65536 // (regs_per_warp * triton.cdiv(threads, 32)))
    if tmem:
        limits.append(512 // max(32, triton.next_power_of_2(tmem)))
    require(min(limits) >= 1, (label, limits))
    return min(limits)


def binary_resources(cubin):
    tool = shutil.which("cuobjdump")
    if tool is None:
        print("FACT cuobjdump unavailable for target register and static shared metadata")
        return None
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        path = Path(scratch) / "kernel.cubin"
        path.write_bytes(cubin)
        output = subprocess.check_output([tool, "--dump-resource-usage", str(path)], text=True)
    result = {}
    for name, regs, shared in re.findall(r"Function\s+(\S+):\s+REG:(\d+)[^\n]*SHARED:(\d+)", output):
        result[name] = int(regs), int(shared)
    require(result, output)
    return result


def build_native_target():
    checked = kernel._checked
    program = checked(nvrtc.nvrtcCreateProgram(kernel._CUDA.encode(), b"gemm_small.cu", 0, [], []))
    try:
        for expression in kernel._VARIANTS.values():
            checked(nvrtc.nvrtcAddNameExpression(program, expression.encode()))
        flags = [f"--gpu-architecture=sm_{TARGET.arch}a".encode(), b"--std=c++17"]
        if int(nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]):
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\x00"))
        symbols = {name: checked(nvrtc.nvrtcGetLoweredName(program, expr.encode())).decode()
                   for name, expr in kernel._VARIANTS.items()}
        cubin = bytearray(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, cubin))
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))
    resources = binary_resources(cubin)
    for name, symbol in symbols.items():
        if name.startswith("mma_"):
            tm, tn, cluster, warps = map(int, name.split("_")[1:5])
            require(1 <= cluster <= 8, (name, cluster))
            threads = 32 * warps
            dynamic = warps * tm * (tn + 8) * 4
        else:
            threads, dynamic = 448, 0
        regs, static = resources[symbol] if resources is not None else (None, None)
        resident = check_resources(name, threads, dynamic + (static or 0), regs)
        print(f"FACT target native {name} dyn/static={dynamic}/{static} regs={regs} CTA cap={resident}")
    return len(symbols)


class RecordLaunches:
    def __init__(self):
        self.stage = "entry"
        self.launches = []
        self.triton_builds = {}

    def __getattr__(self, name):
        return getattr(driver, name)

    def cuModuleLoadData(self, cubin):
        self.stage = "native module load"
        return driver.cuModuleLoadData(cubin)

    def cuModuleGetFunction(self, module, symbol):
        self.stage = "native function lookup"
        return driver.cuModuleGetFunction(module, symbol)

    def cuFuncSetAttribute(self, function, field, value):
        self.stage = "native function attribute setup"
        return driver.cuFuncSetAttribute(function, field, value)

    def _record_native(self, function, grid, block, dynamic, stream):
        self.stage = "native launch metadata"
        require(int(stream) == int(torch.cuda.current_stream().cuda_stream), "native stream mismatch")

        def attr(name):
            field = getattr(driver.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + name)
            return kernel._checked(driver.cuFuncGetAttribute(field, function))

        cluster = tuple(attr("REQUIRED_CLUSTER_" + axis) or 1 for axis in ("WIDTH", "HEIGHT", "DEPTH"))
        require(cluster[0] * cluster[1] * cluster[2] <= 8, cluster)
        require(all(g % c == 0 for g, c in zip(grid, cluster)), (grid, cluster))
        static = attr("SHARED_SIZE_BYTES")
        regs = attr("NUM_REGS")
        require(block[0] <= attr("MAX_THREADS_PER_BLOCK"), block)
        require(dynamic <= attr("MAX_DYNAMIC_SHARED_SIZE_BYTES"), dynamic)
        resident = check_resources(self.native_name, block[0], static + dynamic, regs)
        self.launches.append((self.native_name, grid, block, cluster, dynamic, static, regs, 0, resident))
        self.stage = "native launch API"

    def cuLaunchKernelEx(self, config, function, params, extra):
        self._record_native(function, (config.gridDimX, config.gridDimY, config.gridDimZ),
                            (config.blockDimX, config.blockDimY, config.blockDimZ),
                            config.sharedMemBytes, config.hStream)
        return driver.cuLaunchKernelEx(config, function, params, extra)

    def cuLaunchKernel(self, function, gx, gy, gz, bx, by, bz, dynamic, stream, params, extra):
        self._record_native(function, (gx, gy, gz), (bx, by, bz), dynamic, stream)
        return driver.cuLaunchKernel(function, gx, gy, gz, bx, by, bz, dynamic, stream, params, extra)

    def wrap_native(self, launch):
        def run(A, B, C, name, *args):
            self.native_name = name
            self.stage = "native context lookup or NVRTC build"
            return launch(A, B, C, name, *args)
        return run

    def wrap_triton(self, jit):
        recorder = self

        class ObservedJIT:
            def __getitem__(self, grid):
                def run(*args, **kwargs):
                    recorder.stage = f"{jit.__name__} JIT build/module load/launch"
                    compiled = jit[grid](*args, **kwargs)
                    metadata = compiled.metadata
                    tmem = getattr(metadata, "tmem_size", 0) or 0
                    block = (metadata.num_warps * 32, 1, 1)
                    cluster = tuple(getattr(metadata, "cluster_dims", None) or (1, 1, 1))
                    regs = compiled.n_regs
                    resident = check_resources(jit.__name__, block[0], metadata.shared, regs, tmem)
                    full_grid = grid + (1,) * (3 - len(grid))
                    recorder.launches.append((jit.__name__, full_grid, block, cluster,
                                              metadata.shared, 0, regs, tmem, resident))
                    recorder.triton_builds[compiled.hash] = (jit.__name__, compiled.src, kwargs)
                return run
        return ObservedJIT()

    def build_triton_target(self):
        for name, source, options in self.triton_builds.values():
            print(f"FACT target Triton lowering {name} {options}", flush=True)
            compiled = triton.compile(source, target=TARGET, options=options)
            metadata = compiled.metadata
            resources = binary_resources(compiled.asm["cubin"])
            regs, static = resources[compiled.name] if resources is not None else (None, None)
            tmem = getattr(metadata, "tmem_size", 0) or 0
            resident = check_resources(name, metadata.num_warps * 32, metadata.shared + (static or 0), regs, tmem)
            print(f"FACT target Triton {name} dyn/static={metadata.shared}/{static} regs={regs} "
                  f"tmem={tmem} CTA cap={resident}")
        return len(self.triton_builds)


def smoke(recorder, name, variants, expected=None):
    launches = []
    layouts = []
    for tensors in variants:
        layout = [(tuple(x.shape), tuple(x.stride()), x.data_ptr() % 256) for x in tensors]
        recorder.stage = "input synchronization"
        stream = torch.cuda.current_stream()
        stream.synchronize()
        recorder.launches.clear()
        recorder.stage = "run dispatch"
        try:
            kernel.run(*tensors)
            recorder.stage = "post-launch stream synchronization"
            stream.synchronize()
            require(len(recorder.launches) == 1, recorder.launches)
            launch, = recorder.launches
            if expected:
                require(launch[:len(expected)] == expected, (expected, launch))
        except Exception:
            print(f"FACT {name} stage={recorder.stage} inputs={layout} launches={recorder.launches}", flush=True)
            raise
        layouts.append(layout)
        launches.append(launch)
    require(all(x == launches[0] for x in launches), (name, launches))
    alignments = [tuple(details[2] for details in layout) for layout in layouts]
    print(f"FACT {name} (shape, stride, address%256)={layouts[0]} address%256 per run={alignments} "
          f"launch (path, grid, block, cluster, dyn, static, regs, tmem, CTA cap)={launches[0]} "
          f"synchronized={len(launches)}", flush=True)
    return launches[0]


def main():
    print("FACT target native NVRTC build", flush=True)
    native_count = build_native_target()
    card._apply_b200_memory_cap()
    torch.manual_seed(card.SOL_SEED)
    device = torch.device("cuda", torch.cuda.current_device())
    major, minor = torch.cuda.get_device_capability(device)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    cap = int(os.environ.get("FK_TARGET_SMS", "0") or "0")
    sm_budget = min(sms, cap) if cap > 0 else sms
    print(f"FACT local capability={major}.{minor} SMs={sms} scheduling budget={sm_budget}", flush=True)

    recorder = RecordLaunches()
    kernel.driver = recorder
    kernel._native = recorder.wrap_native(kernel._native)
    kernel._strided_gemm = recorder.wrap_triton(kernel._strided_gemm)
    kernel._tma_gemm = recorder.wrap_triton(kernel._tma_gemm)

    views = card.workload_views(card.load_problem(ROOT / "eval" / "leaderboard" / "problem.json"))
    by_name = {view["_wl_name"]: view for view in views}
    require(len(views) == 17 and len(by_name) == 17, "expected 17 distinct card cases")
    expected_compact = (COMPACT, (224, 1, 1), (256, 1, 1), (7, 1, 1), 8192)
    focused = {}
    for name in (*FOCUS, *(name for name in by_name if name not in FOCUS)):
        view = by_name[name]
        inputs = card.gen_inputs(view, device)
        output, = card.allocate_outputs(view, device)
        pool = card._Shifted([*inputs, output], 2, card.SOL_SEED)
        launch = smoke(recorder, name, [(*inputs, output), pool.next(), pool.next()],
                       expected_compact if name in FOCUS else None)
        if name in FOCUS:
            focused[name] = (inputs[0].shape[0], launch)
        if inputs[0].shape[0] > 1024:
            require(launch[1][0] <= sm_budget, (name, launch[1], sm_budget))

    a = torch.empty_strided((14, 7168), (7170, 1), device=device, dtype=torch.float16)
    b = torch.empty_strided((256, 7168), (7170, 1), device=device, dtype=torch.float16)
    c = torch.empty_strided((14, 256), (257, 1), device=device, dtype=torch.float16)
    a.fill_(1)
    b.fill_(1)
    smoke(recorder, "strided", [(a, b, c)], ("_strided_gemm",))
    triton_count = recorder.build_triton_target()
    require(triton_count >= 3, "expected fallback, regular TMA and persistent TMA builds")
    print(f"FACT B200 build native={native_count} Triton={triton_count}, local synchronized card=17/17 strided=1/1")
    for name, (rows, launch) in focused.items():
        print(f"FACT {name} M={rows} target-case dispatch+sync=pass "
              f"path={launch[0]} grid={launch[1]} block={launch[2]} cluster={launch[3]} "
              f"dyn/static={launch[4]}/{launch[5]} regs={launch[6]}")


if __name__ == "__main__":
    try:
        main()
    except ContractMismatch as error:
        print(f"FACT dispatch/resource contract mismatch {error}", flush=True)
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
