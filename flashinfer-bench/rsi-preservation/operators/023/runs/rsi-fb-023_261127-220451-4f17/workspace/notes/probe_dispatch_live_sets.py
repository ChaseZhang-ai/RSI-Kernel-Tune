"""Audit the reduction exchange and register budget of the preserved dispatch."""

import os
import re
import subprocess
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / ".jobs" / "dispatch-live-sets"
os.environ["TRITON_CACHE_DIR"] = str(ARTIFACTS / "cache")
sys.path.insert(0, str(ROOT))

import torch
import triton
from triton.backends.compiler import GPUTarget

import kernel
from eval.leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views
from probe_seed_launch import verify_seed_launch


B200 = 100
GB300 = 103
NATIVE_LAUNCHES = {
    "wl0": ("rmsnorm_split", 14, 96, 7, 49152, 0),
    "wl1": ("rmsnorm_split_pdl", 2, 96, 2, 0, 1),
    "wl2": ("rmsnorm_single_pdl", 32, 192, 8, 49152, 1),
    "wl3": ("rmsnorm_split", 36, 96, 9, 49152, 0),
    "wl4": ("rmsnorm_pair", 270, 384, 2, 49152, 0),
    "wl7": ("rmsnorm_split", 128, 96, 16, 102400, 0),
}
CAPS = {
    "rmsnorm_split": (22, 21, 21),
    "rmsnorm_split_pdl": (22, 21, 21),
    "rmsnorm_single_pdl": (21, 23, 21),
    "rmsnorm_pair": (21, 26, 21),
    "exact": (57, 68, 68),
    "offset": (19, 23, 28),
    "stride": (23, 23, 30),
}
INSTRUCTION = re.compile(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*//\s*\| *([0-9]+) ([ :^vx]+)\|")
SECTION = re.compile(r"^\s*\.section\s+\.text\.(\w+)", re.MULTILINE)
RESOURCE = re.compile(r"Function (\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)")
GPR = re.compile(r"^-?R(\d+)(?:\.|$)")


def log(message):
    print(message, file=sys.stderr)


def register(operand):
    match = GPR.match(operand)
    return int(match[1]) if match else None


@dataclass
class Peak:
    words: int = -1
    raw: int = 0
    excluded: tuple = ()
    line: str = ""


def check_instructions(section, pdl):
    peaks = [Peak(), Peak(), Peak()]
    reductions = set()
    scales = {}
    rsqrt_offsets, packed_scales = set(), set()
    segment = 0
    published = synchronized = False
    saw_store = terminated = False
    prefetch_at = signal_at = wait_at = first_load_at = None
    for line in section.splitlines():
        match = INSTRUCTION.search(line)
        if match is None:
            continue
        offset, instruction, raw, marks = match.groups()
        raw = int(raw)
        live = {i: mark for i, mark in enumerate(marks) if mark != " "}
        assert len(live) == raw, line
        opcode, _, arguments = re.sub(r"^@!?P\w+\s+", "", instruction).partition(" ")
        operands = arguments.split(", ") if arguments else []
        inputs = [register(operand) for operand in operands]
        op = opcode.split(".")[0]
        written = {i for i, mark in live.items() if mark in "^x"}
        next_reductions = set()
        output_scales = set()

        if op in {"FMUL", "FMUL2", "FFMA", "FFMA2"}:
            scalar_square = operands[1].replace(".reuse", "") == operands[2].replace(".reuse", "")
            square_sum = op.startswith("FMUL") or inputs[-1] in reductions or operands[-1].startswith("RZ")
            scaled_sum = (op == "FFMA" and any(src in reductions for src in inputs[1:3])
                          and operands[-1] == "9.9999999747524270788e-07")
            subnormal_guard = op == "FMUL" and inputs[1] in reductions and operands[-1] == "16777216"
            if (scalar_square and square_sum) or scaled_sum or subnormal_guard:
                next_reductions = written
            if op.startswith("FMUL"):
                output_scales = set().union(*(scales.get(src, ()) for src in inputs[1:]))
        elif op == "FADD" and all(src in reductions for src in inputs[1:]):
            next_reductions = written
        elif op == "SHFL":
            assert inputs[2] in reductions, line
            next_reductions = written
            segment = max(segment, 1)
        elif op == "STS":
            assert segment == 1 and inputs[-1] in reductions, line
            published, synchronized = True, False
        elif op == "BAR":
            synchronized = published
        elif op == "LDS" and synchronized:
            # The only shared stores in these cubins publish FP32 partials.
            next_reductions = written
        elif opcode == "MUFU.RSQ":
            assert segment >= 1 and synchronized and inputs[1] in reductions, line
            segment = 2
            rsqrt_offsets.add(offset)
            output_scales = {offset}
        elif op == "F2FP" and opcode.startswith("F2FP.BF16"):
            assert segment == 2, line
            packed_scales.update(set().union(*(scales.get(src, ()) for src in inputs[1:])))
        elif op == "STG":
            assert segment == 2 and packed_scales, line
            saw_store = True
        elif opcode == "CCTL.E.PF2":
            prefetch_at = int(offset, 16)
        elif op == "PREEXIT":
            signal_at = int(offset, 16)
        elif op == "ACQBULK":
            wait_at = int(offset, 16)
        elif op == "LDG" and first_load_at is None:
            first_load_at = int(offset, 16)
        elif op == "EXIT" and instruction == "EXIT":
            terminated = True
        elif op in {"BRA", "BRX", "JMP"}:
            assert terminated, line
        assert op not in {"LDL", "STL", "TCGEN05"}, line

        # An instruction that reads and overwrites a register counts toward the
        # budget unless both values are reduction-only.
        excluded = tuple(i for i, mark in live.items()
                         if (mark == "^" or i in reductions)
                         and (mark not in "^x" or i in next_reductions))
        words = raw - len(excluded)
        if words > peaks[segment].words:
            peaks[segment] = Peak(words, raw, excluded, line.strip())
        reductions.difference_update(written)
        reductions.update(next_reductions)
        for reg in written:
            scales.pop(reg, None)
            if output_scales:
                scales[reg] = output_scales

    assert saw_store and all(peak.words >= 0 for peak in peaks), peaks
    assert packed_scales == rsqrt_offsets, (packed_scales, rsqrt_offsets)
    if pdl:
        assert all(pos is not None for pos in (prefetch_at, signal_at, wait_at, first_load_at))
        assert prefetch_at < signal_at < wait_at < first_load_at
    else:
        assert signal_at is None and wait_at is None
    return peaks


def inspect_cubin(label, image):
    cubin = ARTIFACTS / f"{label}.cubin"
    cubin.write_bytes(image)
    sass = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", str(cubin)], text=True)
    resources = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin)], text=True)
    cubin.with_suffix(".sass").write_text(sass)
    cubin.with_suffix(".resources").write_text(resources)
    sections = SECTION.split(sass)
    instructions = dict(zip(sections[1::2], sections[2::2]))
    usage = {name: tuple(map(int, values)) for name, *values in RESOURCE.findall(resources)}
    return instructions, usage


def check_resources(threads, regs, static, dynamic):
    warps = threads // 32
    assert threads % 32 == 0 and 1 <= warps <= 32
    assert 1 <= regs <= 255 and static <= 48 * 1024
    assert static + dynamic <= 227 * 1024
    registers_per_cta = warps * triton.cdiv(32 * regs, 256) * 256
    shared_per_cta = triton.cdiv(static + dynamic, 256) * 256
    resident = min(32, 64 // warps, 65536 // registers_per_cta,
                   228 * 1024 // max(1, shared_per_cta))
    assert resident >= 1
    return resident


def bill(arch, path, entry, image_report, launch):
    instructions, usage = image_report
    regs, stack, binary_shared, local = usage[entry]
    threads, dynamic, actual_regs = launch
    assert stack == local == 0, (arch, path, usage[entry])
    assert actual_regs is None or regs == actual_regs, (path, regs, actual_regs)
    # The binary's shared size also includes runtime-reserved storage.
    resident = check_resources(threads, regs, binary_shared, dynamic)
    peaks = check_instructions(instructions[entry], pdl=entry.endswith("_pdl"))
    caps = (23, 22, 21) if arch == GB300 and path == "rmsnorm_split_pdl" else CAPS[path]
    observed = tuple(peak.words for peak in peaks)
    log(f"cc={arch} path={path} peak_gpr={observed} caps={caps} regs={regs} "
        f"binary_shared={binary_shared} dynamic_shared={dynamic} stack={stack} "
        f"local={local} resident_ctas_bound={resident}")
    for stage, peak in zip(("input", "exchange", "writeback"), peaks):
        log(f"  {stage}: raw_gpr={peak.raw} reduction_only={peak.excluded} {peak.line}")
    assert all(value <= cap for value, cap in zip(observed, caps)), (arch, path, observed, caps)


def capture_launches(device):
    device_arch = torch.cuda.get_device_capability(device)
    assert 10 * device_arch[0] + device_arch[1] == GB300, device_arch
    native_images, native_launches, triton_launches = [], [], []
    load = kernel.driver.cuModuleLoadData
    launch = kernel.driver.cuLaunchKernelEx
    ids = kernel.driver.CUlaunchAttributeID
    attrs = kernel.driver.CUfunction_attribute

    def capture_image(image):
        native_images.append(bytes(image))
        return load(image)

    def capture_native(config, function, *args):
        settings = {attr.id: attr.value for attr in config.attrs}
        cluster = settings[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        pdl_attr = settings.get(ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION)
        pdl = pdl_attr.programmaticStreamSerializationAllowed if pdl_attr else 0
        name = kernel._checked(kernel.driver.cuFuncGetName(function)).decode()
        regs = kernel._checked(kernel.driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
        static = kernel._checked(kernel.driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
        assert (config.gridDimY, config.gridDimZ, config.blockDimY, config.blockDimZ, cluster.y, cluster.z) == (1,) * 6
        if cluster.x > 8:
            opt_in = attrs.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
            assert kernel._checked(kernel.driver.cuFuncGetAttribute(opt_in, function)) == 1
        native_launches.append((name, config.gridDimX, config.blockDimX, cluster.x,
                                config.sharedMemBytes, pdl, regs, static))
        return launch(config, function, *args)

    def capture_triton(fn):
        run = fn.run

        def record(*args, **kwargs):
            compiled = run(*args, **kwargs)
            triton_launches.append((kwargs["grid"], compiled))
            return compiled

        return record

    def launch_case(name, args):
        native_launches.clear()
        triton_launches.clear()
        kernel.run(*args)
        torch.cuda.synchronize(device)
        if name in NATIVE_LAUNCHES:
            assert len(native_launches) == 1 and not triton_launches, name
            actual = native_launches[0]
            assert actual[:6] == NATIVE_LAUNCHES[name], (name, actual)
            entry, grid, threads, cluster, dynamic, pdl, regs, static = actual
            assert static == {"rmsnorm_pair": 768, "rmsnorm_single_pdl": 384}.get(entry, 192), actual
            native_checks[entry] = (threads, max(dynamic, native_checks.get(entry, (0, 0, 0))[1]), regs)
            log(f"GB300 launch {name} {entry} grid={grid} threads={threads} cluster={cluster} "
                f"static_shared={static} dynamic_shared={dynamic} pdl={pdl}")
        else:
            path = "exact" if name in {"wl5", "wl6"} else name
            rows = args[0].shape[0]
            assert len(triton_launches) == 1 and not native_launches, name
            grid, compiled = triton_launches[0]
            expected = ("_exact_rows", triton.cdiv(rows, 2), 2) if path == "exact" else ("_strided_row", rows, 4)
            assert (compiled.name, *grid, compiled.metadata.num_warps) == expected, (name, grid, compiled.name)
            assert compiled.n_spills == 0 and compiled.metadata.tmem_size == 0
            triton_checks.setdefault(path, {})[sha256(compiled.asm["cubin"]).hexdigest()] = compiled
            log(f"GB300 launch {name} {compiled.name} grid={grid[0]} warps={compiled.metadata.num_warps}")

    native_checks, triton_checks = {}, {}
    problem = load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    workloads = workload_views(problem)
    assert [workload["_wl_name"] for workload in workloads] == [f"wl{i}" for i in range(8)]
    with (patch.object(kernel.driver, "cuModuleLoadData", capture_image),
          patch.object(kernel.driver, "cuLaunchKernelEx", capture_native),
          patch.object(kernel._exact_rows, "run", capture_triton(kernel._exact_rows)),
          patch.object(kernel._strided_row, "run", capture_triton(kernel._strided_row))):
        for workload in workloads:
            name = workload["_wl_name"]
            args = gen_inputs(workload, device) + allocate_outputs(workload, device)
            launch_case(name, args)
            if name == "wl0":
                for mode in ("offset", "stride"):
                    views = []
                    for tensor in args:
                        if mode == "offset":
                            view = tensor.new_empty(tensor.numel() + 1)[1:].view(tensor.shape)
                            assert view.is_contiguous() and view.data_ptr() % 16 == 2
                        else:
                            view = tensor.new_empty((*tensor.shape[:-1], 2 * tensor.shape[-1]))[..., ::2]
                            assert view.stride(-1) == 2 and view.data_ptr() % 16 == 0
                        views.append(view)
                    for view, tensor in zip(views[:2], args[:2]):
                        view.copy_(tensor)
                    launch_case(mode, views)
            if name == "wl1":
                graph_args = args

    verify_seed_launch(graph_args, device)
    assert len(native_images) == 1
    return native_images[0], native_checks, triton_checks


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", torch.cuda.current_device())
    native_image, native_checks, triton_checks = capture_launches(device)
    with patch.object(kernel.driver, "cuModuleLoadData", lambda image: (0, bytes(image))):
        offline_image = kernel._module.__wrapped__(*divmod(B200, 10), None)

    for arch, image in ((B200, offline_image), (GB300, native_image)):
        report = inspect_cubin(f"cc{arch}-native", image)
        for entry, (threads, dynamic, regs) in native_checks.items():
            bill(arch, entry, entry, report, (threads, dynamic, regs if arch == GB300 else None))

    for path, specializations in triton_checks.items():
        for i, runtime in enumerate(specializations.values()):
            options = {"num_warps": runtime.metadata.num_warps, "num_stages": runtime.metadata.num_stages}
            offline = triton.compile(runtime.src, target=GPUTarget("cuda", B200, 32), options=options)
            for arch, compiled in ((B200, offline), (GB300, runtime)):
                report = inspect_cubin(f"cc{arch}-{path}-{i}", compiled.asm["cubin"])
                launch = (compiled.metadata.num_warps * 32, compiled.metadata.shared,
                          runtime.n_regs if arch == GB300 else None)
                bill(arch, path, compiled.name, report, launch)

    digest = sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    log(f"kernel_sha256={digest} disassembly_and_resource_files={ARTIFACTS}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        log(f"dispatch contract failed: {error}")
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
