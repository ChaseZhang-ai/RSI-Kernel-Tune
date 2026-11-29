"""Check the seed's row-reduction schedule on its native and Triton routes."""

from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from unittest.mock import patch

from smoke_seed import CASES, ROOT, SEED_SHA256, checked, resource_usage, smoke

import kernel
import torch
from cuda.bindings import driver

sys.path.insert(0, str(ROOT / "eval"))
from leaderboard import sol_error_stats, sol_tolerance, workload_views


CAPS = {
    "split_four": (37, 28, 28, 31),
    "split_two": (37, 28, 28, 31),
    "whole_row": (45, 38, 36, 46),
    "_unaligned_row": (94, 90, 89, 87),
}
FUNCTION = re.compile(r"^\s*\.section\s+\.text\.([\w.$]+)")
INSTRUCTION = re.compile(r"^\s*/\*[0-9a-f]+\*/\s*(?:@!?\w+\s+)?(\w+(?:\.\w+)*)\s*([^;]*);")
REGISTER = re.compile(r"\bR(\d+)(?!\w)")
GPR = re.compile(r"\|\s*(\d+) ([ :vx^]+)\|")
COUNT = re.compile(r"\|\s*(\d+)\b")


def read_sass(disassembler, image, directory):
    cubin = directory / "image.cubin"
    cubin.write_bytes(image)
    sass = subprocess.check_output([disassembler, "-lrm", "narrow", str(cubin)], text=True)
    functions = {}
    for line in sass.splitlines():
        section = FUNCTION.match(line)
        if section:
            instructions = functions.setdefault(section[1], [])
        instruction = INSTRUCTION.match(line)
        if instruction is None or "// |" not in line:
            continue
        ranges = line.split("//", 1)[1]
        gprs = GPR.match(ranges.strip())
        flags = gprs[2] if gprs else ""
        if gprs and sum(flag != " " for flag in flags) != int(gprs[1]):
            raise ValueError(f"inconsistent lane GPR liveness: {line}")
        columns = ranges.split("|")
        uniform = COUNT.match("|" + columns[3])
        instructions.append((instruction[1], instruction[2], flags,
                             int(uniform[1]) if uniform else 0))
    return functions


def schedule(route, instructions):
    if not any(flags for _, _, flags, _ in instructions):
        raise ValueError(f"{route}: missing lane GPR live ranges")
    ops = [inst[0] for inst in instructions]
    shuffle = ops.index("SHFL.BFLY")
    barriers = [i for i, op in enumerate(ops) if op.startswith("BAR.SYNC")]
    rsqrt = ops.index("MUFU.RSQ")
    before_rsqrt = ops[:rsqrt]
    folds = [i for i, op in enumerate(before_rsqrt) if op.split(".")[0] == "LDS"]
    publishes = [i for i, op in enumerate(before_rsqrt) if op == "STS"]
    loads = [i for i, op in enumerate(ops) if op.startswith("LDG")]
    conversions = [i for i, op in enumerate(ops) if op.startswith("F2FP.BF16")]
    stores = [i for i, op in enumerate(ops) if op.startswith("STG")]
    local = [op for op in ops if op.split(".")[0] in {"LDL", "STL"}]
    masked = route == "_unaligned_row"
    expected_handoffs = 2 if masked else 1
    if (len(publishes) != expected_handoffs or
            len([i for i in barriers if i < rsqrt]) != expected_handoffs or
            not loads[0] < shuffle < publishes[0] < barriers[0] < folds[0] < rsqrt
            or not rsqrt < conversions[0] < stores[0]):
        raise ValueError(f"{route}: unexpected load, reduction or store order")
    if masked and not folds[0] < publishes[1] < barriers[1] < folds[-1] < rsqrt:
        raise ValueError(f"{route}: missing CTA total publication")
    if route == "whole_row" and loads[-1] <= rsqrt:
        raise ValueError(f"{route}: no late weight load")
    if route in {"split_four", "split_two"} and (len(loads) != 3 or loads[-1] >= shuffle):
        raise ValueError(f"{route}: expected both input loads and the weight load before the warp fold")
    if local:
        raise ValueError(f"{route}: local memory instructions {local}")
    exchange_writes = [i for i, op in enumerate(ops) if op.startswith("STS.128")]
    exchange_reads = [i for i, op in enumerate(ops) if op.startswith("LDSM")]
    if (bool(exchange_writes) != bool(exchange_reads) or
            (exchange_writes and not conversions[0] < exchange_writes[0] < exchange_reads[0] < stores[0])):
        raise ValueError(f"{route}: unexpected packed output exchange")

    # Track only known reduction values. Each bit in nvdisasm's narrow lane GPR
    # chart identifies the physical word read, written or kept by that instruction.
    partials = set()
    peaks = [0] * 4
    uniform_peak = 0
    for i, (op, operands, flags, uniform) in enumerate(instructions):
        segment = 0 if i < shuffle else 1 if i <= barriers[0] else 2 if i <= rsqrt else 3
        uniform_peak = max(uniform_peak, uniform)
        active = {r for r, flag in enumerate(flags) if flag != " "}
        reads = {r for r, flag in enumerate(flags) if flag in "vx"}
        writes = {r for r, flag in enumerate(flags) if flag in "^x"}
        partials.intersection_update(active)
        base = op.split(".")[0]
        args = [arg.split(".reuse")[0] for arg in operands.split(", ")]
        squared = base in {"FFMA", "FFMA2", "FMUL", "FMUL2"} and len(args) >= 3 and args[1] == args[2]
        is_partial = (
            i < rsqrt
            and (
                i in folds
                or squared
                or (base in {"FADD", "FADD2", "SHFL", "FMUL"} and bool(reads) and reads <= partials)
                or (base == "FFMA" and any(int(r) in partials for r in REGISTER.findall(args[1])))
            )
        )
        new_partials = (partials - writes) | (writes if is_partial else set())
        # At reassignment count a word against the cap if either live value is
        # outside the reduction, including the word receiving the inverse RMS.
        excluded = (partials - writes) | (new_partials - reads) | (partials & new_partials)
        peaks[segment] = max(peaks[segment], len(active - excluded))
        partials = new_partials
    return {
        "peaks": tuple(peaks),
        "uniform": uniform_peak,
        "exchange": bool(exchange_writes),
        "shared": tuple(ops[i] for i in sorted(publishes + folds + [b for b in barriers if b < rsqrt])),
        "loads_by_segment": tuple(sum(lo <= i < hi for i in loads) for lo, hi in
                                  ((0, shuffle), (shuffle, barriers[0] + 1),
                                   (barriers[0] + 1, rsqrt + 1), (rsqrt + 1, len(ops)))),
    }


def numerical_case(batch, hidden_size, device, offsets, tolerance):
    shapes = [(batch, hidden_size), (batch, hidden_size), (hidden_size,), (batch, hidden_size)]
    tensors = [torch.empty(torch.Size(shape).numel() + offset, device=device, dtype=torch.bfloat16)
               [offset:].view(shape) for shape, offset in zip(shapes, offsets)]
    hidden, residual, weight, output = tensors
    for tensor in tensors[:-1]:
        tensor.normal_()
    output.fill_(float("nan"))
    stage = "lowering or launch"
    try:
        kernel.run(*tensors)
        stage = "synchronization"
        torch.cuda.current_stream(device).synchronize()
    except Exception:
        print(f"SMOKE batch={batch} offsets={offsets} failed during {stage}", flush=True)
        raise
    # Compare the independently computed FP32 expression with a single final cast.
    values = hidden.float() + residual.float()
    factor = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + 1e-6)
    reference = ((values * factor) * weight.float()).bfloat16()
    stats, exceeds = sol_error_stats(output, reference, tolerance)
    if exceeds:
        print(f"SMOKE batch={batch} offsets={offsets} numerical mismatch {stats}", flush=True)
    return stats["max_abs"], exceeds


def verify_launches(disassembler, directory, problems, hidden_size):
    stream = torch.cuda.default_stream()
    native_images = []
    triton_kernels = []
    load_module = driver.cuModuleLoadData
    run_triton = kernel._unaligned_row.run

    def capture_native(data):
        native_images.append(bytes(data))
        return load_module(data)

    def capture_triton(*args, **kwargs):
        compiled = run_triton(*args, **kwargs)
        actual = tuple(arg.data_ptr() % 16 == 0 for arg in args)
        triton_kernels.append((actual, compiled))
        return compiled

    native_facts = {}
    triton_facts = []
    triton_shared = set()
    numerical = []
    with torch.cuda.stream(stream), patch.object(driver, "cuModuleLoadData", capture_native), \
            patch.object(kernel._unaligned_row, "run", capture_triton):
        smoke(CASES[0], stream, hidden_size)
        if len(native_images) != 1:
            raise ValueError(f"expected one native cubin, observed {len(native_images)}")
        for case in CASES[1:]:
            smoke(case, stream, hidden_size)
        print("PROBE PASS max_diff=n/a", flush=True)

        current = checked(driver.cuCtxGetCurrent())
        _, functions = kernel._compile(*torch.cuda.get_device_capability(stream.device), int(current))
        usage = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        for route, function in functions.items():
            if checked(driver.cuFuncGetAttribute(usage, function)) != 0:
                raise ValueError(f"{route}: nonzero native local storage per thread")
        sass = read_sass(disassembler, native_images[0], directory)
        for route in functions:
            native_facts[route] = schedule(route, sass[route])

        torch.manual_seed(303)
        for name, batch, *_ in CASES[:-1]:
            numerical.append(numerical_case(
                batch, hidden_size, stream.device, (0, 0, 0, 0), sol_tolerance(problems[name])))

        tolerance = sol_tolerance(problems["wl2"])
        triton_kernels.clear()
        for aligned in product((False, True), repeat=4):
            offsets = tuple(0 if bit else 1 for bit in aligned)
            if all(aligned):
                offsets = (8, 0, 0, 0)  # 16-byte divisible but fails the 32-byte native route check.
            numerical.append(numerical_case(CASES[0][1], hidden_size, stream.device, offsets, tolerance))
        variants = {key for key, _ in triton_kernels}
        compiled_ids = {id(compiled) for _, compiled in triton_kernels}
        if len(triton_kernels) != 16 or len(variants) != 16 or len(compiled_ids) != 16:
            raise ValueError(f"expected 16 Triton variants, observed {len(variants)} layouts "
                             f"and {len(compiled_ids)} compiled kernels")
        for alignment, compiled in triton_kernels:
            function = driver.CUfunction(compiled.function)
            if checked(driver.cuFuncGetAttribute(usage, function)) != 0:
                raise ValueError(f"{alignment}: nonzero Triton local storage per thread")
            if (compiled.metadata.num_ctas != 1 or compiled.metadata.num_warps != 8 or
                    (getattr(compiled.metadata, "tmem_size", 0) or 0) != 0):
                raise ValueError(f"{alignment}: unexpected Triton launch resources")
            shared = compiled.metadata.shared
            resource_usage(function, 256, shared)
            triton_shared.add(shared)
            sass = read_sass(disassembler, compiled.asm["cubin"], directory)
            triton_facts.append(schedule(compiled.name, sass[compiled.name]))

    max_diff = max(diff for diff, _ in numerical)
    numerically_valid = not any(exceeds for _, exceeds in numerical)
    print("SMOKE synchronized all 8 workloads and 16 fallback alignments. "
          "wl2 split_four launches=1 grid=(32,4,1) block=(448,1,1) "
          "cluster=(1,1,1) dynamic_smem=0", flush=True)
    print(f"PROBE {'PASS' if numerically_valid else 'FAIL'} max_diff={max_diff}", flush=True)

    routes = {route: [fact] for route, fact in native_facts.items()}
    routes["_unaligned_row"] = triton_facts
    for route, facts in routes.items():
        peaks = tuple(map(max, zip(*(fact["peaks"] for fact in facts))))
        orders = Counter(fact["shared"] for fact in facts)
        uniform = max(fact["uniform"] for fact in facts)
        loads = tuple(map(max, zip(*(fact["loads_by_segment"] for fact in facts))))
        exchanges = sum(fact["exchange"] for fact in facts)
        print(f"SASS {route} variants={len(facts)} peaks={peaks} caps={CAPS[route]} "
              f"uniform_peak={uniform} load_counts={loads} packed_exchange={exchanges} "
              "local_bytes/thread=0 local_instructions=0", flush=True)
        for order, count in orders.items():
            print(f"SASS {route} handoff {count}x {' '.join(order)}", flush=True)
        if any(peak > cap for peak, cap in zip(peaks, CAPS[route])):
            raise ValueError(f"{route}: register live-set cap exceeded")
    print(f"SASS masked route shared bytes per CTA={sorted(triton_shared)}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)
    return numerically_valid


def main():
    sha256 = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    if sha256 != SEED_SHA256:
        raise ValueError(f"unexpected seed SHA-256 {sha256}")
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    problems = {row["_wl_name"]: row for row in workload_views(card)}
    if {name: row["workload"]["axes"]["batch_size"] for name, row in problems.items()} != {
            case[0]: case[1] for case in CASES[:-1]}:
        raise ValueError("smoke sizes differ from the official workload group")
    hidden_size = card["definition"]["axes"]["hidden_size"]["value"]
    disassembler = shutil.which("nvdisasm")
    if disassembler is None:
        raise RuntimeError("nvdisasm is required for the row-reduction schedule check")
    print(f"SASS seed_sha256={sha256} runtime_cc={torch.cuda.get_device_capability()}", flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as directory:
        return verify_launches(disassembler, Path(directory), problems, hidden_size)


if __name__ == "__main__":
    try:
        success = main()
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
        sys.exit(1)
    sys.exit(0 if success else 1)
