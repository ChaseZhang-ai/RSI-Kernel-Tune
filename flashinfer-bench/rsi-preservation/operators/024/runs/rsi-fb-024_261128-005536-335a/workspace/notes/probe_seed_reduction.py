"""Certify the staged seed's CTA reduction order and non-accumulator GPR bounds."""

from functools import partial
from inspect import getsourcelines
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
sys.dont_write_bytecode = True

from probe_seed_smoke import card, describe, inspect_launch, kernel, report, torch
from torch.profiler import ProfilerActivity, profile
import triton
from triton.backends.compiler import GPUTarget


B200 = GPUTarget("cuda", 100, 32)
WORKLOAD_PATHS = {
    "wl0": "four_shards_eight_warps",
    "wl1": "four_shards_eight_warps",
    "wl2": "four_shards_four_warps",
    "wl3": "two_shards",
    "wl4": "stream_full",
    "wl5": "stream_tail",
    "wl6": "two_shards",
}
BOUNDS = {
    "four_shards_eight_warps": (14, 10, 9),
    "four_shards_four_warps": (19, 13, 13),
    "two_shards": (19, 21, 20),
    "stream_full": (26, 26, 29),
    "stream_tail": (27, 28, 30),
    "aligned_padded": (25, 33, 34),
    "contiguous_offset": (25, 41, 42),
    "strided_offset": (25, 41, 42),
}
ROW_TOPOLOGY = {
    "four_shards_eight_warps": (4, 8),
    "four_shards_four_warps": (4, 4),
    "two_shards": (2, 4),
}
INSTRUCTION = re.compile(r"/\*([0-9a-f]+)\*/\s+(?:@!?P\w+\s+)?([\w.]+)\b")
LIVENESS = re.compile(r"//\s*\|\s*(\d+) ([ :^vx]+)\|")
SOURCE_LINE = re.compile(r'//## File "[^"]*/kernel\.py", line (\d+)')


def read_binary(compiled, cubin):
    cubin.write_bytes(compiled.asm["cubin"])
    live_sass = subprocess.check_output(
        ["nvdisasm", "-c", "-lrm", "narrow", str(cubin)], text=True,
    )
    line_sass = subprocess.check_output(["nvdisasm", "-c", "-gi", str(cubin)], text=True)
    source_at = {}
    source_line = None
    for line in line_sass.splitlines():
        if "//## File " in line:
            match = SOURCE_LINE.search(line)
            source_line = int(match[1]) if match else None
        if instruction := INSTRUCTION.search(line):
            source_at[instruction[1]] = source_line

    instructions = []
    for line in live_sass.splitlines():
        if instruction := INSTRUCTION.search(line):
            live = LIVENESS.search(line)
            if live is None:
                raise RuntimeError(f"missing GPR liveness at {instruction[1]}")
            address, opcode = instruction.groups()
            instructions.append((address, opcode, int(live[1]), live[2][:-1], source_at[address]))
    return instructions


def segment_peaks(instructions, shuffle, inverse, store):
    reduction_registers = set()
    samples = []
    for index, (_, opcode, count, registers, _) in enumerate(instructions[:store + 1]):
        inputs = {reg for reg, mark in enumerate(registers) if mark in ":vx"}
        outputs = {reg for reg, mark in enumerate(registers) if mark in "^x"}
        has_partial = bool(reduction_registers & inputs)
        reduction_registers.difference_update(outputs)
        # All FP32 ALU, shuffle and shared-load results prior to rsqrt feed the reduction.
        if index < inverse and opcode.split(".")[0] in {
            "FMUL", "FMUL2", "FADD", "FADD2", "FFMA", "FFMA2", "SHFL", "LDS",
        }:
            reduction_registers.update(outputs)
            has_partial |= bool(outputs)
        samples.append((count, has_partial and index <= inverse))
    result = []
    for segment in (samples[:shuffle], samples[shuffle:inverse + 1], samples[inverse + 1:]):
        peak = max(count for count, _ in segment)
        result.append((peak, peak - all(partial for count, partial in segment if count == peak)))
    return tuple(zip(*result))


def check_binary(compiled, path, cubin):
    instructions = read_binary(compiled, cubin)
    opcodes = [opcode.split(".")[0] for _, opcode, _, _, _ in instructions]
    shuffle = opcodes.index("SHFL")
    inverse, = (i for i, inst in enumerate(instructions) if inst[1] == "MUFU.RSQ")
    stores = [i for i, op in enumerate(opcodes) if op == "STG"]
    first_pack = opcodes.index("F2FP")
    exchange = [(i, op) for i, op in enumerate(opcodes) if op in {"STS", "BAR", "LDS"}]
    if ([op for _, op in exchange] != ["STS", "BAR", "LDS", "STS", "BAR", "LDS"]
            or not shuffle < exchange[0][0] < exchange[-1][0] < inverse < first_pack < stores[0]):
        raise RuntimeError("unexpected CTA exchange or store order")

    if path.startswith("stream"):
        activations = [i for i, inst in enumerate(instructions)
                       if inst[1].startswith("LDG.") and ".NA." in inst[1]]
        weights = [i for i, inst in enumerate(instructions)
                   if inst[1].startswith("LDG.") and ".CONSTANT" in inst[1]]
        scales = opcodes[inverse + 1:weights[0]].count("FMUL2") if weights else 0
        if scales != 8 or weights[-1] >= first_pack:
            raise RuntimeError("packed weight load did not follow inverse-RMS scaling")
    else:
        source, first = getsourcelines(kernel._rms_rows.fn)
        weight_line, = (i for i, line in enumerate(source, first) if "weight = tl.load" in line)
        weights = [i for i, inst in enumerate(instructions)
                   if opcodes[i] == "LDG" and inst[4] == weight_line]
        activations = [i for i, op in enumerate(opcodes) if op == "LDG" and i not in weights]
        if not weights or not shuffle < min(weights) <= max(weights) < exchange[0][0]:
            raise RuntimeError("row weight loads did not overlap the warp reduction")
    if not activations or max(activations) >= shuffle:
        raise RuntimeError("activation loads did not precede the first warp shuffle")

    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    registers, stack, static_shared, local = map(int, re.search(
        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)", resources,
    ).groups())
    metadata = compiled.metadata
    threads = metadata.num_warps * 32
    per_cta = triton.cdiv(registers * 32, 256) * 256 * metadata.num_warps
    shared = static_shared + metadata.shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    if stack or local or "LDL" in opcodes or "STL" in opcodes:
        raise RuntimeError("binary contains spill or local-stack allocation")
    if (threads > 1024 or registers > 255 or per_cta > 65536 or shared > 48 * 1024
            or metadata.num_ctas != 1 or tmem or getattr(metadata, "global_scratch_size", 0)):
        raise RuntimeError(f"B200 resource check failed for {metadata}")
    shared_per_cta = triton.cdiv(shared, 256) * 256
    resident = min(32, 2048 // threads, 65536 // per_cta, (228 * 1024) // max(1, shared_per_cta))
    raw, non_acc = segment_peaks(instructions, shuffle, inverse, stores[-1])

    def address(index):
        return "0x" + instructions[index][0]

    report(f"{path} target={metadata.target.arch} registers={registers} spills=0 "
           f"shared_static={static_shared} shared_dynamic={metadata.shared} tmem={tmem} "
           f"resident_cta_bound={resident} lanes={threads} "
           f"load_x={address(activations[0])}..{address(activations[-1])} "
           f"shuffle={address(shuffle)} load_w={address(weights[0])}..{address(weights[-1])} "
           f"exchange={','.join(address(i) for i, _ in exchange)} "
           f"rsqrt={address(inverse)} pack={address(first_pack)} "
           f"store={address(stores[0])}..{address(stores[-1])} "
           f"gpr_peaks={raw} nonacc_peaks={non_acc} bounds={BOUNDS[path]}")
    if any(peak > bound for peak, bound in zip(non_acc, BOUNDS[path])):
        raise RuntimeError(f"{path} exceeds its segmented GPR budget")


def check_launch(label, path, tensors, cubin, certified):
    stage = "compilation"
    launches = []
    try:
        with (
            patch.object(kernel._rms_rows, "run", partial(
                inspect_launch, launches, "_rms_rows", kernel._rms_rows.run,
            )),
            patch.object(kernel._rms_stream, "run", partial(
                inspect_launch, launches, "_rms_stream", kernel._rms_stream.run,
            )),
        ):
            kernel.run(*tensors)
        stage = "dispatch"
        (name, grid, knobs, compiled), = launches
        batch, width = tensors[0].shape
        if path.startswith("stream"):
            full = path == "stream_full"
            if (name, grid, knobs["ROWS"], knobs["EVEN_TILE"], knobs["num_warps"]) != (
                "_rms_stream", (triton.cdiv(batch, 2),), 2, full, 8,
            ) or full != (batch % 2 == 0):
                raise RuntimeError(f"unexpected packed dispatch {(name, grid, knobs)}")
        else:
            shards, warps = ROW_TOPOLOGY.get(path, (1, 4))
            if (name, grid, knobs["SHARDS"], knobs["num_warps"]) != (
                "_rms_rows", (batch, shards), shards, warps,
            ):
                raise RuntimeError(f"unexpected row dispatch {(name, grid, knobs)}")
        if knobs["HIDDEN"] != width or knobs["num_stages"] != 1:
            raise RuntimeError(f"unexpected tile or stage count in {knobs}")

        stage = "binary load"
        _ = compiled.run
        if compiled.n_spills:
            raise RuntimeError(f"driver reported {compiled.n_spills} spills")
        stage = "launch"
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as trace:
            kernel.run(*tensors)
            stage = "synchronization"
            torch.cuda.synchronize()
        stage = "activity count"
        activities = card._kernel_events(trace)
        if len(activities) != 1 or name not in activities[0][0]:
            raise RuntimeError(f"expected one completed {name} activity, got {activities}")
        report(f"{label} path={path} grid={grid} completed_kernels=1")

        stage = "binary verification"
        key = path, compiled.hash
        if key not in certified:
            check_binary(compiled, path, cubin)
            if compiled.metadata.target != B200:
                options = {key: knobs[key] for key in ("num_warps", "num_stages", "enable_fp_fusion")}
                stage = "B200 cross-compilation"
                b200 = triton.compile(compiled.src, target=B200, options=options)
                stage = "B200 binary verification"
                check_binary(b200, path, cubin)
            certified.add(key)
    except Exception as error:
        raise RuntimeError(f"{label}: {stage}: {error}") from error


def fallback_tensors():
    width = 2048
    options = dict(dtype=torch.bfloat16, device="cuda")
    for path, batch, pitch, offset, step in (
        ("aligned_padded", 6, width + 16, 0, 1),
        ("contiguous_offset", 80, width, 1, 1),
        ("strided_offset", 6, width * 2, 1, 2),
    ):
        size = batch * pitch + offset
        columns = slice(0, width * step, step)
        x = torch.ones(size, **options)[offset:].view(batch, pitch)[:, columns]
        y = torch.empty(size, **options)[offset:].view(batch, pitch)[:, columns]
        w = torch.ones(width * step + offset, **options)[offset::step]
        yield path, (x, w, y)


def main(cubin):
    report("B200 seed 106629 SOL=0.677491 workloads=7/7; checking the CTA reduction contract")
    torch.manual_seed(card.SOL_SEED)
    card._apply_b200_memory_cap()
    certified = set()
    for view in card.workload_views(card.load_problem()):
        label = view["_wl_name"]
        path = WORKLOAD_PATHS[label]
        tensors = card.gen_inputs(view, "cuda") + card.allocate_outputs(view, "cuda")
        describe(view, "correctness", tensors)
        check_launch(f"{label}/correctness", path, tensors, cubin, certified)
        pool = card._Shifted(tensors, card.SOL_WARMUP + card.SOL_ITERS + 1, card.SOL_SEED)
        pool.i = card.SOL_WARMUP
        shifted = pool.next()
        describe(view, "shifted", shifted)
        check_launch(f"{label}/shifted", path, shifted, cubin, certified)
        del shifted, pool, tensors
    for path, tensors in fallback_tensors():
        describe({"_wl_name": path}, "fallback", tensors)
        check_launch(path, path, tensors, cubin, certified)


if __name__ == "__main__":
    try:
        with TemporaryDirectory(prefix=".rms-reduction-", dir=Path(__file__).resolve().parents[1]) as tmp:
            os.environ["TRITON_CACHE_DIR"] = str(Path(tmp) / "triton")
            main(Path(tmp) / "reduction.cubin")
    except Exception as error:
        report(f"{type(error).__name__}: {error}")
        print("PROBE FAIL max_diff=n/a", flush=True)
    else:
        print("PROBE PASS max_diff=n/a", flush=True)
