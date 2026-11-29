"""Verify the public launch schedule and live GPR caps for the starter."""

from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import traceback
from unittest.mock import patch

import dispatch_smoke as smoke


# Load/unpack, reduction, epilogue, allocated GPRs, and shared bytes per CTA.
BUDGETS = {
    "4s8w": (14, 14, 9, 18, 32),
    "4s4w": (16, 16, 13, 22, 16),
    "2s4w": (18, 20, 20, 25, 16),
    "even": (19, 26, 29, 32, 32),
    "odd": (21, 27, 30, 32, 32),
    "full": (22, 31, 34, 38, 16),
    "x": (21, 31, 34, 39, 16),
    "w": (27, 38, 36, 45, 16),
    "y": (24, 32, 34, 39, 4096),
    "strided": (24, 40, 42, 48, 16),
}

INSTRUCTION = re.compile(r"/\*([\da-f]+)\*/\s+([^;]+);\s*//\s*\|\s*(\d+) (.*?) \|")
DESTINATION = re.compile(r"\bR(\d+)\b")
SQUARE_OPS = {"FMUL", "FMUL2", "FFMA", "FFMA2"}
PARTIAL_OPS = SQUARE_OPS | {"FADD", "FADD2", "SHFL", "LDS"}


def specialization(args, expected):
    name, (_, shards, _), threads = expected
    if name == "_rms_stream":
        return "odd" if args[0].shape[0] % 2 else "even"
    if shards > 1:
        return f"{shards}s{threads // 32}w"
    if args[0].stride(1) != 1:
        return "strided"
    return next((label for label, tensor in zip("xwy", args) if tensor.data_ptr() % 16), "full")


def analyze_schedule(disassembly, label):
    instructions = []
    for address, operation, count, live in INSTRUCTION.findall(disassembly):
        words = operation.strip().split(maxsplit=1)
        predicated = words[0].startswith("@")
        if predicated:
            words = words[1].split(maxsplit=1)
        opcode = words[0]
        operands = words[1] if len(words) > 1 else ""
        assert sum(marker != " " for marker in live) == int(count), (address, live, count)
        instructions.append((address, opcode, operands, predicated, live))

    def positions(*opcodes):
        return [i for i, insn in enumerate(instructions) if insn[1].split(".")[0] in opcodes]

    loads = positions("LDG")
    stores = positions("STG")
    pack = positions("F2FP")
    warp = positions("SHFL")
    first_square = positions(*SQUARE_OPS)[0]
    scratch_write = positions("STS")[0]
    scratch_read = positions("LDS")[0]
    barriers = positions("BAR")
    reciprocal, = positions("MUFU")
    assert instructions[reciprocal][1] == "MUFU.RSQ"
    assert loads[0] < first_square < warp[0] < scratch_write < barriers[0]
    assert barriers[0] < scratch_read < warp[-1] < barriers[1] < reciprocal
    assert reciprocal < pack[0] <= pack[-1] < stores[-1]
    if label in {"even", "odd"}:
        assert len(loads) == 2 and reciprocal < loads[1] < pack[0]
        assert all(".256" in instructions[i][1] for i in loads + stores)
        guarded = any(instructions[i][3] for i in positions("EXIT") if pack[0] < i < stores[-1])
        assert (guarded or all(instructions[i][3] for i in stores)) == (label == "odd")
    else:
        assert warp[0] < loads[-1] < scratch_write
    if label == "y":
        matrix_read = positions("LDSM")
        assert pack[-1] < positions("STS")[-1] < barriers[-1] < matrix_read[0] < stores[0]

    peaks = [0, 0, 0]
    old_partials = set()
    for i, (_, opcode, operands, _, live) in enumerate(instructions):
        stage = 0 if i < first_square else (1 if i <= reciprocal else 2)
        # Every FP arithmetic result in the reduction is a statistic partial.
        # Shuffle and shared reads are the other definitions of partials.
        new_partials = set()
        base = opcode.split(".")[0]
        if stage == 1 and base in PARTIAL_OPS:
            destination = int(DESTINATION.search(operands).group(1))
            width = 2 if base in {"FMUL2", "FFMA2", "FADD2"} else 1
            new_partials = set(range(destination, destination + width))
        working = 0
        surviving_partials = set()
        for reg, marker in enumerate(live):
            if marker == " ":
                continue
            # ^ defines, v reads, and x reads and overwrites.
            # An address/activation and a partial can share an x column.
            if marker == "^":
                partial_only = reg in new_partials
            elif marker == "x":
                partial_only = reg in new_partials and reg in old_partials
            else:
                partial_only = reg in old_partials
            working += not partial_only
            if (marker in "^x" and reg in new_partials) or (marker in ":v" and partial_only):
                surviving_partials.add(reg)
        old_partials = surviving_partials
        peaks[stage] = max(peaks[stage], working)

    order = [loads[0], first_square, warp[0], loads[-1], scratch_write, reciprocal, pack[0], stores[-1]]
    return tuple(peaks), "/".join(instructions[i][0] for i in order)


def run_probe():
    verify_launch = smoke.verify_launch
    compiled = []
    reports = {}
    binaries = {}
    workspace = Path.cwd()

    with TemporaryDirectory(prefix="cta-schedule-", dir=workspace) as tmp, ExitStack() as stack:
        for jit in (smoke.kernel._rms_rows, smoke.kernel._rms_stream):
            def capture(*args, run=jit.run, **kwargs):
                result = run(*args, **kwargs)
                compiled.append(result)
                return result

            stack.enter_context(patch.object(jit, "run", capture))

        def verify(launches, args, expected):
            compiled.clear()
            message = verify_launch(launches, args, expected)
            if expected is None:
                assert not compiled
                return message

            image, = compiled
            label = specialization(args, expected)
            assert binaries.setdefault(label, image.hash) == image.hash, label
            _, _, _, registers, static, dynamic, local = launches[0]
            *caps, allocation_cap, shared_cap = BUDGETS[label]
            assert registers <= allocation_cap and local == 0, (label, message)
            assert static + dynamic <= shared_cap, (label, message)
            if label not in reports:
                cubin = Path(tmp) / f"{label}.cubin"
                cubin.write_bytes(image.asm["cubin"])
                sass = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", cubin], text=True)
                peaks, order = analyze_schedule(sass, label)
                assert all(peak <= cap for peak, cap in zip(peaks, caps)), (label, peaks, caps)
                reports[label] = f"{label} GPR={peaks} alloc={registers} shared={static + dynamic} local={local} PC={order}"
            return message

        stack.enter_context(patch.object(smoke, "verify_launch", verify))
        device = smoke.torch.device("cuda")
        with smoke.cuda_kernel_trace() as launches:
            smoke.smoke_card(launches, device)
            smoke.smoke_layouts(launches, device)

    assert reports.keys() == BUDGETS.keys(), reports.keys()
    print(f"kernel.py SHA-256 {sha256(Path(smoke.kernel.__file__).read_bytes()).hexdigest()}")
    print("Card wls: wl1,wl0,wl2,wl3,wl4,wl5,wl6 (original and shifted allocations)")
    print("PC order: first load / first square / first shuffle / last weight load / first shared store / rsqrt / first pack / last store")
    for report in reports.values():
        print(report)


if __name__ == "__main__":
    try:
        run_probe()
    except AssertionError:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
