"""D0.2 schedule and register audit of the cubins used by the seed smoke."""

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from seed_smoke import (
    ORDER, ROOT, SEED_SHA256, GPUTarget, check_metadata, cta_residency_ceiling,
    expected_variant, kernel, launch_workloads, load_problem, triton, workload_views,
)


# Entry through last load, first square through last RSQ, first RSQ through last store.
CAPS = {
    (4, 2, 16, True): {103: (31, 30, 31), 100: (31, 30, 31)},
    (8, 4, 16, True): {103: (31, 30, 31), 100: (31, 30, 31)},
    (16, 4, 8, True): {103: (19, 28, 27), 100: (19, 27, 26)},
    (32, 2, 8, False): {103: (63, 70, 70), 100: (63, 70, 70)},
}
INSTRUCTION = re.compile(
    r"^\s*/\*([0-9a-f]+)\*/\s*(?:(@!?P\d+)\s+)?(\S+)\s*(.*?)\s*;\s*//\s*\|"
    r"\s*(\d+) ([^|]*)\|"
)
INSTRUCTION_PC = re.compile(r"^\s*/\*[0-9a-f]+\*/\s*(?:@|[A-Z])")
GPR = re.compile(r"^R(\d+)\b")
SCALAR_MATH = {"FMUL", "FFMA", "FADD"}
ADDRESS_CONTROL = {
    "BRA", "CS2R", "EXIT", "HFMA2", "IADD3", "IMAD", "ISETP", "LDC", "LDCU",
    "LEA", "LOP3", "P2R", "S2R", "S2UR", "SGXT", "SHF", "USHF",
}


@dataclass(eq=False, frozen=True)
class Value:
    kind: str
    args: tuple = field(repr=False)
    pc: int


def read(registers, operand, half=0):
    register = GPR.match(operand)
    if not register:
        return None
    paired = ".F32x2" in operand
    assert not paired or ".F32x2.HI_LO" in operand, operand
    pair_half = half if paired else 0
    return registers.get(int(register[1]) + pair_half)


def reg(operand):
    return int(GPR.match(operand)[1])


def scalar_sum(value, square_pcs):
    if value.kind == "FADD":
        return scalar_sum(value.args[0], square_pcs) + scalar_sum(value.args[1], square_pcs)
    assert value.kind in {"FMUL", "FFMA"}, value
    a, b, *rest = value.args
    assert a is b and a.kind == "bf16" and a.pc < value.pc, value
    square_pcs.add(value.pc)
    return Counter({a: 1}) + (scalar_sum(rest[0], square_pcs) if rest else Counter())


def reduction(scale, vector, square_pcs):
    """Follow each shuffle/add back to the local FP32 sum of squares."""
    mean, = scale.args
    assert mean.kind == "FFMA" and mean.pc < scale.pc, scale
    value = mean.args[0]
    shuffle_pcs = []
    for offset in (1, 2, 4, 8)[:(128 // vector).bit_length() - 1]:
        assert value.kind == "FADD", value
        current, partner = value.args
        if current.kind == "shuffle":
            current, partner = partner, current
        assert partner.kind == "shuffle" and partner.args == (current, offset), value
        assert current.pc < partner.pc < value.pc < mean.pc, value
        shuffle_pcs.append(partner.pc)
        value = current
    squares = scalar_sum(value, square_pcs)
    assert len(squares) == vector and all(count == 1 for count in squares.values()), squares
    return frozenset(squares), tuple(reversed(shuffle_pcs))


def route_sass(sass, variant):
    rows, warps, vector, full = variant
    registers, liveness, loads, stores = {}, {}, {}, {}
    packs, scales, shuffles, reads, exit_guard = [], [], set(), Counter(), None
    exited = False
    for line in sass.splitlines():
        ins = INSTRUCTION.match(line)
        if not ins:
            assert not INSTRUCTION_PC.match(line), line
            continue
        address, predicate, opcode, operands, live, marks = ins.groups()
        pc = int(address, 16)
        args = operands.rstrip().split(", ")
        liveness[pc] = int(live)
        outputs = {}
        assert not exited or opcode == "BRA", line
        assert opcode != "BRA" or exited, line

        if opcode == "LDG.E.128":
            words = [Value("bf16", (i,), pc) for i in range(8)]
            outputs = dict(zip(range(reg(args[0]), reg(args[0]) + 4), zip(words[::2], words[1::2])))
            loads[pc] = predicate
        elif opcode == "STG.E.128":
            first = reg(args[1])
            stores[pc] = (predicate or exit_guard, [registers.get(r) for r in range(first, first + 4)])
        elif opcode == "PRMT" and args[2] == "0x7632":
            # The next shift uses only the low half, selected from the first input's high half.
            packed = read(registers, args[1])
            if isinstance(packed, tuple):
                outputs[reg(args[0])] = (packed[1], None)
        elif (opcode == "SHF.L.U32" and args[2:] == ["0x10", "RZ"]
              or opcode == "IMAD.U32" and args[2:] == ["0x10000", "RZ"]):
            packed = read(registers, args[1])
            if isinstance(packed, tuple):
                outputs[reg(args[0])] = packed[0]
        elif opcode in SCALAR_MATH or opcode.removesuffix("2") in SCALAR_MATH:
            width = 2 if opcode.endswith("2") else 1
            for half in range(width):
                sources = tuple(read(registers, operand, half) for operand in args[1:])
                reads.update(sources)
                outputs[reg(args[0]) + half] = Value(opcode.removesuffix("2"), sources, pc)
        elif opcode == "SHFL.BFLY":
            assert not predicate and args[0] == "PT" and args[4] == "0x1f", line
            outputs[reg(args[1])] = Value("shuffle", (read(registers, args[2]), int(args[3], 0)), pc)
            shuffles.add(pc)
        elif opcode == "MUFU.RSQ":
            scale = Value("scale", (read(registers, args[1]),), pc)
            outputs[reg(args[0])] = scale
            scales.append(scale)
        elif opcode == "F2FP.BF16.F32.PACK_AB":
            pack = Value("pack", tuple(read(registers, operand) for operand in args[1:]), pc)
            outputs[reg(args[0])] = pack
            packs.append(pack)
        else:
            # Seed-specific whitelist excludes local spills, exchanges and async operations.
            assert opcode.split(".")[0] in ADDRESS_CONTROL, line
            if opcode == "EXIT":
                if predicate:
                    exit_guard = "@!" + predicate[1:] if predicate[1] != "!" else "@" + predicate[2:]
                else:
                    exited = True

        for number, mark in enumerate(marks):
            if mark in "^x":
                registers.pop(number, None)
        registers.update(outputs)

    square_pcs = set()
    scale_rows = {scale: reduction(scale, vector, square_pcs) for scale in scales}
    rows_per_warp = 32 // (128 // vector)
    assert len(scale_rows) == max(1, rows // (warps * rows_per_warp)), len(scale_rows)
    assert Counter(pc for _, chain in scale_rows.values() for pc in chain) == Counter(shuffles)
    activations = Counter(word for words, _ in scale_rows.values() for word in words)
    assert all(count == 1 for count in activations.values()), activations
    act_loads = {word.pc for word in activations}
    weight_loads = set(loads) - act_loads
    assert len(weight_loads) == vector // 8
    assert len(act_loads) == len(stores) == len(scales) * (vector // 8)
    if not full:
        assert all(loads[pc] for pc in act_loads)
        assert all(guard for guard, _ in stores.values())
    assert all(not loads[pc] for pc in weight_loads)

    written, stored_packs, weighted_results = Counter(), Counter(), Counter()
    row_stores = {scale: set() for scale in scales}
    for pc, (_, fragment) in stores.items():
        stored_scales = set()
        for pack in fragment:
            assert pack.kind == "pack" and pack.pc < pc, pack
            stored_packs[pack] += 1
            for result in pack.args:
                assert result.kind == "FMUL" and result.pc < pack.pc and reads[result] == 0, result
                weighted_results[result] += 1
                norm, weight = sorted(result.args, key=lambda x: x.kind != "FMUL")
                assert norm.kind == "FMUL" and weight.kind == "bf16" and weight.pc in weight_loads
                assert norm.pc < result.pc and weight.pc < result.pc
                scale, activation = sorted(norm.args, key=lambda x: x.kind, reverse=True)
                assert scale.kind == "scale" and activation in scale_rows[scale][0]
                assert scale.pc < norm.pc and activation.pc < norm.pc
                stored_scales.add(scale)
                written[activation] += 1
                row_stores[scale].add(pc)
        assert len(stored_scales) == 1, (pc, stored_scales)
    assert written == activations and stored_packs == Counter(packs)
    assert all(count == 1 for count in weighted_results.values())

    ranges = ((min(liveness), max(loads)), (min(square_pcs), scales[-1].pc),
              (scales[0].pc, max(stores)))
    peaks = tuple(max(live for pc, live in liveness.items() if start <= pc <= end)
                  for start, end in ranges)
    return peaks, ranges, scale_rows, row_stores, sorted(loads), sorted(stores)


def audit(compiled, variant, scratch):
    arch = compiled.metadata.target.arch
    rows, warps, _, full = variant
    check_metadata(compiled, warps)
    if not full:
        ptx = compiled.asm["ptx"]
        loads = re.findall(r"@(%p\d+)\s+ld\.global", ptx)
        stores = re.findall(r"@(%p\d+)\s+st\.global", ptx)
        compares = re.findall(r"setp\.lt\.s32\s+(%p\d+),", ptx)
        assert loads == stores and len(loads) == 8 and set(loads) == set(compares)
    binary = scratch / f"{arch}_{rows}.cubin"
    binary.write_bytes(compiled.asm["cubin"])
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", binary], text=True)
    registers = int(re.search(r"\bREG:\s*(\d+)", usage)[1])
    for resource in ("STACK", "LOCAL", "SHARED"):
        assert int(re.search(rf"\b{resource}:\s*(\d+)", usage)[1]) == 0, usage
    residency = cta_residency_ceiling(warps, registers, compiled.metadata.shared)
    assert residency >= 1

    sass = subprocess.check_output(["nvdisasm", "-lrm", "narrow", binary], text=True)
    peaks, ranges, scale_rows, row_stores, loads, stores = route_sass(sass, variant)
    caps = CAPS[variant][arch]
    for segment, peak, cap in zip(("input", "reduction", "normalize_store"), peaks, caps):
        assert peak <= cap, (segment, peak, cap)
    for scale, (values, chain) in scale_rows.items():
        sources = sorted({value.pc for value in values})
        epilogue = sorted(row_stores[scale])
        print(f"ROW_SEQUENCE activation={[hex(pc) for pc in sources]} "
              f"shuffle={[hex(pc) for pc in chain]} rsqrt={scale.pc:#x} "
              f"normalize_weight_pack_verified stores={[hex(pc) for pc in epilogue]}", flush=True)
    print(f"SCHEDULE arch={arch} route={variant} loads={[hex(pc) for pc in loads]} "
          f"stores={[hex(pc) for pc in stores]} windows={ranges} peak_gpr={peaks} caps={caps} "
          f"regs={registers} cta_ceiling={residency} spills=0 async_pipeline=0", flush=True)


def main():
    assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_SHA256
    problem = load_problem()
    assert problem["dps"] and problem["entry"] == "run"
    views = {view["_wl_name"]: view for view in workload_views(problem)}
    assert set(views) == set(ORDER)
    launched = {}
    run = kernel._rmsnorm.run

    def record_launch(*args, grid, warmup, **kwargs):
        compiled = run(*args, grid=grid, warmup=warmup, **kwargs)
        if not warmup:
            variant = tuple(args[4:8])
            assert variant == expected_variant(args[3])
            prior = launched.setdefault(variant, compiled)
            assert prior.asm["cubin"] == compiled.asm["cubin"], variant
        return compiled

    with tempfile.TemporaryDirectory(prefix="seed_schedule_", dir=ROOT / "notes") as tmp:
        scratch = Path(tmp)
        tempfile.tempdir = tmp
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        with patch.object(kernel._rmsnorm, "run", record_launch):
            launch_workloads(views, scratch)
        assert launched.keys() == CAPS.keys()
        for variant, compiled in sorted(launched.items()):
            assert compiled.metadata.target.arch == 103, compiled.metadata.target
            for arch in (compiled.metadata.target.arch, 100):
                print(f"AUDIT arch={arch} route={variant}", flush=True)
                if arch == compiled.metadata.target.arch:
                    audit(compiled, variant, scratch)
                else:
                    cross = triton.compile(compiled.src, target=GPUTarget("cuda", arch, 32),
                                           options={"num_warps": variant[1]})
                    audit(cross, variant, scratch)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
