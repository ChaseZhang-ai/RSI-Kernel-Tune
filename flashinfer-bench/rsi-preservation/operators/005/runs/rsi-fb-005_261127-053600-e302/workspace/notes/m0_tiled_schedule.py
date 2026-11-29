"""Inspect rung A for the compiled specializations that run launches."""

from dataclasses import dataclass
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
from cupti import cupti

from m0_smoke import K, N, ROWS, expected_launch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


@dataclass
class Instruction:
    pc: int
    op: str
    args: str
    live: set[int]
    writes: set[int]


def read_sass(text):
    instructions = []
    labels = {}
    for line in text.splitlines():
        code, _, annotation = line.partition("//")
        label = re.fullmatch(r"(\.L\w+):", code.strip())
        if label:
            labels[label[1]] = len(instructions)
            continue
        fields = annotation.split("|")
        if len(fields) < 6:
            continue
        if re.search(r"#\s+0123456789", fields[1]):
            width = len(fields[1].split()[-1])
        match = re.search(r"/\*([\da-f]+)\*/\s+(?:@!?\w+\s+)?([\w.]+)\s*(.*?)\s*;", code)
        if not match:
            continue
        count, _, register_map = fields[1].lstrip().partition(" ")
        register_map = register_map[:width]
        live = {i for i, cell in enumerate(register_map) if cell != " "}
        if len(live) != int(count):
            raise ValueError(f"nvdisasm live register count mismatch at {match[1]}")
        writes = {i for i, cell in enumerate(register_map) if cell in "^x"}
        instructions.append(Instruction(int(match[1], 16), match[2], match[3], live, writes))
    return instructions, labels


def registers(operand, width=1):
    match = re.fullmatch(r"R(\d+)(?:\.reuse)?", operand.strip())
    return set(range(int(match[1]), int(match[1]) + width)) if match else set()


def mma_registers(inst):
    dst, a, b, acc = inst.args.split(",")
    return registers(dst, 4), registers(a, 4) | registers(b, 2), registers(acc, 4)


def accumulator_liveness(code, first_mma):
    # Recover loop live-ins from the first uses of the HMMA accumulator inputs.
    # Walk back to their initialization, then follow accumulator definitions through
    # every HMMA, tensor-memory read, and FP32-to-FP16 conversion.
    initial = set()
    defined = set()
    for inst in code:
        if inst.op == "HMMA.16816.F32":
            dst, _, src = mma_registers(inst)
            initial |= src - defined
            defined |= dst
    next_acc = initial.copy()
    accumulator = [set() for inst in code]
    for i in reversed(range(first_mma)):
        inst = code[i]
        accumulator[i] = next_acc & inst.live
        next_acc -= inst.writes

    acc = initial
    for i in range(first_mma, len(code)):
        inst = code[i]
        if inst.op == "HMMA.16816.F32":
            dst, operands, src = mma_registers(inst)
            if src - acc:
                raise ValueError(f"unclassified HMMA accumulator input at {inst.pc:#x}")
            accumulator[i] = ((acc | dst) - operands) & inst.live
            acc = (acc - src) | dst
        elif inst.op.startswith("LDTM."):
            width = int(re.search(r"\.x(\d+)", inst.op)[1])
            acc = registers(inst.args.split(",")[0], width)
            accumulator[i] = acc & inst.live
        elif inst.op.startswith("F2FP.F16.F32"):
            dst, a, b = inst.args.split(",")
            src = registers(a) | registers(b)
            if src - acc:
                raise ValueError(f"unclassified conversion input at {inst.pc:#x}")
            # If it aliases an FP32 input, the packed half result counts as
            # non-accumulator at the conversion instruction.
            accumulator[i] = (acc - registers(dst)) & inst.live
            acc -= src
        else:
            accumulator[i] = acc & inst.live
            if acc & inst.writes:
                raise ValueError(f"unclassified accumulator write at {inst.pc:#x}")
    return accumulator


def locate_tool():
    tool = shutil.which("nvdisasm")
    if tool:
        return tool
    for cuda in sorted(Path("/usr/local").glob("cuda*"), reverse=True):
        tool = cuda / "bin/nvdisasm"
        if tool.is_file():
            return str(tool)
    raise FileNotFoundError("nvdisasm is required to inspect the launched cubin")


def schedule(compiled, cubin, tool, report=True):
    cubin.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output([tool, "-c", "-novliw", "-lrm", "narrow", str(cubin)], text=True)
    code, labels = read_sass(sass)
    ptx = compiled.asm["ptx"]
    ttgir = compiled.asm["ttgir"]
    long = bool(getattr(compiled.metadata, "tmem_size", 0))
    mma = "UTCHMMA" if long else "HMMA.16816.F32"
    mm = [i for i, inst in enumerate(code) if inst.op == mma]
    stage_wait = next(i for i, inst in enumerate(code)
                      if inst.op == "DEPBAR.LE" and inst.args == "SB0, 0x2")
    final_wait = next(i for i, inst in enumerate(code)
                      if inst.op == "DEPBAR.LE" and inst.args == "SB0, 0x0")
    convert = next(i for i, inst in enumerate(code) if inst.op.startswith("F2FP.F16.F32"))
    store = max(i for i, inst in enumerate(code) if inst.op.startswith("STG"))
    backedge = max(i for i in range(mm[-1], final_wait) if code[i].op.startswith("BRA")
                   and any(target in code[i].args and idx < i for target, idx in labels.items()))
    newer = [i for i in range(mm[0], backedge) if code[i].op.startswith("LDGSTS")]
    phase_waits = [i for i in range(mm[0], convert)
                   if code[i].op.startswith("SYNCS.PHASECHK")]
    pairs = re.findall(r"ttg.local_alloc .*?-> !ttg.memdesc<(\d+x\d+x\d+xf16)", ttgir)
    copy_ir = re.findall(r"ttg.async_copy_global_to_local %([ab])_ptrs\w*", ttgir)
    group_markers = [i for i in range(stage_wait) if code[i].op == "LDGDEPBAR"]
    starts = [0, *(i + 1 for i in group_markers[:-1])]
    prologue_copies = [next(inst for inst in code[begin:end] if inst.op.startswith("LDGSTS"))
                       for begin, end in zip(starts, group_markers)]
    assert copy_ir[:4] == list("abab") and len(prologue_copies) == 4
    assert len(pairs) == 2 and stage_wait < mm[0] < mm[-1] < final_wait < convert < store
    assert set(re.findall(r"cp\.async\.wait_group\s+(\d+);", ptx)) >= {"2", "0"}

    acc = accumulator_liveness(code[:store + 1], mm[0])
    segments = (range(mm[0]), range(mm[0], backedge + 1),
                range(backedge + 1, convert), range(convert, store + 1))
    peaks = []
    for segment in segments:
        peaks.append(tuple(max(values) for values in zip(*(
            (len(code[i].live - acc[i]), len(acc[i]), len(code[i].live)) for i in segment
        ))))

    operand_regs = set()
    rf_ab_peak = 0
    if not long:
        for i, inst in enumerate(code[:mm[-1] + 1]):
            before = operand_regs.copy()
            operand_regs -= inst.writes
            if inst.op.startswith("LDSM"):
                operand_regs |= inst.writes
            rf_ab_peak = max(rf_ab_peak, len((before | operand_regs) & (inst.live - acc[i])))

    if long:
        assert len(phase_waits) == 2
        assert "ttng.tc_gen5_mma" in ttgir and "ttng.tmem_load" in ttgir
        assert re.search(r"tcgen05\.wait::ld\.sync\.aligned", ptx)
        issue = (f"MMA {code[mm[0]].pc:x}, copy K2 @{code[newer[0]].pc:x}, "
                 f"issue next MMA {code[mm[-4]].pc:x}, prior phase wait @{code[phase_waits[0]].pc:x}")
        read = next(inst for inst in code if inst.op.startswith("LDTM"))
        next_tile = next(inst for inst in code[store + 1:] if inst.op.startswith("BRA"))
        drain = (f"final phase @{code[phase_waits[-1]].pc:x}, "
                 f"copy wait0 @{code[final_wait].pc:x}, {read.op}/scoreboard @{read.pc:x}")
        epilogue = f"next tile @{next_tile.pc:x}"
    else:
        assert "tt.dot" in ttgir and "ttg.local_load" in ttgir
        loader = next(inst for inst in code[stage_wait:mm[0]] if inst.op.startswith("LDSM"))
        interleaves = sum(i < mm[-1] for i in newer)
        issue = (f"LDSM @{loader.pc:x}, HMMA {code[mm[0]].pc:x}-{code[mm[-1]].pc:x}, "
                 f"new copy @{code[newer[0]].pc:x}, {interleaves} new copies before last HMMA")
        drain = f"copy wait0 @{code[final_wait].pc:x}, HMMA register RAW"
        epilogue = "CTA exit"
    if report:
        print(f"  TTGIR async_copy_global_to_local {'/'.join(pairs)}, async_wait(2/0), "
              f"{'tc_gen5_mma/tmem_load' if long else 'local_load/tt.dot'}")
        copies = "/".join(f"{inst.pc:x}" for inst in prologue_copies)
        print(f"  SASS A0/B0/A1/B1 @{copies}, wait2 @{code[stage_wait].pc:x} "
              f"for older pair + CTA barrier; {issue}")
        print(f"  {drain}; F2FP/STG @{code[convert].pc:x}/{code[store].pc:x}, {epilogue}")
        print(f"  A/B fragment peak={rf_ab_peak} GPR, younger supply in smem; "
              "live GPR peaks(nonacc,acc,total) "
              + " ".join(f"{name}={v}" for name, v in zip(("pro", "loop", "drain", "out"), peaks)))

    return max(len(inst.live) for inst in code), sum(
        inst.op.startswith(("LDL", "STL")) for inst in code
    )


class CaptureLaunch:
    def __init__(self, jit_function, launches):
        self.jit_function = jit_function
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.jit_function[grid]

        def capture(*args, **kwargs):
            self.launches.append(launch(*args, **kwargs))

        return capture


def collect_launches(inputs):
    result = []
    records = []
    kind = cupti.ActivityKind.CONCURRENT_KERNEL

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                grid = (act.grid_x, act.grid_y, act.grid_z)
                block = (act.block_x, act.block_y, act.block_z)
                shared = act.static_shared_memory + act.dynamic_shared_memory
                records.append((grid, block, shared, act.registers_per_thread))

    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
    try:
        for args in inputs:
            start = len(records)
            kernel.run(*args)
            torch.cuda.synchronize()
            cupti.activity_flush_all(0)
            result.append(records[start:])
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()
    return result


def resource_cap(block, shared, regs, tmem):
    threads = block[0] * block[1] * block[2]
    warps = threads // 32
    if not (warps and regs):
        return 0
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    shared_rounded = ((shared + 127) // 128) * 128
    # The resident CTA bound includes the warp scheduler's allocation partitions.
    reg_bound = 4 * (16384 // regs_per_warp) // warps
    limits = [32, 64 // warps, 2048 // threads, reg_bound]
    if shared:
        limits.append((228 * 1024) // shared_rounded)
    if tmem:
        tmem_rounded = max(32, 1 << (tmem - 1).bit_length())
        limits.append(512 // tmem_rounded)
    return min(limits)


def main():
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    sm_limit = min(sm_count, int(os.environ.setdefault("FK_TARGET_SMS", "148")))
    options = {"device": "cuda", "dtype": torch.float16}
    inputs = [(torch.empty((m, K), **options), torch.empty((N, K), **options),
               torch.empty((m, N), **options)) for m in ROWS]

    compiled = []
    names = ("_gemv", "_gemm", "_persistent_gemm")
    wrappers = {name: CaptureLaunch(getattr(kernel, name), compiled) for name in names}
    with patch.multiple(kernel, **wrappers):
        for args in inputs:
            kernel.run(*args)
            torch.cuda.synchronize()
    activities = collect_launches(inputs)
    assert len(compiled) == len(ROWS)
    groups = {}
    matched = 0
    for i, (m, obj, records) in enumerate(zip(ROWS, compiled, activities)):
        print(f"[MEASURED] wl{i} M={m} activity={records}")
        if len(records) != 1 or records[0][:2] != expected_launch(m, sm_limit):
            continue
        matched += 1
        key = obj.kernel, records[0][1:]
        groups.setdefault(key, (obj, records[0], []))[2].append(i)

    tool = locate_tool()
    ok = matched == len(ROWS)
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
        cubin = Path(temp) / "launched.cubin"
        for obj, (_, block, shared, regs), workloads in groups.values():
            tmem = getattr(obj.metadata, "tmem_size", 0) or 0
            cap = resource_cap(block, shared, regs, tmem)
            print(f"[MEASURED] rung A {obj.name} wl={','.join(map(str, workloads))} "
                  f"stages={obj.metadata.num_stages} regs={regs} smem={shared} "
                  f"tmem_cols={tmem} spills={obj.n_spills} CTA_cap={cap}")
            ok &= (0 < regs <= 255 and 0 < cap and shared <= 227 * 1024 and tmem <= 512
                   and block[0] <= 1024 and regs == obj.n_regs and obj.n_spills == 0
                   and obj.metadata.shared <= shared)
            if obj.name == "_gemv":
                continue
            try:
                peak, local_ops = schedule(obj, cubin, tool)
            except (AssertionError, ValueError, IndexError, StopIteration) as exc:
                print(f"  Failed to establish the tiled schedule for {obj.name}: {exc}")
                ok = False
                continue
            if peak > regs or local_ops:
                print(f"  Unexpected SASS resources live_GPR_peak={peak} local_ops={local_ops}")
            ok &= peak <= regs and local_ops == 0
    print(f"[MEASURED] one launch with expected grid/block for {matched}/{len(ROWS)} workloads")
    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
