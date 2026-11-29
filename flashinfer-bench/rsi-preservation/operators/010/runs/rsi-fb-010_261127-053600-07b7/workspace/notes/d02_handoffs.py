"""Audit the persistent GEMM handoffs on the evaluated kernel's own cubins."""

import inspect
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from m0_smoke import (
    WORKSPACE, ProbeMismatch, ceil_div, check_compiled, kernel, require, torch, trace_launch,
)


CAPS = (8, 12, 96, 48, 4)
VECTOR = re.compile(r"\bR(\d+)\b")
SASS_LINE = re.compile(r"/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([\w.]+)\s*(.*?)\s*;")
SOURCE_LINE = re.compile(r'//## File "([^"]+)", line (\d+)')


def ordered(text, *ops):
    cursor = 0
    for op in ops:
        position = text.find(op, cursor)
        require(position >= 0, f"missing or reordered operation {op}")
        cursor = position + len(op)


def check_ring_wait(region, wait, depth, counter, free):
    barrier, phase = re.findall(r"ttng.wait_barrier (%[\w]+), (%[\w]+),", region)[wait]
    definitions = dict(re.findall(r"^\s*(%\w+) = ([^\n]+)", region, re.M))
    if free:
        match = re.match(r"arith.xori (%\w+), %c1_i32\w* ", definitions[phase])
        require(match, f"free wait does not invert {counter} phase")
        phase = match[1]
    mask = re.match(r"arith.andi (%\w+), %c1_i32\w* ", definitions[phase])
    require(mask, f"missing parity mask for {counter}")
    if depth == 1:
        generation = mask[1]
        require(re.match(fr"%{counter}_\d+$", generation), "one-slot wait uses wrong counter")
        return
    quotient = re.match(fr"arith.divsi (%{counter}_\d+), %c{depth}_i32\w* ",
                        definitions[mask[1]])
    slot = re.match(r"ttg.memdesc_index %\w+\[(%\w+)\]", definitions[barrier])
    require(quotient and slot, f"{counter} wait does not select the ring generation and slot")
    require(re.match(fr"arith.remsi {quotient[1]}, %c{depth}_i32\w* ", definitions[slot[1]]),
            f"{counter} wait uses different counters for the slot and phase")


def check_handoff_lowering(ptx, ttgir, stages, acc_stages):
    epilogue, workers = ttgir.split("partition0(", 1)
    producer, mma = workers.split("partition1(", 1)
    ordered(producer, "ttng.wait_barrier", "ttng.barrier_expect",
            "ttng.async_tma_copy_global_to_local", "ttng.async_tma_copy_global_to_local")
    ordered(mma, "ttng.wait_barrier", "ttng.wait_barrier", "ttng.tc_gen5_mma",
            "ttng.tc_gen5_commit", "scf.yield", "ttng.tc_gen5_commit")
    ordered(epilogue, "ttng.wait_barrier", "ttng.tmem_load", "arith.truncf",
            "ttng.async_tma_store_wait", "ttg.local_store", "ttng.arrive_barrier",
            "ttng.fence_async_shared", "ttng.async_tma_copy_local_to_global",
            "scf.yield", "ttng.async_tma_store_wait")
    check_ring_wait(producer, 0, stages, "step", True)
    check_ring_wait(mma, 0, acc_stages, "wave", True)
    check_ring_wait(mma, 1, stages, "step", False)
    check_ring_wait(epilogue, 0, acc_stages, "wave", False)
    ordered(ptx, "tcgen05.ld.sync", "tcgen05.wait::ld", "cp.async.bulk.wait_group.read",
            "st.shared", "mbarrier.arrive.shared", "fence.proxy.async",
            "cp.async.bulk.tensor.2d.global", "cp.async.bulk.commit_group",
            "cp.async.bulk.wait_group.read")


def words(operand, count=1):
    registers = set()
    for match in VECTOR.finditer(operand):
        start = int(match[1])
        registers.update(range(start, start + count))
    return registers


def operands(opcode, text):
    args = text.split(",")
    if opcode.startswith(("BRA", "BRX", "CALL", "RET", "ST")):
        width = int(opcode.rsplit(".", 1)[1]) // 32 if re.fullmatch(r"STS\.\d+", opcode) else 1
        return set(), words(args[0]) | words(",".join(args[1:]), width)
    if opcode == "LOP3.LUT" and args[0].strip().startswith("P"):
        args = args[1:]  # First operand is the predicate destination.
    dest = args[0].strip()
    if VECTOR.fullmatch(dest) is None:
        return set(), words(",".join(args))
    width = int(opcode.rsplit("x", 1)[1]) if opcode.startswith("LDTM.") else 1
    if opcode.endswith((".64", ".128")):
        width = int(opcode.rsplit(".", 1)[1]) // 32
    return words(dest, width), words(",".join(args[1:]))


def cfg_liveness(cfg, instructions):
    blocks = {}
    successors = defaultdict(set)
    for name, label in re.findall(r'^"([^"]+)"\n\[label="([^\n]+)', cfg, re.M):
        addresses = re.findall(r"(?:<entry>|\\l)(?:\|<exit\d+>)?([0-9a-f]{4,}):", label)
        offsets = [int(offset, 16) for offset in addresses]
        blocks[name] = [offset for offset in offsets if offset in instructions]
    for source, target in re.findall(r'^"([^"]+)":[^\n]+ -> "([^"]+)":', cfg, re.M):
        successors[source].add(target)

    live_in = {name: set() for name in blocks}
    points = {}
    changed = True
    while changed:
        changed = False
        for name, offsets in reversed(list(blocks.items())):
            live = set().union(*(live_in[target] for target in successors[name]))
            for offset in reversed(offsets):
                _, _, definitions, uses = instructions[offset]
                points[offset] = live, uses | (live - definitions)
                live = points[offset][1]
            if live != live_in[name]:
                live_in[name] = live
                changed = True
    require(points, "missing executable instructions in the control flow graph")
    require(all(i > max(points) or instructions[i][1] == "NOP"
                for i in instructions.keys() - points.keys()),
            "disassembly and CFG instruction offsets differ")
    return points


def source_span(function):
    source, line = inspect.getsourcelines(function.fn)
    return range(line, line + len(source))


def sass_peaks(sass, cfg):
    instructions = {}
    line = 0
    for text in sass.splitlines():
        source = SOURCE_LINE.search(text)
        if source:
            line = int(source[2]) if Path(source[1]).name == "kernel.py" else 0
        match = SASS_LINE.search(text)
        if match:
            address, opcode, args = match.groups()
            definitions, uses = operands(opcode, args)
            instructions[int(address, 16)] = line, opcode, definitions, uses
    require(not any(op.startswith(("LDL", "STL")) for _, op, _, _ in instructions.values()),
            "local-memory instructions in persistent cubin")
    liveness = cfg_liveness(cfg, instructions)
    supply = source_span(kernel._read_tiles)
    mma = source_span(kernel._multiply_tiles)
    epilogue = source_span(kernel._write_tiles)
    write_ops = [(i, op) for i, (line, op, _, _) in instructions.items() if line in epilogue]
    loads = [i for i, op in write_ops if op.startswith("LDTM.")]
    stores = [i for i, op in write_ops if op.startswith("STS")]
    waits = [i for i, op in write_ops if op.startswith("DEPBAR.")]
    publishes = [i for i, op in write_ops if op.startswith("UTMASTG.")]
    require(loads and stores and len(waits) == 2 and publishes
            and max(loads) < waits[0] < min(stores) <= max(stores) < min(publishes) < waits[1],
            "expected TMEM reload, previous-store wait, store staging and final drain in cubin")

    fp32 = set()
    peaks = [0] * len(CAPS)
    reload_start = min(loads)
    publish_start = min(publishes)
    for address, (line, op, definitions, _) in instructions.items():
        if address not in liveness:
            continue
        after, before = liveness[address]
        fp32_before = before & fp32
        live_before = len(before - fp32_before)
        fp32.difference_update(definitions)
        if op.startswith("LDTM."):
            fp32.update(definitions)
        peak = max(live_before, len(after - fp32))
        if line in supply:
            peaks[0] = max(peaks[0], peak)
        if line in mma:
            peaks[1] = max(peaks[1], peak)
        if reload_start <= address < publish_start:
            # Conversion and staging can interleave. Count the conversion live set
            # while the current tile still has an outstanding FP32 reload fragment.
            segment = 2 if fp32_before or after & fp32 or op.startswith("F2FP.") else 3
            peaks[segment] = max(peaks[segment], peak)
    peaks[3] = max(peaks[3], *(len(liveness[i][1]) for i in publishes))
    peaks[4] = max(map(len, liveness[waits[1]]))
    return tuple(peaks)


def disassemble(cubin):
    with TemporaryDirectory(dir=WORKSPACE) as temp:
        path = Path(temp) / "matmul.cubin"
        path.write_bytes(cubin)
        sass = subprocess.check_output(["nvdisasm", "-c", "-gi", str(path)], text=True)
        cfg = subprocess.check_output(["nvdisasm", "-c", "-bbcfg", "-poff", str(path)], text=True)
    return sass_peaks(sass, cfg)


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    device = torch.cuda.current_device()
    cap = min(torch.cuda.get_device_properties(device).multi_processor_count,
              int(os.environ["FK_TARGET_SMS"]))
    options = {"device": "cuda", "dtype": torch.float16}
    b = torch.empty((6144, 4096), **options)
    launches = []
    results = []
    wrapped_acc_depths = set()
    cases = zip((16, 32, 64, 128, 192, 972, 8192), dict.fromkeys(kernel._PERSISTENT_CONFIGS))
    with patch.object(kernel._matmul, "run", trace_launch(kernel._matmul, launches)):
        for m, (tm, tn, tk, stages, _, acc_stages) in cases:
            tiles = ceil_div(m, tm) * (6144 // tn)
            workers = min(tiles, cap)
            if acc_stages == 1:
                # An official one-slot case fits a single wave at full cap.
                # Use enough waves for that same real shape to recycle the slot twice.
                workers = min(workers, tiles // 3)
            a = torch.empty((m, 4096), **options)
            c = torch.empty((m, 6144), **options)
            print(f"LAUNCH M={m} grid={workers} S={stages} P={acc_stages}", flush=True)
            before = len(launches)
            with patch.dict(os.environ, FK_TARGET_SMS=str(workers)):
                kernel.run(a, b, c)
                torch.cuda.synchronize()
            require(len(launches) == before + 1, f"unexpected persistent launch count at M={m}")
            compiled, grid = launches[-1]
            require(grid == (workers,), f"unexpected grid at M={m}: {grid}")
            rounds = ceil_div(tiles, workers)
            require((4096 // tk) * rounds > stages, f"M={m} did not wrap the operand ring")
            if rounds > acc_stages:
                wrapped_acc_depths.add(acc_stages)
            resources = check_compiled(compiled, True)
            require(compiled.n_spills == 0, f"M={m} reports {compiled.n_spills} spills")
            check_handoff_lowering(compiled.asm["ptx"], compiled.asm["ttgir"], stages, acc_stages)
            peaks = disassemble(compiled.asm["cubin"])
            print(f"LIVE M={m} {peaks} {resources}", flush=True)
            require(all(peak <= bound for peak, bound in zip(peaks, CAPS)),
                    f"M={m} live words {peaks} exceed caps {CAPS}")
            results.append(f"M={m} S/P={stages}/{acc_stages} q={rounds} {peaks} {resources}")
    require(len(launches) == len(results) == 7, "missing a persistent specialization")
    require(wrapped_acc_depths == {1, 2}, "missing accumulator wraparound coverage")
    for result in results:
        print(result)
    print("RINGS beat t: slot=t%S, ready=(t//S)&1, free=ready^1 from t-S; "
          "tile q: slot=q%P, ready=(q//P)&1, free=ready^1 from q-P")
    print("ORDER operand fill before next free wait; MMA before operand release and tile-ready; "
          "TMEM reload before store q-1 wait before staging; final drain after store q")
    print(f"CAPS supply/MMA/reload/publish/drain={CAPS} spills=0")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except ProbeMismatch as error:
        print(f"Contract mismatch: {error}")
        print("PROBE FAIL max_diff=n/a")
