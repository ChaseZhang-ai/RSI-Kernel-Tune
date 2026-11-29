"""Smoke the card entry and audit schedule and liveness in its launched cubins."""
from contextlib import ExitStack
import inspect
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["TRITON_DISABLE_LINE_INFO"] = "0"

import torch

from rmsnorm_smoke import CARD_BATCHES, ROOT, make_tensors, trace_call
import kernel


# Feed, warp reduction, cross-warp exchange, output. Count all live GPR words.
CASES = {
    ("aligned", 7): (28, 256, (28, 22, 23, 22)),
    ("aligned", 34): (68, 256, (28, 22, 22, 22)),
    ("aligned", 14509): (14509, 128, (51, 58, 57, 54)),
    ("misaligned", 7): (7, 128, (76, 72, 72, 70)),
    ("strided", 34): (34, 128, (76, 73, 72, 70)),
}
INSTRUCTION = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(?:@!?P\d+\s+)?([A-Z][\w.]*)[^;]*;")
LIVE_COUNT = re.compile(r"//\s*\|\s*(\d+)\s*\|")
LOCATION = re.compile(r'//## File "([^"]+)", line (\d+)')


def disassemble(path, symbol, *, count_liveness):
    options = ["--life-range-mode", "count"] if count_liveness else ["--print-line-info"]
    output = subprocess.check_output(["nvdisasm", *options, str(path)], text=True)
    in_kernel = False
    source_line = None
    instructions = {}
    for line in output.splitlines():
        if line.startswith(f"{symbol}:"):
            in_kernel = True
        elif in_kernel and line.lstrip().startswith(".section"):
            break
        if not in_kernel:
            continue
        location = LOCATION.search(line)
        if location:
            source_line = int(location[2]) if Path(location[1]).name == "kernel.py" else None
        instruction = INSTRUCTION.match(line)
        if instruction:
            live = LIVE_COUNT.search(line)
            attr = int(live[1]) if live else 0
            instructions[int(instruction[1], 16)] = (instruction[2], attr if count_liveness else source_line)
    return instructions


def audit_sass(compiled, jit, cubin, caps):
    cubin.write_bytes(compiled.asm["cubin"])
    live = disassemble(cubin, compiled.name, count_liveness=True)
    loc = disassemble(cubin, compiled.name, count_liveness=False)
    source, start = inspect.getsourcelines(jit.fn)
    loads = {}
    for operand in ("h", "r", "w"):
        source_lines = {number for number, text in enumerate(source, start)
                        if f"tl.load({operand}_ptr " in text}
        loads[operand] = [pc for pc, (op, line) in loc.items()
                          if op.startswith("LDG") and line in source_lines]

    def pcs(opcode):
        return [pc for pc, (op, _) in live.items() if op.startswith(opcode)]

    shuffle, partial, exchange = pcs("SHFL"), pcs("STS"), pcs("LDS")
    sync, rsqrt, store = pcs("BAR.SYNC"), pcs("MUFU.RSQ"), pcs("STG")
    shape = (len(partial), len(exchange), len(sync), len(rsqrt))
    if shape != (2, 2, 2, 1) or not shuffle or not store or not all(loads.values()):
        counts = {operand: len(addresses) for operand, addresses in loads.items()}
        print(f"unexpected disassembly exchange={shape} load_counts={counts}")
        return False

    first_shuffle, publish, broadcast, last_store = shuffle[0], partial[0], exchange[-1], store[-1]
    bounds = (0, first_shuffle, publish, broadcast + 1, last_store + 1)
    peaks = tuple(max(words for pc, (_, words) in live.items() if lo <= pc < hi)
                  for lo, hi in zip(bounds, bounds[1:]))
    matching_disassembly = all(loc.get(pc, (None,))[0] == op
                               for pc, (op, _) in live.items() if pc <= last_store)
    peak_ok = matching_disassembly and all(peak <= cap for peak, cap in zip(peaks, caps))

    weight = loads["w"]
    activation_last = max(loads["h"] + loads["r"])
    activation_order = activation_last < first_shuffle
    weight_overlap = any(max(weight) < pc < publish for pc in shuffle)
    exchange_order = publish < sync[0] < exchange[0] < partial[1] < sync[1] < broadcast
    pack = [pc for pc in pcs("F2FP.BF16") if rsqrt[0] < pc < last_store]
    output_order = broadcast < rsqrt[0] and bool(pack) and any(rsqrt[0] < pc < max(pack) for pc in pcs("FMUL"))
    local_ops = pcs("LDL") + pcs("STL")
    print(f"GPR peaks={peaks} caps={caps} weight=0x{min(weight):x}..0x{max(weight):x} "
          f"shuffles_before_publish={[hex(pc) for pc in shuffle if pc < publish]} "
          f"publish=0x{publish:x} broadcast=0x{broadcast:x} rsqrt=0x{rsqrt[0]:x} "
          f"activation_order={activation_order} weight_overlap={weight_overlap} "
          f"exchange_order={exchange_order} output_order={output_order} local_ops={len(local_ops)}")
    return peak_ok and activation_order and weight_overlap and exchange_order and output_order and not local_ops


def observe_launch(tensors, path):
    launched = []

    def recorder(jit):
        launch = jit.run

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            launched.append((compiled, jit))
            return compiled

        return record

    with ExitStack() as stack:
        for jit in (kernel._aligned_rows, kernel._strided_row):
            stack.enter_context(patch.object(jit, "run", recorder(jit)))
        activity = trace_call(tensors, path)
    return launched, activity


def check_launch(tensors, directory, expected):
    grid, threads, caps = expected
    launched, activity = observe_launch(tensors, directory / "launch.json")
    footprints = [(event.get("grid"), event.get("block")) for event in activity]
    if len(launched) != 1 or footprints != [([grid, 1, 1], [threads, 1, 1])]:
        print(f"unexpected footprints={footprints} triton_launches={len(launched)}")
        return False

    compiled, jit = launched[0]
    regs = compiled.n_regs
    warps = threads // 32
    smem = max(compiled.metadata.shared, activity[0].get("shared memory") or 0)
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    cta_limit = min(32, 2048 // threads, 64 // warps, 65536 // (warps * regs_per_warp),
                    (228 * 1024) // max(1, smem))
    resources_ok = 0 < regs <= 255 and smem <= 48 * 1024 and cta_limit > 0 and compiled.n_spills == 0
    print(f"grid={grid} block={threads} regs={regs} shared_bytes={smem} "
          f"local_words={compiled.n_spills} resident_cta_bound={cta_limit}")
    schedule_ok = audit_sass(compiled, jit, directory / "launch.cubin", caps)
    return resources_ok and schedule_ok


def main():
    cases = [("aligned", batch) for batch in CARD_BATCHES] + [("misaligned", 7), ("strided", 34)]
    passed = True
    with TemporaryDirectory(dir=ROOT) as scratch:
        for layout, batch in cases:
            tensors = make_tensors(batch, layout)
            kernel.run(*tensors)
            torch.cuda.synchronize()
            if expected := CASES.get((layout, batch)):
                print(f"{layout} B={batch}", flush=True)
                passed &= check_launch(tensors, Path(scratch), expected)
            del tensors
    print(f"smoke_completed={len(cases)}")
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
