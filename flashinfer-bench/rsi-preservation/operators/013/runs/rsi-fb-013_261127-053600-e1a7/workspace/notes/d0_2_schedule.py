"""Verify the grouped decode schedule and register liveness on the card inputs."""

import inspect
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT)]

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import JITFunction

from d0_1_smoke import expected_kernels, launch_resources
from leaderboard import _impl, allocate_outputs, gen_inputs, load_problem, workload_views


SEGMENTS = ("gather", "score", "normalize", "value", "refill", "finalize")
# Larger of the development and grading-target peaks in the milestone.
CAPS = {
    "wl0": (198, 152, 108, 112, None, 41),
    "wl1": (114, 104, 90, 92, None, 40),
    "wl5": (62, 66, 70, 74, 74, 38),
    "wl6": (64, 68, 68, 70, 74, 39),
    "wl11": (69, 69, 59, 59, None, 39),
    "wl16": (78, 64, 66, 67, None, 42),
    "wl20": (91, 95, 99, 99, 101, 53),
    "wl24": (64, 68, 72, 76, 78, 36),
    "wl32": (64, 68, 72, 76, 77, 37),
}
# Which next-tile copies begin before the last value MMA, in K/V order.
REFILL_OVERLAP = {
    "wl5": (True, True),
    "wl6": (False, False),
    "wl20": (False, False),
    "wl24": (True, False),
    "wl32": (True, False),
}
INSTRUCTION = re.compile(r"\s*/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([^ ;]+)(.*)")
LINE_INFO = re.compile(r'//## File "([^"]+)", line (\d+)')
LIVENESS = re.compile(r"/\*([a-f0-9]+)\*/.*?//\s*\|\s*(\d+)")
LABEL = re.compile(r"^(\.L_\w+):")
BRANCH_TARGET = re.compile(r"\((\.L_\w+)\)")


def read_schedule(disassembly):
    instructions, labels = {}, {}
    source_line = None
    pending_label = None
    for line in disassembly.splitlines():
        if match := LINE_INFO.search(line):
            source_line = int(match[2]) if Path(match[1]).name == "kernel.py" else None
        if match := LABEL.match(line):
            pending_label = match[1]
        if match := INSTRUCTION.match(line):
            pc = int(match[1], 16)
            instructions[pc] = (source_line, match[2], match[3].strip(" ;"))
            if pending_label:
                labels[pending_label] = pc
                pending_label = None
    assert instructions, "No machine instructions in disassembly"
    return instructions, labels


def measure(workload, fn, compiled, path):
    path.write_bytes(compiled.asm["cubin"])
    disassembly = subprocess.check_output(["nvdisasm", "-c", "-gi", path], text=True)
    liveness = subprocess.check_output(["nvdisasm", "-c", "-lrm", "count", path], text=True)
    code, labels = read_schedule(disassembly)
    live = {int(match[1], 16): int(match[2]) for match in LIVENESS.finditer(liveness)}
    source, first_line = inspect.getsourcelines(fn.fn)

    def events(source_fragment, opcode):
        line, = [number for number, text in enumerate(source, first_line) if source_fragment in text]
        return [pc for pc, (loc, op, _) in code.items() if loc == line and op.startswith(opcode)]

    score = events("score = tl.dot", "HMMA.")
    value = events("= tl.dot(weights", "HMMA.")
    assert score and value and score[-1] < value[0], (workload, "score/value MMA order")
    assert all(code[pc][1].endswith(".F32.BF16") for pc in score + value), workload
    assert not any(op.startswith(("LDL", "STL")) for _, op, _ in code.values()), (workload, "spill")

    backedges = []
    for pc, (_, op, operands) in code.items():
        branch = BRANCH_TARGET.search(operands)
        if op == "BRA" and branch and labels[branch[1]] <= score[0] < value[-1] < pc:
            backedges.append((labels[branch[1]], pc))
    assert len(backedges) <= 1, (workload, backedges)
    loop_head, loop_end = backedges[0] if backedges else (None, value[-1])

    waits = [(pc, operands) for pc, (_, op, operands) in code.items() if op == "DEPBAR.LE"]
    commits = [pc for pc, (_, op, _) in code.items() if op == "LDGDEPBAR"]
    pages = events("page = tl.load(Indices", "LDG.")
    streaming = workload in REFILL_OVERLAP
    load_opcode = "LDGSTS." if streaming else "LDG."
    keys = events("key = tl.load(K", load_opcode)
    values = events("value = tl.load(V", load_opcode)
    assert pages and keys and values and pages[0] < min(keys[0], values[0]), workload
    refill = None
    overlap = None
    if streaming:
        assert loop_head is not None, (workload, "missing copy loop backedge")
        prologue, steady = ([pc for pc in commits if pc < loop_head],
                            [pc for pc in commits if loop_head <= pc < loop_end])
        assert len(prologue) == len(steady) == 2 and len(waits) == 2, (workload, commits, waits)
        (wait, wait_target), (drain, drain_target) = waits
        assert wait_target == drain_target == "SB0, 0x0", (workload, waits)
        assert keys[0] < prologue[0] < values[0] < prologue[1] < loop_head <= wait < score[0], workload
        refill = min(pc for pc in pages if pc > wait)
        next_key = min(pc for pc in keys if pc > wait)
        next_value = min(pc for pc in values if pc > wait)
        assert score[-1] < refill < value[-1], (workload, "next page-index issue")
        assert refill < next_key < steady[0] < next_value < steady[1] < loop_end < drain, workload
        assert all(pc < prologue[0] for pc in keys if pc < wait), workload
        assert all(pc < prologue[1] for pc in values if pc < wait), workload
        assert all(pc < steady[0] for pc in keys if pc > wait), workload
        assert all(pc < steady[1] for pc in values if pc > wait), workload
        overlap = (next_key < value[-1], next_value < value[-1])
        assert overlap == REFILL_OVERLAP[workload], (workload, overlap)
        assert drain < min(pc for pc, (_, op, _) in code.items() if op.startswith("STG.")), workload
        print(f"{workload} cc={compiled.metadata.target.arch} prologue commits={prologue} "
              f"consumer wait={wait:#x} {wait_target} refill page/K/V={refill:#x}/{next_key:#x}/"
              f"{next_value:#x} last value={value[-1]:#x} refill commits={steady} "
              f"backedge={loop_end:#x} drain={drain:#x} {drain_target}", flush=True)
    else:
        assert not waits and not commits, (workload, waits, commits)
        assert max(keys) < score[0] and max(values) < value[0], workload

    def peak(begin, end):
        return max(count for pc, count in live.items() if begin <= pc < end)

    peaks = (peak(0, score[0]), peak(score[0], score[-1] + 1),
             peak(score[-1] + 1, value[0]), peak(value[0], refill or loop_end + 1),
             peak(refill, loop_end + 1) if streaming else None,
             peak(loop_end + 1, max(code) + 1))
    print(f"{workload} cc={compiled.metadata.target.arch} no local loads/stores "
          f"live/cap={dict(zip(SEGMENTS, zip(peaks, CAPS[workload])))}", flush=True)
    for segment, used, cap in zip(SEGMENTS, peaks, CAPS[workload]):
        assert (used is None and cap is None) or used <= cap, (workload, segment, used, cap)
    return len(score), len(value), overlap


def main():
    problem = load_problem()
    run, dps = _impl(problem, "kernel")
    assert dps
    torch.manual_seed(200)
    device = torch.device("cuda")
    variants = {}
    launches = []
    launch = JITFunction.run

    def capture(fn, *args, grid, warmup, **kwargs):
        compiled = launch(fn, *args, grid=grid, warmup=warmup, **kwargs)
        launches.append((fn, compiled, grid, kwargs))
        return compiled

    views = workload_views(problem)
    with patch.object(JITFunction, "run", capture):
        for view in views:
            launches.clear()
            inputs = gen_inputs(view, device)
            outputs = allocate_outputs(view, device)
            run(*inputs, *outputs)
            torch.cuda.synchronize()
            expected = expected_kernels(inputs[0].shape[0], inputs[4].numel())
            assert tuple(fn.__name__ for fn, *_ in launches) == expected, view["_wl_name"]
            for fn, compiled, grid, options in launches:
                footprint = launch_resources(compiled, grid)
                if fn.__name__ in ("_decode", "_chunked"):
                    assert compiled.n_spills == 0, (view["_wl_name"], footprint)
                    variants.setdefault(compiled.hash, (view["_wl_name"], fn, compiled, options, footprint))
            del inputs, outputs
    assert len(views) == 48 and {row[0] for row in variants.values()} == CAPS.keys(), variants.keys()
    print(f"Synchronized {len(views)} card workloads and captured {len(variants)} grouped cubins", flush=True)

    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
        cubin = Path(directory) / "decode.cubin"
        for workload, fn, compiled, options, footprint in variants.values():
            print(f"{workload} launched (CTAs, threads, regs, spills, shared, TMEM)={footprint}", flush=True)
            observed = measure(workload, fn, compiled, cubin)
            # Use the same pointer attributes, signature and constexprs as the real launch.
            target = GPUTarget("cuda", 100, 32)
            graded = triton.compile(compiled.src, target=target, options=options)
            assert graded.metadata.shared <= 227 * 1024 and graded.metadata.num_ctas == 1, workload
            assert (getattr(graded.metadata, "tmem_size", None) or 0) <= 512, workload
            assert measure(workload, fn, graded, cubin) == observed, (workload, "target schedule")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(error, flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
    print("PROBE PASS max_diff=n/a", flush=True)
