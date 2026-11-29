"""Check the D0.2 wait targets and register live sets on the D0.1 export."""

import hashlib
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA = "8d23eb4135418ec99c86fd3c5f31546651530c0a1e643c48fac1fac0ec3b9ebf"
CASES = {
    # Grid, tile N, stages, slice N, shared bytes, TMEM columns, segment caps.
    "wl0": (148, 128, 6, 64, 213124, 256, ((5, 5, 23), (4, 4, 39), (21, 21, 10),
                                          (35, 87, 8), (41, 79, 13), (14, 14, 12))),
    "wl37": (148, 256, 4, 64, 213092, 512, ((5, 5, 23), (4, 4, 40), (20, 20, 10),
                                           (35, 87, 8), (37, 78, 16), (14, 14, 12))),
    "wl39": (148, 256, 4, 32, 204900, 512, ((5, 5, 23), (4, 4, 40), (20, 20, 10),
                                           (28, 48, 10), (26, 43, 16), (10, 10, 12))),
    "wl40": (148, 256, 4, 32, 204900, 512, ((5, 5, 23), (4, 4, 40), (20, 20, 10),
                                           (28, 48, 10), (26, 43, 16), (10, 10, 12))),
}
SEGMENTS = ("operand supply", "MMA issue", "tile wait", "first slice", "later slices", "release and drain")
SSA = r"%[\w.]+"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def disassemble(cubin, path, header_registers):
    # nvdisasm rejects the 255-register header when asked for live ranges.
    # Change only EIATTR_REGCOUNT in this disassembly copy of the original cubin.
    path.write_bytes(cubin)
    sections = subprocess.check_output(["readelf", "-SW", path], text=True, stderr=subprocess.DEVNULL)
    records = re.findall(r"\]\s+\.nv\.(?:merc\.nv\.)?info\s+\S+\s+\S+\s+([0-9a-f]+)", sections)
    copy = bytearray(cubin)
    for record in records:
        offset = int(record, 16)
        require(copy[offset:offset + 4] == b"\x04\x2f\x08\x00", "unknown register header")
        struct.pack_into("<I", copy, offset + 8, header_registers)
    require(records, "no CUDA register header found")
    path.write_bytes(copy)
    return subprocess.check_output(["nvdisasm", "-lrm", "narrow", path], text=True)


def live_sets(sass, slices):
    body = re.split(r"(?m)^\s*\.section\s+\.text\._persistent\b", sass, maxsplit=1)[1]
    instruction = re.compile(
        r"(?m)^\s*/\*([0-9a-f]+)\*/\s+([^;\n]+);[^\n]*?// \|[ ]*(\d+) ([^|\n]*)"
        r"\|[^|\n]*\|[ ]*(\d*)[^|\n]*\|"
    )
    rows = [(int(pc, 16), op.strip(), int(vector), live, int(uniform or 0))
            for pc, op, vector, live, uniform in instruction.findall(body)]
    frees = [pc for pc, op, *_ in rows if "USETMAXREG.DEALLOC" in op]
    allocs = [pc for pc, op, *_ in rows if "USETMAXREG.TRY_ALLOC" in op]
    reads = [pc for pc, op, *_ in rows if op.startswith("LDTM.")]
    fences = [pc for pc, op, *_ in rows if op == "FENCE.VIEW.ASYNC.S" and pc > reads[0]]
    require(len(reads) == len(fences) == slices, "unexpected SASS output slice count")
    first_read = reads[0]
    windows = (
        (frees[0], next(pc for pc in allocs if pc > frees[0])),
        (frees[1], next(pc for pc in allocs if pc > frees[1])),
        (max(pc for pc in allocs if pc < first_read), first_read),
        (first_read, fences[0] + 1),
        (fences[0] + 1, fences[-1] + 1),
        (fences[-1] + 1, next(pc for pc in allocs if pc > first_read)),
    )
    peaks = []
    for begin, end in windows:
        transient = set()
        samples = []
        for pc, op, vector, live, uniform in rows:
            if begin <= pc < end:
                load = re.match(r"LDTM\.x(\d+) R(\d+),", op)
                if load:
                    width, start = map(int, load.groups())
                    require(not transient, "the previous FP32 slice is still live")
                    transient = set(range(start, start + width))
                    fp32_words = width
                else:
                    # A write or read/write replaces the FP32 word at this instruction.
                    transient.difference_update(i for i in tuple(transient) if live[i] in " ^x")
                    fp32_words = len(transient)
                samples.append((vector - fp32_words, vector, uniform))
        peaks.append(tuple(map(max, zip(*samples))))
    return tuple(peaks)


def schedule(ttgir, ptx, bn, stages, width):
    epilogue, loader, mma = re.split(r"(?m)^\s*partition[01]\(", ttgir, maxsplit=2)
    captures = re.search(r"ttg\.warp_specialize\(([^)]+)\)", epilogue)[1].split(", ")
    ready, freed, accum, done, released = (captures[i] for i in (5, 6, 8, 9, 10))

    def indexed(role, operand):
        return re.findall(rf"({SSA}) = ttg\.memdesc_index {re.escape(operand)}\[({SSA})\]", role)

    def worker_capture(role, capture):
        return re.findall(rf"({SSA}):", role.splitlines()[0])[captures.index(capture)]

    loader_ready, step = indexed(loader, worker_capture(loader, ready))[0]
    loader_freed, freed_step = indexed(loader, worker_capture(loader, freed))[0]
    require(step == freed_step and re.search(rf"ttng.wait_barrier {loader_freed},", loader),
            "loader does not wait for its operand stage")
    copies = re.findall(rf"ttng.async_tma_copy_global_to_local ({SSA})\[[^\n]*, {loader_ready},", loader)
    require(f"ttng.barrier_expect {loader_ready}, {(128 + bn) * 64 * 2}," in loader
            and copies == [worker_capture(loader, operand) for operand in captures[:2]],
            "A and B must issue in order under the same readiness phase")
    mma_waits = re.findall(rf"ttng.wait_barrier ({SSA}),", mma)
    commits = re.findall(rf"ttng.tc_gen5_commit ({SSA}) :", mma)
    mma_targets = [indexed(mma, worker_capture(mma, target))[0] for target in (released, ready, freed, done, accum)]
    (released_wait, slot), (ready_wait, beat), (freed_commit, freed_beat), (done_commit, done_slot), (_, acc_slot) = mma_targets
    require(mma_waits == [released_wait, ready_wait] and commits == [freed_commit, done_commit]
            and beat == freed_beat and slot == done_slot == acc_slot, "MMA wait or commit target mismatch")
    for role, stage in ((loader, step), (mma, beat)):
        loop = re.search(rf"({SSA}) = scf.for %step [^\n]*iter_args\(({SSA}) = ({SSA})", role)
        require(loop is not None, "missing the inner operand step loop")
        inner_result, sequence, carry = loop.groups()
        require(re.search(rf"scf.for %tile [^\n]*iter_args\({carry} = ", role)
                and re.search(rf"scf.yield {inner_result}(?:,| :)", role)
                and re.search(rf"{stage} = arith.remsi {sequence}, %c{stages}_i32\b", role),
                "operand ring does not carry sequence across tiles")
        lap = re.search(rf"({SSA}) = arith.divsi {sequence}, %c{stages}_i32\b", role)[1]
        phase = re.search(rf"({SSA}) = arith.andi {lap}, %c1_i32\w*\b", role)[1]
        if role == loader:
            previous_phase = re.search(rf"({SSA}) = arith.xori {phase}, %c1_i32\w*\b", role)[1]
            require(f"ttng.wait_barrier {loader_freed}, {previous_phase}," in role,
                    "loader must wait for the previous stage phase")
        else:
            require(f"ttng.wait_barrier {ready_wait}, {phase}," in role,
                    "MMA must wait for the current stage phase")
    (done_wait, slot), (release_arrive, release_slot), (_, read_slot) = (
        indexed(epilogue.split("default {", 1)[1], target)[0] for target in (done, released, accum)
    )
    require(slot == release_slot == read_slot and f"ttng.wait_barrier {done_wait}," in epilogue
            and f"ttng.arrive_barrier {release_arrive}," in epilogue, "epilogue handoff target mismatch")

    # These instructions appear in role order in the generated PTX.
    store_ops = re.findall(
        r"mbarrier\.try_wait\.parity|tcgen05\.ld\.|tcgen05\.wait::ld|"
        r"cp\.async\.bulk\.wait_group\.read\s+0|fence\.proxy\.async\.shared::cta|"
        r"cp\.async\.bulk\.tensor\.2d\.global|cp\.async\.bulk\.commit_group|"
        r"mbarrier\.arrive\.shared::cta", ptx[ptx.index("mbarrier.try_wait.parity"):]
    )
    per_slice = ["tcgen05.ld.", "tcgen05.wait::ld", "cp.async.bulk.wait_group.read", "fence.proxy.async.shared::cta",
                 "cp.async.bulk.tensor.2d.global", "cp.async.bulk.commit_group"]
    observed = [re.sub(r"\s+0$", "", op) for op in store_ops]
    expected = ["mbarrier.try_wait.parity"] + per_slice * (bn // width) + [
        "mbarrier.arrive.shared::cta", "cp.async.bulk.wait_group.read",
    ]
    require(observed[:len(expected)] == expected, "TMEM wait / writeback / release / drain order changed")
    require(ptx.count("tcgen05.mma.cta_group::1.kind::f16") == 4
            and ptx.count("tcgen05.commit.cta_group::1") == 2, "unexpected MMA beat or commit count")


def main():
    os.environ["FK_TARGET_SMS"] = "148"
    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card
    import torch

    source = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    require(source == SOURCE_SHA, f"D0.1 export SHA-256 mismatch: {source}")
    require(card.clock_state().startswith("locked "), "locked card runner required")
    card._apply_b200_memory_cap()
    print(f"FACT source_sha256={source} clock={card.clock_state()}", flush=True)
    problem = card.load_problem()
    run, dps = card._impl(problem, "kernel")
    kernel = run.__globals__["_persistent"]
    checked = []

    for case in card.workload_views(problem):
        name = case["_wl_name"]
        if name not in CASES:
            continue
        grid_size, bn, stages, width, shared, tmem, caps = CASES[name]
        workload = case["workload"]
        launches = []
        print(f"FACT {name} uuid={workload['uuid']} M={workload['axes']['M']}", flush=True)

        class Trace:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    require(grid == (grid_size,) and args[4:6] == (bn, stages)
                            and args[2].block_shape == [128, width], "unexpected persistent dispatch")
                    kernel.warmup(*args, grid=grid, **kwargs)
                    print(f"FACT {name} compile=passed grid={grid} tile_n/stages/slice_n={bn}/{stages}/{width}",
                          flush=True)
                    launches.append(kernel[grid](*args, **kwargs))
                return launch

        inputs = card.first_inputs(case, "cuda")
        outputs = card.allocate_outputs(case, "cuda")
        torch.cuda.synchronize()
        with patch.dict(run.__globals__, _persistent=Trace()):
            run(*inputs, *outputs)
            torch.cuda.synchronize()
        del inputs, outputs
        compiled, = launches
        metadata = compiled.metadata
        require((metadata.shared, metadata.tmem_size, metadata.num_ctas, metadata.num_warps) == (shared, tmem, 1, 8)
                and 0 < compiled.n_regs <= 255 and compiled.n_spills == 0, "persistent resource bound failed")
        print(f"FACT {name} synchronized=passed shared={shared} tmem={tmem} registers={compiled.n_regs}",
              flush=True)

        schedule(compiled.asm["ttgir"], compiled.asm["ptx"], bn, stages, width)
        with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
            copy = Path(scratch) / "disassemble.cubin"
            readings = [live_sets(disassemble(compiled.asm["cubin"], copy, count), bn // width)
                        for count in (128, 254)]
        require(readings[0] == readings[1], "register live ranges differ across disassembly headers")
        measured = readings[0]
        for segment, actual, cap in zip(SEGMENTS, measured, caps):
            require(all(value <= limit for value, limit in zip(actual, cap)), f"{name} {segment}: {actual} > {cap}")
        print(f"FACT {name} wait_targets=passed live_sets={measured}", flush=True)
        print("PROBE PASS max_diff=n/a", flush=True)

        verdict, _ = card._correctness(case, run, dps, "cuda")
        error = verdict["max_abs"]
        print(f"FACT {name} judge={verdict['status']} matched={verdict['matched_ratio']}", flush=True)
        require(verdict["pass"] and math.isfinite(error) and error <= 1000,
                f"{name} card judge failed: {verdict.get('error')} max_abs={error}")
        print(f"PROBE PASS max_diff={error}", flush=True)
        checked.append(name)

    require(set(checked) == CASES.keys(), f"missing scoped workloads: {CASES.keys() - set(checked)}")
    print(f"FACT source_sha256={source} handoffs/live_sets/judge=passed workloads={','.join(checked)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"FACT {type(error).__name__}: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
