"""Verify the inherited persistent pipeline on the milestone's matched workloads."""

import csv
import inspect
import io
import math
import os
import random
import re
import struct
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget

from m0_smoke import ROOT, capture_launch, cubin_resources, expected_launch, kernel, verify_resources

sys.path.insert(0, str(ROOT / "eval"))
import leaderboard


# Workload, M, TMA loads and MMAs per beat, seed tensor %, and segment GPR/UGPR caps.
CASES = (
    ("wl30", 16, 8, 16, 5.04, ((5, 44), (8, 15), (8, 53), (13, 7), (18, 12), (12, 12))),
    ("wl28", 32, 8, 16, 10.23, ((5, 43), (8, 14), (8, 54), (13, 7), (23, 12), (12, 12))),
    ("wl24", 64, 8, 16, 19.91, ((5, 43), (8, 15), (8, 53), (13, 7), (30, 12), (12, 12))),
    ("wl16", 128, 4, 8, 33.47, ((4, 31), (5, 18), (5, 57), (12, 10), (43, 13), (11, 13))),
    ("wl8", 192, 4, 8, 52.23, ((4, 31), (4, 21), (4, 48), (11, 14), (27, 15), (10, 15))),
    ("wl0", 256, 4, 8, 28.30, ((4, 29), (4, 20), (4, 55), (11, 14), (30, 15), (10, 15))),
    ("wl37", 972, 4, 8, 52.63, ((4, 29), (4, 20), (4, 55), (11, 13), (30, 15), (10, 15))),
    ("wl41", 2379, 2, 4, 56.22, ((4, 21), (4, 19), (4, 41), (10, 13), (77, 16), (9, 15))),
)
METRICS = (
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
)
CALLS = 3
SSA = r"%\w+"


def check_ownership(ir, stages, accumulators, workers, tk, bytes_per_beat):
    """Check lowered SSA for the resource, slot, phase, and issue order of each edge."""
    setup, epilogue, supply, mma = re.split(r"\b(?:default \{|partition[01]\()", ir, maxsplit=3)
    resources = re.search(r"ttg.warp_specialize\(([^)]*)\)", setup)[1].split(", ")
    shared_indices = dict(re.findall(rf"({SSA}) = ttg.memdesc_index ({SSA}\[{SSA}\])", setup))

    def role(body, default=False):
        names = {} if default else dict(zip(re.findall(rf"({SSA}):", body.split("num_warps", 1)[0]), resources))
        constants = {name: int(value) for name, value in re.findall(rf"({SSA}) = arith.constant (\d+) : i32", setup + body)}
        definitions = dict(re.findall(rf"({SSA}) = ([^\n]+)", body))
        indices = shared_indices | dict(re.findall(rf"({SSA}) = ttg.memdesc_index ({SSA}\[{SSA}\])", body))

        def capture(pattern):
            return re.findall(pattern, body)

        def require_index(index, base, slot):
            actual_base, actual_slot = re.fullmatch(rf"({SSA})\[({SSA})\]", indices[index]).groups()
            assert names.get(actual_base, actual_base) == f"%{base}"
            assert constants.get(actual_slot, actual_slot) == slot

        def operand_base(value, slot):
            if value not in indices:
                value = re.match(rf"ttg.memdesc_trans ({SSA})", definitions[value])[1]
            base = names[indices[value].split("[", 1)[0]].removeprefix("%")
            require_index(value, base, slot)
            return base

        def binary(result, op, rhs):
            left, right = re.match(rf"arith\.{op} ({SSA}), ({SSA})", definitions[result]).groups()
            assert constants[right] == rhs
            return left

        def loop_counter(tile_arg, inner):
            tile_loop = re.search(rf"scf.for %tile = {SSA} to {SSA} step ({SSA}) iter_args\(([^)]*)\)", body)
            assert constants[tile_loop[1]] == workers
            loop_args = dict(re.findall(rf"({SSA}) = ({SSA})", tile_loop[2]))
            if not inner:
                assert constants[loop_args[tile_arg]] == 0
                assert re.search(rf"scf.yield {SSA}(?:, {SSA})? :", body)
                return
            kl = re.search(rf"({SSA}) = scf.for %k = ({SSA}) to ({SSA}) step ({SSA}) iter_args\(({SSA}) = ({SSA})\)", body)
            assert [constants[kl[i]] for i in (2, 3, 4)] == [0, 4096 // tk, 1]
            assert kl[5] == tile_arg and constants[loop_args[kl[6]]] == 0
            assert re.search(rf"scf.yield {re.escape(kl[1])}(?:, {SSA})? :", body)

        def ring(barrier, phase, base, depth, free=False, inner=False):
            if free:
                phase = binary(phase, "xori", 1)
            quotient = binary(phase, "andi", 1)
            counter = quotient if depth == 1 else binary(quotient, "divsi", depth)
            if depth == 1:
                slot = 0
            else:
                slot, = [name for name, value in definitions.items() if value.startswith(f"arith.remsi {counter}, ")]
                assert binary(slot, "remsi", depth) == counter
            require_index(barrier, base, slot)
            increment, = [name for name, value in definitions.items() if value.startswith(f"arith.addi {counter}, ")]
            assert binary(increment, "addi", 1) == counter
            assert re.search(rf"scf.yield (?:{SSA}, )?{re.escape(increment)} :", body)
            loop_counter(counter, inner)
            return slot

        return capture, require_index, ring, operand_base

    capture, index, ring, _ = role(supply)
    (barrier, parity), = capture(rf"ttng.wait_barrier ({SSA}), ({SSA})")
    operand_slot = ring(barrier, parity, "load_free", stages, free=True, inner=True)
    (ready, size), = capture(rf"ttng.barrier_expect ({SSA}), (\d+)")
    assert int(size) == bytes_per_beat
    index(ready, "load_ready", operand_slot)
    copies = capture(rf"ttng.async_tma_copy_global_to_local {SSA}\[[^]]*\] ({SSA}), ({SSA})")
    assert len(copies) == 2
    for (payload, signal), base in zip(copies, ("a_ring", "b_ring")):
        assert signal == ready
        index(payload, base, operand_slot)
    assert re.search(r"wait_barrier.*barrier_expect.*async_tma_copy_global_to_local", supply, re.S)

    capture, index, ring, operand_base = role(mma)
    (free, free_phase), (ready, ready_phase) = capture(rf"ttng.wait_barrier ({SSA}), ({SSA})")
    acc_slot = ring(free, free_phase, "acc_free", accumulators, free=True)
    operand_slot = ring(ready, ready_phase, "load_ready", stages, inner=True)
    op_free, acc_ready = capture(rf"ttng.tc_gen5_commit ({SSA})")
    index(op_free, "load_free", operand_slot)
    index(acc_ready, "acc_ready", acc_slot)
    mma_operands, = capture(r"ttng.tc_gen5_mma (.*?)\[\]")
    mma_inputs = mma_operands.split(", ")
    index(mma_inputs[-1], "acc", acc_slot)
    assert {operand_base(payload, operand_slot) for payload in mma_inputs[:2]} == {"a_ring", "b_ring"}
    assert re.search(r"wait_barrier.*scf.for %k.*wait_barrier.*tc_gen5_mma.*tc_gen5_commit.*scf.yield.*tc_gen5_commit", mma, re.S)

    capture, index, ring, _ = role(epilogue, default=True)
    (ready, phase), = capture(rf"ttng.wait_barrier ({SSA}), ({SSA})")
    acc_slot = ring(ready, phase, "acc_ready", accumulators)
    accumulator, = capture(rf"ttng.tmem_load ({SSA})")
    index(accumulator, "acc", acc_slot)
    free, = capture(rf"ttng.arrive_barrier ({SSA}), 1,")
    index(free, "acc_free", acc_slot)
    store_ops = capture(r"(ttng\.wait_barrier|ttng\.tmem_load|ttng\.async_tma_store_wait \{pendings = 0 : i32\}|ttg\.local_store|ttng\.arrive_barrier|ttng\.fence_async_shared|ttng\.async_tma_copy_local_to_global)")
    wait = "ttng.async_tma_store_wait {pendings = 0 : i32}"
    assert store_ops == ["ttng.wait_barrier", "ttng.tmem_load", wait, "ttg.local_store", "ttng.arrive_barrier",
                         "ttng.fence_async_shared", "ttng.async_tma_copy_local_to_global", wait]
    assert re.search(r"async_tma_copy_local_to_global.*scf.yield.*\n +\} loc[^\n]*\n +ttng.async_tma_store_wait", epilogue, re.S)


def live_range_cubin(cubin, work):
    """nvdisasm's liveness printer rejects REGCOUNT=255 even when R254 is unused."""
    from elftools.elf.elffile import ELFFile

    data = bytearray(cubin.read_bytes())
    elf = ELFFile(io.BytesIO(data))
    for name in (".nv.info", ".nv.merc.nv.info"):
        section = elf.get_section_by_name(name)
        if section is not None:
            entry = section.data().find(b"\x04\x2f\x08\x00")
            if entry >= 0:
                offset = section["sh_offset"] + entry + 8
                if struct.unpack_from("<I", data, offset)[0] == 255:
                    struct.pack_into("<I", data, offset, 254)
    copy = work / "disassembly-only.cubin"
    copy.write_bytes(data)
    return copy


def source_line(fn, marker):
    lines, start = inspect.getsourcelines(fn.fn)
    index, = [i for i, line in enumerate(lines) if marker in line]
    return start + index


def check_cubin(compiled, case, work):
    name, _, nloads, nmmas, _, caps = case
    cubin = Path(next(path for filename, path in compiled.metadata_group.items() if filename.endswith(".cubin")))
    regs, shared = cubin_resources(compiled, "cuobjdump")
    footprint = verify_resources(compiled, regs, shared)
    sass = subprocess.check_output(["nvdisasm", "-c", "-g", cubin], text=True)
    assert not re.search(r"\bR254\b", sass)
    annotated = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", live_range_cubin(cubin, work)], text=True)

    event = re.compile(r"/\*([0-9a-f]+)\*/\s+(.+?)\s*;")
    lives = {}
    for row in annotated.splitlines():
        if (inst := event.search(row)) and "// |" in row:
            gpr, _, ugpr, _, _ = row.split("// |", 1)[1].split("|")
            lives.setdefault(inst[1], (gpr[5:], int(ugpr[:4].strip() or 0)))

    read, mult, write = kernel._read_tiles, kernel._multiply_tiles, kernel._write_tiles
    windows = ((read, "for tile", "step += 1"), (mult, "for tile", "out = acc"),
               (mult, "for k", "tcgen05_commit(acc_ready"), (write, "for tile", "wait(acc_ready"))
    spans = [(source_line(fn, start), source_line(fn, end)) for fn, start, end in windows]
    stage_start = source_line(write, "if SWAP:\n")
    stage_end = source_line(write, "temp.store(values)")
    line = 0
    instructions = []
    for row in sass.splitlines():
        if "//## File " in row:
            loc = re.search(r'kernel\.py", line (\d+)', row)
            line = int(loc[1]) if loc else 0
        if (inst := event.search(row)) and inst[1] in lives:
            instructions.append((line, inst[2], *lives[inst[1]]))
        if "//--------------------- .text.$" in row:
            break

    def positions(op):
        return [i for i, (_, code, _, _) in enumerate(instructions) if op in code]

    tma, mma, commits = (positions(op) for op in ("UTMALDG.2D", "UTCHMMA", "UTCBAR"))
    assert (len(tma), len(mma), len(commits)) == (nloads, nmmas, 2)
    assert mma[-1] < commits[0] < commits[1]
    load = positions("LDTM.")
    reuse, drain = positions("DEPBAR.LE SB0, 0x0")
    store, = positions("UTMASTG.2D")
    release, = positions("SYNCS.ARRIVE.TRANS64.A1T0")
    stage = [i for i, (line, code, _, _) in enumerate(instructions) if stage_start <= line <= stage_end and re.search(r"\bSTS\b", code)]
    assert load and stage and load[-1] < reuse < stage[0] <= stage[-1] < release < store < drain

    peaks = [[0, 0] for _ in caps]
    raw = set()
    for i, (line, code, live, uniform) in enumerate(instructions):
        if i in load:
            count, first = map(int, re.search(r"\.x(\d+) R(\d+),", code).groups())
            assert first + count <= 254
            raw.update(range(first, first + count))
        physical = {reg for reg, mark in enumerate(live) if mark != " "}
        for j, (start, end) in enumerate(spans):
            if start <= line <= end and (j != 3 or i < load[0]):
                peaks[j][0] = max(peaks[j][0], len(physical))
                peaks[j][1] = max(peaks[j][1], uniform)
        if load[0] <= i <= stage[-1]:
            peaks[4][0] = max(peaks[4][0], len(physical - raw))
            peaks[4][1] = max(peaks[4][1], uniform)
        if stage[-1] < i <= drain:
            peaks[5][0] = max(peaks[5][0], len(physical))
            peaks[5][1] = max(peaks[5][1], uniform)
        if i >= load[0] and (pack := re.search(r"F2FP\.F16\.F32\.PACK_AB R\d+, R(\d+), R(\d+)", code)):
            raw.difference_update(map(int, pack.groups()))
    print(f"FACT {name} cc={compiled.metadata.target.arch} {footprint} live_gpr/ugpr={peaks}", flush=True)
    assert all(0 < gpr <= gcap and 0 < ugpr <= ucap for (gpr, ugpr), (gcap, ucap) in zip(peaks, caps)), (name, peaks, caps)


def check_tmem_wait(ptx):
    wait, = (match.start() for match in re.finditer(r"tcgen05\.wait::ld\.sync\.aligned;", ptx))
    loads = [match.start() for match in re.finditer(r"tcgen05\.ld\.sync\.aligned\.", ptx)]
    first_pack = re.search(r"cvt\.rn\.f16(?:x2)?\.f32\b", ptx).start()
    assert loads and max(loads) < wait < first_pack


def profile_worker(work):
    leaderboard._apply_b200_memory_cap()
    workers = min(torch.cuda.get_device_properties(0).multi_processor_count, int(os.environ["FK_TARGET_SMS"]))
    assert workers == 148
    graded_target = GPUTarget("cuda", 100, 32)
    card = leaderboard.load_problem(ROOT / "eval" / "leaderboard" / "problem.json")
    problems = {p["_wl_name"]: p for p in leaderboard.workload_views(card)}
    inputs = []
    launches = []
    with patch.object(kernel._matmul, "run", capture_launch("_matmul", launches)):
        for case in CASES:
            name, m, *_ = case
            problem = problems[name]
            assert problem["workload"]["axes"]["M"] == m
            torch.manual_seed(leaderboard.SOL_SEED)
            random.seed(leaderboard.SOL_SEED)
            args = leaderboard.gen_inputs(problem, "cuda") + leaderboard.allocate_outputs(problem, "cuda")
            inputs.append(args)
            kernel.run(*args)
            torch.cuda.synchronize()
            compiled, grid, raw, options = launches.pop()
            assert not launches
            symbol, expected_grid, constexprs, expected_options = expected_launch(m, workers, False)
            assert (compiled.name, grid, raw[3:], options) == (symbol, expected_grid, constexprs, expected_options)
            tm, tn, tk, stages, grid_x, _, accumulators = constexprs
            waves = triton.cdiv(triton.cdiv(m, tm) * (6144 // tn), grid_x)
            print(f"FACT {name} grid={grid} waves={waves} operand_slots={stages} accumulator_slots={accumulators} synchronized", flush=True)
            graded = triton.compile(compiled.src, target=graded_target, options=options)
            for binary in (compiled, graded):
                check_ownership(binary.asm["ttgir"], stages, accumulators, grid_x, tk, (tm + tn) * tk * 2)
                check_tmem_wait(binary.asm["ptx"])
                check_cubin(binary, case, work)
    print("FACT 8 persistent signatures synchronized and checked on both targets. "
          "Operand and accumulator owners, prior-store wait, final drain, and all register caps passed.", flush=True)

    torch.cuda.profiler.start()
    for args in inputs:
        for _ in range(CALLS):
            kernel.run(*args)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def check_profile(report):
    rows = list(csv.reader(report.splitlines()))
    header = next(i for i, row in enumerate(rows) if "Metric Name" in row and "Metric Value" in row)
    records = {}
    for row in rows[header + 1:]:
        if len(row) != len(rows[header]):
            continue
        fields = dict(zip(rows[header], row))
        if fields["Metric Name"] in METRICS and "_matmul" in fields["Kernel Name"]:
            value = float(fields["Metric Value"].replace(",", "").rstrip("%"))
            assert math.isfinite(value)
            records.setdefault(int(fields["ID"]), {})[fields["Metric Name"]] = value
    launches = [records[i] for i in sorted(records)]
    assert len(launches) == len(CASES) * CALLS
    for i, (name, _, _, _, reference, _) in enumerate(CASES):
        runs = launches[i * CALLS:(i + 1) * CALLS]
        tensor, loads, stores, barrier = [median(r[metric] for r in runs) for metric in METRICS]
        floor = 0.85 * reference
        print(f"FACT {name} tensor_pct={tensor:.2f} floor={floor:.2f} spill_ld={loads} spill_st={stores} stall_barrier={barrier}")
        assert tensor >= floor and all(r[METRICS[1]] == r[METRICS[2]] == 0 for r in runs), name


def main():
    with TemporaryDirectory(prefix="m1-pipeline-", dir=ROOT / "notes") as directory:
        work = Path(directory)
        os.environ["TRITON_CACHE_DIR"] = str(work / "cache")
        os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
        os.environ["FK_TARGET_SMS"] = "148"
        report = work / "metrics.csv"
        print(f"FACT clocks={os.environ.get('LB_CLOCK_STATE', 'runner clock state unavailable')}", flush=True)
        result = subprocess.run(["ncu", "--csv", "--page", "details", "--profile-from-start", "off",
                                 "--target-processes", "application-only", "--print-metric-name", "name",
                                 "--clock-control", "none", "--metrics", ",".join(METRICS),
                                 "--log-file", str(report), sys.executable, "-B", __file__, str(work)])
        if result.returncode:
            if report.exists():
                print(report.read_text()[-3000:])
            raise SystemExit(result.returncode)
        check_profile(report.read_text())
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 2:
            profile_worker(Path(sys.argv[1]))
        else:
            main()
    except AssertionError:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
