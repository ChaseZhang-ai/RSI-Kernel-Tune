"""Measure D0.2 on the unmodified seed using the real DPS calls.

Use nvdisasm's per-instruction GPR liveness, Triton's matching IR and
Nsight Compute's per-launch counters.
"""

import csv
import hashlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from m0_seed_smoke import CASES, ROOT, SEED_HASH, expected_launches

ACTIVITY = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
GRID = "launch__grid_size"
BLOCK = "launch__block_size"
REGS = "launch__registers_per_thread"
STATIC = "launch__shared_mem_per_block_static"
DYNAMIC = "launch__shared_mem_per_block_dynamic"
FLOORS = ((2.25, 4.95), (60.0, 70.0), (63.0, 70.0))
METRICS = (ACTIVITY, GRID, BLOCK, REGS, STATIC, DYNAMIC)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(name, directory):
    import random

    import torch
    from leaderboard import (
        SOL_SEED, allocate_outputs, gen_inputs, load_entry, load_problem, workload_views,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    limit = 180_000_000_000
    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / properties.total_memory), device)
    problem = load_problem()
    view = next(view for view in workload_views(problem) if view["_wl_name"] == name)
    random.seed(SOL_SEED)
    torch.manual_seed(SOL_SEED)
    args = (*gen_inputs(view, device), *allocate_outputs(view, device))
    _, tokens, rows, activation_rows = next(case for case in CASES if case[0] == name)
    require(args[0].shape[0] == tokens, f"{name} input shape")
    run = load_entry(ROOT / "kernel.py", problem["entry"])
    projection = run.__globals__["_gemm"]
    launch = projection.run
    down_arg = projection.arg_names.index("DOWN")
    observed = []

    def capture_launch(*args, grid, warmup, **kwargs):
        compiled = launch(*args, grid=grid, warmup=warmup, **kwargs)
        observed.append((grid, args[down_arg], compiled))
        return compiled

    projection.run = capture_launch
    try:
        run(*args)
        torch.cuda.synchronize()
        warmed = observed[:]
        observed.clear()
        torch.cuda.profiler.start()
        try:
            run(*args)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
    finally:
        projection.run = launch

    require(observed == warmed and len(observed) == 2,
            f"{name} warmed and measured projection bindings")
    sms = max(1, min(properties.multi_processor_count, int(os.environ["FK_TARGET_SMS"])))
    expected = expected_launches(tokens, rows, activation_rows, 8 * sms)
    records = []
    for idx, (grid, down, compiled) in enumerate(observed):
        require((grid[0], 1, 1) == expected[3 + 2 * idx][1] and down is bool(idx)
                and compiled.name == "_gemm", f"{name} projection {idx} launch geometry")
        stem = directory / f"{name}-{idx}"
        cubin = compiled.asm["cubin"]
        stem.with_suffix(".cubin").write_bytes(cubin)
        stem.with_suffix(".ttgir").write_text(compiled.asm["ttgir"])
        md = compiled.metadata
        records.append(dict(sha256=hashlib.sha256(cubin).hexdigest(), grid=grid[0],
                            regs=compiled.n_regs, local_words=compiled.n_spills,
                            shared=md.shared, columns=md.tmem_size, ctas=md.num_ctas,
                            threads=32 * md.num_warps,
                            scratch=md.global_scratch_size + md.profile_scratch_size))
    peak = torch.cuda.max_memory_reserved(device)
    require(peak <= limit, f"{name} reserved {peak} bytes")
    print(f"M0 {name} device={properties.name} effective_sms={sms} torch_reserved={peak}", flush=True)
    (directory / f"{name}.json").write_text(json.dumps(records))


def disassembly(stem, regs):
    cubin = stem.with_suffix(".cubin")
    command = ["nvdisasm", "-c", "-lrm", "narrow"]
    result = subprocess.run([*command, str(cubin)], capture_output=True, text=True)
    if result.returncode == 0:
        return result.stdout
    require(regs == 255 and "Invalid register count" in result.stderr, result.stderr)

    # CUDA 13.1's liveness reader can reject the 255-register metadata value.
    # Change EIATTR_REGCOUNT only in an ELF copy used by the disassembler.
    original = cubin.read_bytes()
    require(original[:6] == b"\x7fELF\x02\x01", "expected ELF64 little-endian cubin")
    table = struct.unpack_from("<Q", original, 40)[0]
    size, count, names_idx = struct.unpack_from("<HHH", original, 58)
    sections = [struct.unpack_from("<IIQQQQIIQQ", original, table + size * idx)
                for idx in range(count)]
    _, _, _, _, names_at, names_size, *_ = sections[names_idx]
    names = original[names_at:names_at + names_size]
    by_name = {names[section[0]:].split(b"\0", 1)[0]: section for section in sections}
    start, length = by_name[b".nv.info"][4:6]
    cursor = start
    edited = bytearray(original)
    while cursor < start + length:
        fmt, attribute, payload = struct.unpack_from("<BBH", original, cursor)
        if (fmt, attribute, payload) == (4, 0x2F, 8):
            symbol, count = struct.unpack_from("<II", original, cursor + 4)
            if symbol == by_name[b".text._gemm"][7] and count == regs:
                struct.pack_into("<I", edited, cursor + 8, 254)
        cursor += 4 + (payload if fmt == 4 else 0)
    code_at, code_size = by_name[b".text._gemm"][4:6]
    require(edited != original and edited[code_at:code_at + code_size]
            == original[code_at:code_at + code_size], "disassembly-only metadata edit")
    copy = stem.with_suffix(".disassembly.cubin")
    copy.write_bytes(edited)
    return subprocess.check_output([*command, str(copy)], text=True)


def instructions(disasm):
    rows, labels, pending = [], {}, []
    for line in disasm.splitlines():
        label = re.match(r"(\.L_x_\d+):", line)
        if label:
            pending.append(label[1])
        match = re.search(r"/\*([0-9a-f]+)\*/\s*(.*?)\s*;", line)
        if not match:
            continue
        for name in pending:
            labels[name] = len(rows)
        pending.clear()
        # The first column is GPR only. Charge reads, writes and live-through.
        field = line.split("// |")[1].split("|")[0]
        columns = field[5:]
        require(sum(symbol in ":^xv" for symbol in columns) == int(field.split()[0]),
                f"unrecognized GPR liveness format at {match[1]}")
        rows.append((match[1], match[2], columns))
    require(rows and labels, "missing SASS and control-flow labels")
    return rows, labels


def indices(rows, pattern, start=0, end=None):
    if end is None:
        end = len(rows)
    return [idx for idx in range(start, end) if re.search(pattern, rows[idx][1])]


def accumulator_carriers(rows, loop, edge, sparse):
    pairs = {}
    folds = set()
    for idx in indices(rows, r"^FFMA2 ", loop, edge):
        op = rows[idx][1]
        reg = re.fullmatch(r"FFMA2 R(\d+), .*, R(\d+)\.F32x2\.HI_LO", op)
        require(reg is not None, f"unrecognized FP32 fold {op}")
        dst, src = map(int, reg.groups())
        pairs[src] = dst
        folds.add(idx)
    require(len(pairs) == len(folds) == (8 if sparse else 16), "FP32 fold width")
    carriers = {word for src in pairs for word in (src, src + 1)}
    if sparse:
        zeros = {int(match[1]) for _, op, _ in rows[:loop]
                 if (match := re.fullmatch(r"CS2R R(\d+), SRZ", op))}
        require(pairs.keys() <= zeros, "initialization of sparse loop-carried addends")
        moves = {}
        for idx in range(min(folds), edge):
            match = re.fullmatch(r"IMAD\.MOV\.U32 R(\d+), RZ, RZ, R(\d+)", rows[idx][1])
            if match:
                moves[int(match[1])] = (int(match[2]), idx)
        require(all(word in moves and moves[word][0] == dst + word - src
                    for src, dst in pairs.items() for word in (src, src + 1)),
                "sparse folded result forwarded to the next beat")
        writes = {moves[word][1] for word in carriers}
    else:
        require(all(src == dst for src, dst in pairs.items()), "in-place wider FP32 addends")
        writes = folds

    for idx in range(loop, edge):
        _, _, columns = rows[idx]
        require(idx in writes or all(columns[word] not in "^x" for word in carriers),
                f"non-fold definition of a claimed addend at {rows[idx][0]}")
    return carriers


def peak(rows, ranges, carriers=()):
    samples = []
    for start, end in ranges:
        for pc, _, columns in rows[start:end]:
            charged = sum(symbol in ":^xv" and reg not in carriers
                          for reg, symbol in enumerate(columns))
            samples.append((charged, pc))
    return max(samples)


def sparse_segments(rows, labels, ir, down):
    def only(pattern):
        return indices(rows, pattern)

    terms = 3 if down else 1
    first_mma = only(r"\bUTCQMMA\b")
    commits = only(r"\bUTCBAR\b")
    phase = only(r"\bSYNCS\.PHASECHK\b")
    loads, stores = only(r"\bLDTM\."), only(r"\bSTTM\.")
    folds = only(r"^FFMA2 ")
    require(len(commits) == len(loads) == terms and len(stores) == terms - 1
            and len(phase) == 2 * terms and folds, "sparse phase/transfer counts")
    require(len(first_mma) == 4 * terms, "sparse FP8 MMA chains")
    wait_barriers = re.findall(r"ttng.wait_barrier (%\w+), %c0_i32", ir)
    mma = re.findall(r"ttng.tc_gen5_mma (.*) \{is_async\}", ir)
    require(len(mma) == terms and len(wait_barriers) == terms
            and all(f"{barrier}[%true]" in issue
                    for issue, barrier in zip(mma, wait_barriers)),
            "current-term IR barrier targets")
    ir_events = re.findall(r"(?:ttng\.)(tc_gen5_mma|wait_barrier|tmem_load|tmem_store)\b", ir)
    require(ir_events == ["tc_gen5_mma", "wait_barrier", "tmem_load", "tmem_store"]
            * (terms - 1) + ["tc_gen5_mma", "wait_barrier", "tmem_load"],
            "sparse accumulator transfer order")
    scales = ir.index("tt.load %a_scale", ir.index("scf.for"))
    require(scales > ir.rindex("ttng.wait_barrier"), "row-scale loads after final wait")
    feed = ir.split("scf.for ", 1)[1].split("ttng.tc_gen5_mma ", 1)[0]
    require("ttg.async_copy_global_to_local" not in ir
            and len(re.findall(r"ttg.local_alloc %\w+", feed)) == 1 + terms,
            "current-beat shared weight and activation staging")

    edge = indices(rows, r"BRA\.U .*\(\.L_x_\d+\)", folds[-1], phase[terms])[0]
    target = re.search(r"(\.L_x_\d+)", rows[edge][1])[1]
    loop = labels[target]
    live = accumulator_carriers(rows, loop, edge, True)
    retry_ranges = []
    ready = []
    for term in range(terms):
        check, retry = phase[term], phase[terms + term]
        require(first_mma[4 * term + 3] < commits[term] < check < loads[term],
                f"term {term} issue, commit, wait and transfer order")
        require(rows[check][1] == rows[retry][1], f"term {term} retry barrier")
        branches = indices(rows, r"@!P\d+ BRA ", check + 1, loads[term])
        retry_branch = next(idx for idx in branches
                            if labels[re.search(r"(\.L_x_\d+)", rows[idx][1])[1]] == retry)
        require(retry_branch + 1 == labels[re.search(r"(\.L_x_\d+)", rows[retry + 2][1])[1]],
                f"term {term} retry rejoins completed wait")
        ready.append(retry_branch + 1)
        retry_ranges.append((retry, retry + 3))
        if term < terms - 1:
            require(loads[term] < stores[term] < first_mma[4 * (term + 1)],
                    f"term {term + 1} consumes carried partial")
    if down:
        require(indices(rows, r"\bISETP\.", commits[-1] + 1, phase[terms - 1]),
                "final-down in-flight row-validity predicate")
    require(indices(rows, r"\bLDG\.", ready[-1], loads[-1]),
            "post-wait row-scale loads before the fold")
    issue_start = indices(rows, r"BRA\.U .*\(\.L_x_\d+\)", loop, first_mma[0])[-1]
    if down:
        final_issue = indices(rows, r"BRA\.U .*\(\.L_x_\d+\)",
                              stores[-1], first_mma[-4])[-1]
    else:
        final_issue = issue_start

    measured = {
        "prologue": (*peak(rows, [(0, loop)]), 81 if down else 89),
        "feed": (*peak(rows, [(loop, issue_start)], live), 99 if down else 110),
        "in_flight": (*peak(rows, [(final_issue, ready[-1]), retry_ranges[-1]], live),
                      92 if down else 89),
        "scale_fold": (*peak(rows, [(ready[-1], edge + 1)], live), 110 if down else 107),
        "drain_writeback": (*peak(rows, [(edge + 1, phase[terms])]), 63),
    }
    if down:
        measured["early_terms"] = (*peak(rows, [(issue_start, final_issue),
                                                *retry_ranges[:-1]], live), 92)
    pcs = lambda points: [rows[idx][0] for idx in points]
    print(f"M0 sparse lookahead=0 issue={pcs(first_mma[::4])} commit={pcs(commits)} "
          f"current_term_wait={pcs(phase[:terms])} retry={pcs(phase[terms:])} "
          f"partial_load={pcs(loads)} partial_store={pcs(stores)} carriers={sorted(live)}")
    return measured


def wider_segments(rows, labels, ir, down):
    group = 6 if down else 4
    waits = indices(rows, r"\bDEPBAR\.LE SB0, ")
    require([int(rows[idx][1].rsplit("0x", 1)[1], 16) for idx in waits] == [group, 0],
            "steady-state copy wait and final drain")
    loop, drain = waits
    edge = indices(rows, r"BRA\.U .*\(\.L_x_\d+\)", loop, drain)[-1]
    require(labels[re.search(r"(\.L_x_\d+)", rows[edge][1])[1]] == loop,
            "copy wait is the loop header")
    mma = indices(rows, r"\bHMMA\.", loop, edge)
    refill = indices(rows, r"\bLDGSTS\.", loop, edge)
    require(mma and any(mma[0] < idx < mma[-1] for idx in refill),
            "current-beat warp MMA interleaved with future refill")
    require(len(indices(rows, r"^LDGDEPBAR$", 0, loop)) == 2 * group
            and len(indices(rows, r"^LDGDEPBAR$", loop, edge)) == group,
            "two warm beats and one refill beat")
    prelude, body = ir.split("scf.for ", 1)
    body, after = body.split("scf.yield ", 1)
    before = re.findall(r"(%\w+) = ttg.async_commit_group", prelude)
    future = re.findall(r"(%\w+) = ttg.async_commit_group", body)
    wait = re.search(r"(%\w+) = ttg.async_wait (.*?) \{num = (\d+) : i32\}", body)
    require(wait is not None and int(wait[3]) == group and len(before) == 2 * group
            and len(future) == group, "matching IR issue groups")
    args = re.search(r"iter_args\((.*?)\)", body)[1]
    carried = dict(re.findall(r"(%[\w]+) = (%[\w-]+)", args))
    names = list(carried)[-2 * group:]
    yield_args = re.findall(r"%\w+", after.split(" :", 1)[0])[-2 * group:]
    require(wait[2].split(", ") == names[::2]
            and [carried[name] for name in names[::2]] == before[:group]
            and [carried[name] for name in names[1::2]] == before[group:]
            and yield_args[::2] == names[1::2] and yield_args[1::2] == future,
            "wait consumes the older group, rotation enqueues the refill")
    j = body.split(" ", 1)[0]
    require(f"arith.addi {j}, %c2_i32" in body
            and body.count(f"token {wait[1]}") == group
            and "ttg.async_wait {num = 0 : i32}" in after, "j+2 feed and waited operands")
    dots = re.findall(r"(%\w+) = tt.dot (%\w+), (%\w+), (%\w+),", body)
    require(len(dots) == (3 if down else 1)
            and all(current[3] == previous[0] for previous, current in zip(dots, dots[1:])),
            "warp MMA residual accumulator dependency")

    live = accumulator_carriers(rows, loop, edge, False)
    print(f"M0 wider prewarm=0,1 wait(j) group={group} pc={rows[loop][0]} "
          f"refill(j+2)={rows[refill[0]][0]}..{rows[refill[-1]][0]} "
          f"warp_mma={rows[mma[0]][0]}..{rows[mma[-1]][0]} "
          f"drain=0@{rows[drain][0]} carriers={sorted(live)}")
    return {
        "prologue": (*peak(rows, [(0, loop)]), 115 if down else 82),
        "feed": (*peak(rows, [(loop, mma[0])], live), 118 if down else 95),
        "mma_refill_fold": (*peak(rows, [(mma[0], drain)], live), 220 if down else 131),
        "drain_writeback": (*peak(rows, [(drain, len(rows))]), 64 if down else 50),
    }


def check_cubin(stem, record, sparse, down, counters):
    cubin = stem.with_suffix(".cubin").read_bytes()
    require(hashlib.sha256(cubin).hexdigest() == record["sha256"], "launched cubin digest")
    rows, labels = instructions(disassembly(stem, record["regs"]))
    ir = stem.with_suffix(".ttgir").read_text()
    segments = (sparse_segments if sparse else wider_segments)(rows, labels, ir, down)
    print("M0 GPR peaks/caps@PC " + " ".join(
        f"{label}={count}/{cap}@{pc}" for label, (count, pc, cap) in segments.items()))
    for label, (count, pc, cap) in segments.items():
        require(count <= cap, f"{label} at {pc} used {count} GPR words, cap {cap}")

    require(record["local_words"] == 0
            and not indices(rows, r"\b(?:LDL|STL)(?:\.|\b)"),
            "runtime local allocation or SASS local spill traffic")
    threads, regs, columns = (record[key] for key in ("threads", "regs", "columns"))
    static, dynamic = (int(counters[key]) for key in (STATIC, DYNAMIC))
    shared = static + dynamic
    require(threads == counters[BLOCK] == 128 and 0 < regs <= 255 and regs == counters[REGS]
            and columns == ((64 if down else 32) if sparse else 0)
            and dynamic == record["shared"] and static <= 48 * 1024 and shared <= 227 * 1024
            and record["ctas"] == 1 and record["scratch"] == 0,
            "projection launch and per-CTA resource limits")
    reg_words = math.ceil(regs * 32 / 256) * 256 * (threads // 32)
    smem_bytes = math.ceil(shared / 128) * 128
    resident = min(32, 2048 // threads, 64 // (threads // 32), 65536 // reg_words,
                   (228 * 1024) // smem_bytes, 512 // columns if columns else 32)
    print(f"M0 cubin={record['sha256']} registers={regs} shared={static}+{dynamic} "
          f"tmem_columns={columns} resident_cta_upper_bound={resident} "
          f"rounded_resources_at_bound={resident * reg_words}GPR/"
          f"{resident * smem_bytes}B/{resident * columns}columns spills=0")
    require(resident > 0, "single CTA must fit the B200 resource ceilings")


def ncu_rows(output):
    lines = [line for line in output.splitlines() if line.startswith('"')]
    parsed = [row for row in csv.DictReader(io.StringIO("\n".join(lines)))
              if row["ID"].isdigit()]
    require(len(parsed) == 2, f"NCU raw CSV returned {len(parsed)} projection rows")
    require(all("_gemm" in row["Kernel Name"] for row in parsed), "NCU projection names")
    ordered = sorted(parsed, key=lambda row: int(row["ID"]))
    require(len({row["ID"] for row in ordered}) == 2, "distinct NCU launch IDs")
    return [{metric: float(row[metric].replace(",", "")) for metric in METRICS}
            for row in ordered]


def main(directory):
    require(hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED_HASH,
            "unexpected seed SHA-256")
    print(f"M0 seed={SEED_HASH} clocks={os.environ.get('LB_CLOCK_STATE', 'unreported')}", flush=True)
    verdicts = []
    for case_idx, (name, *_rest) in enumerate(CASES):
        command = [
            "ncu", "--csv", "--page", "raw", "--print-units", "base",
            "--clock-control", "none", "--profile-from-start", "off",
            "--kernel-name", "_gemm", "--kernel-name-base", "function",
            "--metrics", ",".join(METRICS),
            sys.executable, "-B", __file__, "--capture", name, str(directory),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        print("\n".join(line for line in result.stdout.splitlines()
                        if not line.startswith('"')), flush=True)
        if result.stderr:
            print(result.stderr, end="", flush=True)
        result.check_returncode()
        records = json.loads((directory / f"{name}.json").read_text())
        readings = ncu_rows(result.stdout)
        for idx, (record, counters, floor) in enumerate(zip(records, readings, FLOORS[case_idx])):
            role = "down" if idx else "first"
            print(f"M0 {name} {role} grid={counters[GRID]:.0f} "
                  f"tensor_pct={counters[ACTIVITY]:.4f} floor={floor:.2f}", flush=True)
            try:
                require(counters[GRID] == record["grid"], "profiled grid and launch order")
                check_cubin(directory / f"{name}-{idx}", record, case_idx == 0, bool(idx), counters)
                require(counters[ACTIVITY] >= floor, "projection tensor activity floor")
            except (ValueError, IndexError, KeyError, subprocess.CalledProcessError) as error:
                verdicts.append((name, role, str(error)))
            else:
                verdicts.append((name, role, None))
    for name, role, error in verdicts:
        print(f"M0 {name} {role} projection contract" + (f" failed: {error}" if error else ""))
        print(f"PROBE {'PASS' if error is None else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        require(len(sys.argv) == 4 and sys.argv[1] == "--capture", "unexpected arguments")
        capture(sys.argv[2], Path(sys.argv[3]))
    else:
        os.environ.setdefault("FK_TARGET_SMS", "148")
        with tempfile.TemporaryDirectory(prefix=".m0-projection-", dir=ROOT) as path:
            directory = Path(path)
            os.environ["TRITON_CACHE_DIR"] = str(directory / "cache")
            os.environ["TMPDIR"] = str(directory)
            main(directory)
