"""D0.6 probe for the delivered grouped-dot kernel, under the card's locked runner.

Each NCU action is a primary launch through kernel.run on an archived workload.
The SASS ranges and live words come from the cubin returned by that same launch.
Program-counter sampling and instruction counters are distinct from binary liveness.
"""
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
CASES = ("wl1", "wl8", "wl37")
GRID = "launch__grid_size"
BLOCK = "launch__block_size"
REGS = "launch__registers_per_thread"
SMEM = "launch__shared_mem_per_block_dynamic"
SPILLS = tuple(f"l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum" for op in ("ld", "st"))
STALLS = ("long_scoreboard", "short_scoreboard", "wait", "barrier", "membar", "selected")
METRICS = (GRID, BLOCK, REGS, SMEM, *SPILLS)
INSTRUCTION = re.compile(r"/\*([0-9a-fA-F]+)\*/\s+([^;]+);")
SOURCE_LINE = re.compile(r'//## File ".*kernel\.py", line (\d+)')
REGISTER = re.compile(r"^R(\d+)(?:\.|$)")


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def require(test, message):
    if not test:
        raise ValueError(message)


def expected_visits(case, qo, kv, split_width, cap):
    """Count active Q tiles and KV trips from the archived request boundaries."""
    visits = collections.defaultdict(collections.Counter)
    for qs, qe, ks, ke in zip(qo, qo[1:], kv, kv[1:]):
        keys = ke - ks
        active = min(qe - qs, keys)
        split = case == "wl37" and 0 < active <= 16 and keys >= 512
        group = ("P" if split else "U") if case == "wl37" else case[2:]
        width = 64 if group in ("1", "P") else 32
        part_width = split_width
        if cap:
            keys_per_split = (keys + cap - 1) // cap
            part_width = max(split_width, ((keys_per_split + split_width - 1) // split_width) * split_width)
        for local_q in range(0, active, 4):
            visible = min(ke, ke - active + local_q + 4)
            for first in range(ks, ke, part_width if split else keys):
                last = min(visible, first + part_width) if split else visible
                trips = (last - first + width - 1) // width
                require(trips > 0, f"{case}/{group}: expected an active partition at {first}")
                visits[group]["entries"] += 8
                visits[group]["trips"] += 8 * trips
                visits[group]["continuations"] += 8 * (trips - 1)
    return visits


def capture(case, directory):
    import random
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    import kernel
    from leaderboard import _apply_b200_memory_cap, allocate_outputs, gen_inputs, load_problem, workload_views

    _apply_b200_memory_cap()
    torch.manual_seed(200)
    random.seed(200)
    problem = next(view for view in workload_views(load_problem()) if view["_wl_name"] == case)
    inputs = gen_inputs(problem, "cuda")
    outputs = allocate_outputs(problem, "cuda")
    qos, kvs = (arg.tolist() for arg in inputs[3:5])
    recorded = []

    class RecordLaunch:
        def __init__(self, jit):
            self.jit = jit

        def __getitem__(self, grid):
            launch = self.jit[grid]

            def record(*args, **kwargs):
                compiled = launch(*args, **kwargs)
                recorded.append((grid, compiled))
                return compiled

            return record

    names = ("_fused", "_long", "_join")
    functions = {name: getattr(kernel, name) for name in names}
    for name, fn in functions.items():
        setattr(kernel, name, RecordLaunch(fn))
    try:
        kernel.run(*inputs, *outputs)
        kernel.run(*inputs, *outputs)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(3):
                kernel.run(*inputs, *outputs)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
    finally:
        for name, fn in functions.items():
            setattr(kernel, name, fn)
    expected = ["_long", "_join"] if case == "wl37" else ["_fused"]
    require([fn.name for _, fn in recorded] == expected * 5, f"{case}: unexpected launch sequence")
    launches = recorded[:len(expected)]
    require(all(grid == first_grid and fn is first_fn
                for (grid, fn), (first_grid, first_fn) in zip(recorded, launches * 5)),
            f"{case}: profiled calls did not use the archived launch objects")

    manifest = []
    for grid, fn in launches:
        live_target = fn.metadata.target
        opts = {k: getattr(fn.metadata, k) for k in ("num_ctas", "num_warps", "num_stages", "debug")}
        graded = triton.compile(fn.src, target=GPUTarget(live_target.backend, 100, live_target.warp_size),
                                 options=opts)
        for tag, binary in (("live", fn), ("graded", graded)):
            (directory / f"{fn.name}.{tag}.cubin").write_bytes(binary.kernel)
            (directory / f"{fn.name}.{tag}.ttgir").write_text(binary.asm["ttgir"])
        manifest.append({
            "name": fn.name, "grid": grid, "warp": live_target.warp_size, "arch": live_target.arch,
            "warps": opts["num_warps"], "ctas": opts["num_ctas"], "stages": opts["num_stages"],
            "live": [fn.n_regs, fn.metadata.shared, fn.metadata.tmem_size, fn.n_spills],
            "graded": [graded.metadata.shared, graded.metadata.tmem_size],
        })
    cap = min(torch.cuda.get_device_properties(inputs[0].device).multi_processor_count,
              max(1, int(os.environ["FK_TARGET_SMS"]))) if case == "wl37" else 0
    visits = expected_visits(case, qos, kvs, kernel._SPLIT_WIDTH, cap)
    manifest[0]["visits"] = visits
    (directory / "manifest.json").write_text(json.dumps(manifest))


def load_sass(cubin):
    source = {}
    labels = {}
    pending = []
    source_line = 0
    for line in command("nvdisasm", "-c", "-gi", "-novliw", str(cubin)).splitlines():
        if match := SOURCE_LINE.search(line):
            source_line = int(match[1])
        if line.startswith(".L_x_"):
            pending.append(line.partition(":")[0])
        if match := INSTRUCTION.search(line):
            pc = int(match[1], 16)
            for label in pending:
                labels[label] = pc
            pending.clear()
            source[pc] = (source_line, match[2].strip())
    live = {}
    for line in command("nvdisasm", "-c", "-lrm", "narrow", "-novliw", str(cubin)).splitlines():
        if "// |" in line and "# 0123" in line:
            headers = line.split("// |", 1)[1].split("|")
            starts = [col.index("# 0") + 2 for col in headers[:4]]
        match = INSTRUCTION.search(line)
        if not match:
            continue
        pc = int(match[1], 16)
        cols = line.split("// |", 1)[1].split("|")
        gprs = cols[0][starts[0]:-1]
        words = int(cols[0][:starts[0]].strip() or "0")
        require(sum(c != " " for c in gprs) == words, f"invalid nvdisasm live marks at {pc:#x}")
        live[pc] = (
            {i for i, c in enumerate(gprs) if c not in " ^"},
            {i for i, c in enumerate(gprs) if c not in " v"},
            int(cols[2][:starts[2]].strip() or "0"),
        )
    require(live.keys() <= source.keys() and
            all(source[pc][1] == "NOP" for pc in source.keys() - live.keys()),
            f"nvdisasm offset mismatch in {cubin.name}")
    source = {pc: op for pc, op in source.items() if pc in live}
    return source, live, labels


def mnemonic(ins):
    return ins.split()[int(ins.startswith("@"))]


def regs(ins):
    return [int(m[1]) if (m := REGISTER.match(arg.strip())) else None
            for arg in ins.split(None, int(ins.startswith("@")) + 1)[-1].split(",")]


def branches(case, source, labels):
    pcs = list(source)

    def select(start, end, line, op):
        return [pc for pc in pcs if start <= pc <= end and
                source[pc][0] == line and mnemonic(source[pc][1]).startswith(op)]

    q_loads = select(0, pcs[-1], 71, "LDG.")
    # The two vector loads belong to one Q operand. _long inlines two distinct loops.
    groups = ((q_loads[0], q_loads[2] - 16), (q_loads[2], pcs[-1])) if case == "wl37" else (
        (q_loads[0], pcs[-1]),)
    for idx, (start, end) in enumerate(groups):
        group = "P" if case == "wl37" and idx == 0 else ("U" if case == "wl37" else case[2:])
        width = 64 if group in ("1", "P") else 32
        get = lambda line, op: select(start, end, line, op)
        pages, k, v = (get(line, "LDGSTS") for line in (78, 80, 92))
        qk, pv = (get(line, "HMMA.16816.F32.BF16") for line in (81, 93))
        scales, correction, pack = get(81, "FMUL"), get(93, "FMUL"), get(93, "F2FP.BF16")
        exp = get(89, "MUFU.EX2")
        page_wait, kv_wait, drain = (get(line, "DEPBAR.LE") for line in (78, 80, 76))
        output = get(237 if group == "P" else 105, "STG.E.128")
        require(len(qk) == len(pv) == width // 4 and len(correction) == 16 and
                len(pack) == width // 16 and all(len(x) == 1 for x in (page_wait, kv_wait, drain)),
                f"{case}/{group}: unsupported grouped-dot lowering")
        # Find the actual backward-edge target, including the fused-32 uniform branch form.
        backedge = next(pc for pc in pcs if pv[-1] < pc < drain[0] and
                        mnemonic(source[pc][1]).startswith("BRA") and
                        any(labels[label] == kv_wait[0] and label + ")" in source[pc][1]
                            for label in labels))
        probability_load = get(93, "LDSM")[0]
        probability_store = get(93, "STSM")
        require(probability_store and pack[0] < probability_store[0] <= probability_store[-1] < probability_load,
                f"{case}/{group}: packed probability publication missing")
        probability_barrier = [pc for pc in pcs if probability_store[-1] < pc < probability_load and
                               mnemonic(source[pc][1]).startswith("BAR.SYNC")]
        require(probability_barrier, f"{case}/{group}: no barrier between P publication and consumption")
        first_dependent = {
            "index": next(pc for pc in pcs if page_wait[0] < pc < k[0] and
                          mnemonic(source[pc][1]).startswith("LDS")),
            "kv": get(81, "LDSM")[0],
            "score": scales[0],
            "packed": probability_load,
        }

        yield {
            "group": group, "width": width, "q": start, "pages": pages, "k": k, "v": v,
            "qk": qk, "pv": pv, "scales": scales, "correction": correction, "pack": pack,
            "exp": exp, "page_wait": page_wait[0], "kv_wait": kv_wait[0], "drain": drain[0],
            "backedge": backedge, "output": output, "consumer": first_dependent,
            "probability_exchange": probability_store + probability_barrier,
        }


def budget(segment, source, live):
    corrections = [regs(source[pc][1]) for pc in segment["correction"]]
    frequency = collections.Counter(reg for _, *args in corrections for reg in args)
    correction_regs = {reg for reg, frequency in frequency.items() if frequency > 1}
    numerator = {reg for _, *args in corrections for reg in args if reg not in correction_regs}
    require(len(numerator) == 16, "cannot recover the 16 per-lane PV numerator words")
    qk_acc = set()
    qk_start, pv_start = segment["qk"][0], segment["pv"][0]
    phases = {
        "I": (segment["q"], segment["qk"][-1]),
        "S": (segment["scales"][0], segment["pack"][-1]),
        "P": (segment["correction"][0], segment["output"][-1]),
    }
    peaks = {phase: [0, 0, 0, 0] for phase in phases}
    previous_pv = set()
    first_use = None
    for pc, (_, ins) in source.items():
        if not segment["q"] <= pc <= phases["P"][1]:
            continue
        before, after, uniform = live[pc]
        if first_use is None and pc > segment["pv"][-1] and previous_pv & before & set(regs(ins)[1:]):
            first_use = pc
            phases["P"] = (phases["P"][0], max(segment["drain"], first_use))
        accum_before = numerator | qk_acc
        if pc in segment["correction"]:
            dst, *args = regs(ins)
            prior = next(reg for reg in args if reg not in correction_regs)
            require(prior in numerator, f"lost PV rescale input at {pc:#x}")
            numerator = (numerator - {prior}) | {dst}
        if pc in segment["scales"]:
            _, raw, *_ = regs(ins)
            qk_acc.discard(raw)
        if pc in segment["qk"] or pc in segment["pv"]:
            dst, _, _, acc = regs(ins)
            read = set(range(acc, acc + 4)) if acc is not None else set()
            write = set(range(dst, dst + 4))
            if pc in segment["pv"]:
                require(read <= numerator, f"lost PV HMMA input at {pc:#x}")
                numerator = (numerator - read) | write
                previous_pv = numerator.copy()
            else:
                qk_acc = (qk_acc - read) | write
        accum_after = numerator | qk_acc
        nonacc = max(len(before - accum_before), len(after - accum_after))
        acc_words = max(len(before & accum_before), len(after & accum_after))
        for phase, (low, high) in phases.items():
            if low <= pc <= high:
                peak = peaks[phase]
                if nonacc > peak[0]:
                    peak[0], peak[3] = nonacc, pc
                peak[1] = max(peak[1], acc_words)
                peak[2] = max(peak[2], uniform)
    require(qk_start < pv_start and first_use is not None, "PV handoff was not found")
    require(not qk_acc, "unaccounted raw QK accumulator registers at the handoff")
    return phases, peaks, first_use


def resources(directory, item, tag):
    cubin = directory / f"{item['name']}.{tag}.cubin"
    raw = command("cuobjdump", "--dump-resource-usage", str(cubin))
    info = {name: int(n) for name, n in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)", raw)}
    require(len(info) == 4, "incomplete cubin resource metadata")
    reg = info["REG"]
    dynamic, tmem = item[tag][1:3] if tag == "live" else item[tag]
    shared = 256 * ((dynamic + info["SHARED"] + 255) // 256)
    threads = item["warps"] * item["warp"]
    reg_cta = threads * (8 * ((reg + 7) // 8))
    require(0 < reg <= 255 and threads == 128 and item["ctas"] == 1 and
            shared <= 227 * 1024 and tmem == 0,
            f"{cubin.name}: resource limits or no-spill contract violated: {info}, {shared=}, {tmem=}")
    if info["STACK"] or info["LOCAL"]:
        sass, _, _ = load_sass(cubin)
        for pc, (line, ins) in sass.items():
            if mnemonic(ins).startswith(("LDL", "STL")):
                phase = ("indexed/QK" if 70 <= line <= 83 else "softmax" if 84 <= line <= 91
                         else "PV" if 92 <= line <= 95 else "routing/epilogue")
                print(f"{cubin.name} local spill {pc:#x} kernel.py:{line} {phase}: {ins}")
        raise ValueError(f"{cubin.name}: cubin uses local storage: {info}")
    limiting, ctas = min({"R": 65536 // reg_cta, "S": 228 * 1024 // shared,
                         "W": 64 // item["warps"], "B": 32}.items(), key=lambda kv: kv[1])
    return f"{reg}/{dynamic + info['SHARED']}/{tmem}/{ctas}{limiting}", cubin


def report_api(ncu):
    version = re.search(r"Version (\d+\.\d+\.\d+)", command(ncu, "--version"))[1]
    roots = [Path(ncu).resolve().parent, Path(ncu).resolve().parents[1],
             Path("/opt/nvidia/nsight-compute") / version]
    for root in roots:
        extras = root / "extras" / "python"
        if (extras / "ncu_report.py").is_file():
            sys.path.insert(0, str(extras))
            import ncu_report
            return ncu_report
    raise ValueError(f"NCU {version} report reader unavailable")


def per_pc(action, name, required=False):
    metric = action.metric_by_name(name)
    if metric is None or not metric.has_correlation_ids():
        require(not required, f"NCU source metric {name} unavailable")
        return {}
    ids = metric.correlation_ids()
    return {ids.as_uint64(i): metric.as_uint64(i) for i in range(metric.num_instances())
            if metric.has_value(i)}


def instruction_key(ins):
    parts = ins.strip().rstrip(";").upper().split()
    if not parts:
        return ""
    i = int(parts[0].startswith("@"))
    op = parts[i]
    operands = "".join(parts[i + 1:]).replace(".REUSE", "")
    if op.split(".", 1)[0] == "LDGSTS":
        # NCU renders the global source and zero-fill predicate before the
        # shared destination. nvdisasm renders the shared destination first.
        copy = re.fullmatch(r"(DESC\[[^,]+),(!?P(?:[0-6]|T)),(\[[^,]+\])", operands)
        if copy:
            global_src, zero_fill, shared_dst = copy.groups()
            operands = f"{shared_dst},{global_src},{zero_fill}"
    # The report prints a numerical target where nvdisasm uses a local label.
    if op.startswith("BRA"):
        operands = operands.rpartition(",")[0]
    operands = re.sub(r"0X[0-9A-F]+", lambda m: hex(int(m[0], 16)), operands)
    return tuple(parts[:i]), op, operands


def correlate_pcs(case, action, source, counts, required):
    """Pair report PCs with original cubin instructions without mixing their offsets."""
    base = min(counts) if min(counts) > max(source) else 0
    originals = {pc: instruction_key(ins) for pc, (_, ins) in source.items()}
    reported = {pc: action.sass_by_pc(pc + base) for pc in range(0, max(source) + 16, 16)}
    keys = {pc: instruction_key(ins) for pc, ins in reported.items() if ins}
    direct = {pc: pc + base for pc, key in originals.items() if keys.get(pc) == key}
    unused = set(keys) - direct.keys()
    unmatched = originals.keys() - direct.keys()
    mapping = direct.copy()
    for pc in sorted(required - direct.keys()):
        # Report-side SASS can put an instruction in a nearby slot. Demand a
        # unique operand match in both directions before transferring its counters.
        candidates = [other for other in unused
                      if abs(other - pc) <= 8 * 16 and keys[other] == originals[pc]]
        if len(candidates) == 1:
            other = candidates[0]
            reverse = [original for original in unmatched
                       if abs(original - other) <= 8 * 16 and originals[original] == keys[other]]
            if reverse == [pc]:
                mapping[pc] = other + base
                unused.remove(other)
                continue
        nearby = [(hex(other + base), reported[other])
                  for other in sorted(reported) if abs(other - pc) <= 2 * 16]
        raise ValueError(f"{case}: ambiguous SASS correlation at cubin {pc:#x} "
                         f"{source[pc][1]!r}; report neighborhood {nearby!r}")
    ordered = [mapping[pc] for pc in sorted(required)]
    require(ordered == sorted(set(ordered)), f"{case}: execution evidence is not in cubin instruction order")
    return mapping, base


def check_visits(case, branch, visits, launches, warps, issued, threads, first_use):
    factor = launches * warps
    entries, trips = (visits[k] * factor for k in ("entries", "trips"))
    consumer = branch["consumer"]
    # Count the mandatory consumers also. NCU need not provide an executed
    # counter instance for every control or synchronization instruction.
    sites = {
        "index LDS": (consumer["index"], entries),
        "K LDSM": (consumer["kv"], trips),
        "first QK": (branch["qk"][0], trips),
        "score scale": (consumer["score"], trips),
        "first PV": (branch["pv"][0], trips),
    }
    missing = [f"{label}@{pc:#x} issued={issued[pc]}/{expected} pred-on={threads[pc]}"
               for label, (pc, expected) in sites.items()
               if issued[pc] != expected or not threads[pc]]
    require(not missing, f"{case}/{branch['group']}: " + "; ".join(missing))
    returns_to_loop = issued[branch["qk"][0]] - issued[consumer["index"]]
    require(returns_to_loop == visits["continuations"] * factor, "inconsistent loop visits")
    require(issued[first_use] > 0,
            f"{case}/{branch['group']}: no first numerator read at {first_use:#x}")
    require(any(threads[pc] for pc in branch["output"]),
            f"{case}/{branch['group']}: no predicated-on output stores " +
            str([(hex(pc), issued[pc]) for pc in branch["output"]]))
    return entries, trips


def analyze(case, directory, api):
    all_items = json.loads((directory / "manifest.json").read_text())
    item = all_items[0]
    live_resource, cubin = resources(directory, item, "live")
    graded_resource, graded_cubin = resources(directory, item, "graded")
    source, live, labels = load_sass(cubin)
    source_g, live_g, labels_g = load_sass(graded_cubin)
    layouts = list(branches(case, source, labels))
    live_budgets = {b["group"]: budget(b, source, live) for b in layouts}
    graded = {b["group"]: budget(b, source_g, live_g)[1] for b in branches(case, source_g, labels_g)}
    if len(all_items) == 2:
        j = all_items[1]
        print("join local/graded", resources(directory, j, "live")[0],
              resources(directory, j, "graded")[0], "grid", j["grid"])

    report = api.load_report(str(directory / "ncu.ncu-rep"))
    actions = []
    for i in range(report.num_ranges()):
        batch = report.range_by_idx(i)
        for j in range(batch.num_actions()):
            actions.append(batch.action_by_idx(j))
    require(len(actions) == 3, f"{case}: expected three profiled primary launches, got {len(actions)}")

    issued = collections.Counter()
    threads = collections.Counter()
    sectors = collections.Counter()
    samples = collections.Counter()
    stalls = {name: collections.Counter() for name in STALLS}
    required = set()
    for b in layouts:
        required.update((*b["qk"], *b["pv"], *b["pages"], *b["k"], *b["v"],
                         b["pack"][0], b["exp"][0], b["page_wait"], b["kv_wait"], b["drain"],
                         b["backedge"], *b["output"], live_budgets[b["group"]][2],
                         *b["consumer"].values(), *b["probability_exchange"], b["correction"][0]))
    remapped = set()
    for action in actions:
        for name, expected in zip(METRICS, (item["grid"][0], item["warps"] * item["warp"],
                                            item["live"][0], item["live"][1], 0, 0)):
            metric = action.metric_by_name(name)
            require(metric is not None and metric.has_value() and metric.as_uint64() == expected,
                    f"{case}: {name} expected {expected}, got " +
                    str(metric.as_uint64() if metric is not None and metric.has_value() else "unavailable"))
        source_counts = per_pc(action, "inst_executed", True)
        require(source_counts, f"{case}: no executed SASS PCs")
        mapping, base = correlate_pcs(case, action, source, source_counts, required)
        remapped.update((pc, mapping[pc] - base) for pc in required if mapping[pc] != pc + base)

        def accumulate(dest, values):
            dest.update({pc: values[report_pc] for pc, report_pc in mapping.items() if report_pc in values})

        accumulate(issued, source_counts)
        accumulate(threads, per_pc(action, "thread_inst_executed_true", True))
        accumulate(sectors, per_pc(action, "memory_l2_theoretical_sectors_global"))
        accumulate(samples, per_pc(action, "smsp__pcsamp_sample_count"))
        for name, counts in stalls.items():
            accumulate(counts, per_pc(action, f"smsp__pcsamp_warps_issue_stalled_{name}"))
    if remapped:
        shifts = collections.Counter(other - pc for pc, other in remapped)
        print(f"{case} cubin -> report: {len(remapped)} verified offsets moved, deltas={dict(shifts)}")

    digest = hashlib.sha256(cubin.read_bytes()).hexdigest()
    summary = [f"{case} {item['arch']}/100 {digest[:8]} grid={item['grid'][0]} {live_resource}:{graded_resource} spill=0/0"]
    for b in layouts:
        name = b["group"]
        phases, peaks, first_use = live_budgets[name]
        copy_waits = [b["page_wait"], b["kv_wait"], b["drain"]]
        entries, trips = check_visits(case, b, item["visits"][name], len(actions), item["warps"],
                                     issued, threads, first_use)
        softmax_checks = (b["exp"][0], b["pack"][0], b["probability_exchange"][0], b["consumer"]["packed"])
        require(all(threads[pc] > 0 for pc in softmax_checks), f"{case}/{name}: softmax/exchange " +
                str([(hex(pc), issued[pc], threads[pc]) for pc in softmax_checks]))
        require(any(count for counts in (samples, *stalls.values()) for pc, count in counts.items()
                    if b["page_wait"] <= pc <= b["drain"]),
                f"{case}/{name}: no PC samples on the grouped branch")

        def sample_at(pc):
            return {name: counts[pc] for name, counts in stalls.items() if counts[pc]}

        def ops(pcs):
            return [[hex(pc), mnemonic(source[pc][1]), issued.get(pc), threads.get(pc),
                     sectors.get(pc), sample_at(pc)]
                    for pc in pcs]

        qk_pc, pv_pc = b["qk"][0], b["pv"][0]
        v0 = [pc for pc in b["v"] if pc < b["kv_wait"]]
        next_v = [pc for pc in b["v"] if b["kv_wait"] < pc < b["backedge"]]
        next_k = [pc for pc in b["k"] if b["kv_wait"] < pc < b["backedge"]]
        require(v0 and next_v and next_k and any(threads[pc] for pc in v0) and
                any(threads[pc] for pc in b["k"] if pc < b["kv_wait"]),
                f"{case}/{name}: missing current K/V copy evidence")
        if trips > entries:
            require(any(threads[pc] for pc in next_k) and any(threads[pc] for pc in next_v),
                    f"{case}/{name}: missing next-tile copy issue on a repeated visit")
            require(threads[b["correction"][0]] > 0, f"{case}/{name}: no PV rescale consumer")
        independent = {
            "index_pending": [pc for pc, (_, ins) in source.items()
                              if b["pages"][0] < pc < b["page_wait"] and threads[pc] and
                              mnemonic(ins).startswith(("STS", "IADD", "IMAD", "CS2R"))][:4],
            "kv_pending": [pc for pc in b["pages"] if v0[0] < pc < b["kv_wait"] and threads[pc]][:4],
            "pv_pending": [pc for pc in next_k + next_v
                           if pv_pc < pc < b["pv"][-1] and threads[pc]][:4] if trips > entries else [],
        }
        # The shared pre-QK wait serializes the current V transfer against QK.
        # Only the split workload has valid next-tile transfers. Its dynamic
        # instruction counts establish issue interleaving, while PC samples
        # count exposed waits. Neither observable measures completion timestamps.
        placement = "single trip; tail copies masked"
        if trips > entries:
            placement = "next K/V vs PV issue: " + "/".join(
                "inside" if any(pv_pc < pc < b["pv"][-1] for pc in copies)
                else "before" if copies[0] < pv_pc else "after"
                for copies in (next_k, next_v))
        print(f"[MEASURED] {case}/{name} cubin={digest} trips/entries={trips}/{entries} {placement}")
        print(json.dumps({
            "segments": {phase: {"pc": [hex(pc) for pc in span],
                                 "gpr_nonacc": peaks[phase][0], "acc": peaks[phase][1],
                                 "uniform": peaks[phase][2], "peak_pc": hex(peaks[phase][3]),
                                 "graded_compile_nonacc": graded[name][phase][0]}
                         for phase, span in phases.items()},
            "page/consumer": ops([b["pages"][0], b["page_wait"], b["consumer"]["index"]]),
            "k,v/joint wait/consumer": ops([b["k"][0], v0[0], b["kv_wait"], b["consumer"]["kv"], qk_pc]),
            "score/exp/pack": ops([b["consumer"]["score"], b["exp"][0], b["pack"][0],
                                   *b["probability_exchange"], b["consumer"]["packed"], pv_pc]),
            "pv/nextK/nextV/backedge/drain/output": ops([pv_pc, next_k[0], next_v[0], b["pv"][-1],
                                                       first_use, b["backedge"], b["drain"], *b["output"]]),
            "repeated_tile_warp_visits": trips - entries,
            "next_pv_consumer": ops([b["correction"][0]]) if trips > entries else [],
            "independent_issues": {group: ops(pcs) for group, pcs in independent.items()},
            "dependency_model": [
                "page wait -> LDS of index -> addresses",
                "K+V+prefetched page wait -> K LDSM -> QK HMMA -> score scale",
                "row max and exp2 -> BF16 pack -> STSM/barrier/LDSM -> PV HMMA",
                "PV -> rescale on backedge or first numerator use in epilogue",
            ],
            "fragment_classes": {
                "I": {"gpr": "page, addresses, masks, BF16 Q/K fragments, FP32 QK and row/PV state",
                      "shared": "Q, K, V and index tile"},
                "S": {"gpr": "logits, FP32 exp2/rescale/row/PV state, packed BF16 probability",
                      "shared": "Q, staged V and probability exchange"},
                "P": {"gpr": "BF16 probability/V fragments, FP32 numerator/row state, next-copy addresses and masks",
                      "shared": "Q, P/V and recycled index/K/V slots"},
            },
            "shared_live": {"Q": 4096, "K": b["width"] * 256, "V": b["width"] * 256,
                            "Index": b["width"] * 4, "PackedP": b["width"] * 32},
            "tmem": 0,
        }, separators=(",", ":")))
        layout = "shared Q, one K/V/index slot, BF16 P exchange"
        print(f"{name} {layout}, FP32 QK/PV GPRs, FP32 row state")
        for phase, (lo, hi) in phases.items():
            peak = peaks[phase]
            summary.append(f"{name}{phase} {lo:x}-{hi:x} G/A/U={peak[0]}/{peak[1]}/{peak[2]} "
                           f"B200G={graded[name][phase][0]} @{peak[3]:x}")
        waits = "/".join(f"{pc:x}:{sum(counts[pc] for kind, counts in stalls.items() if kind != 'selected')}"
                         for pc in copy_waits)
        summary.append(f"{name} waits/samples {waits} trips/entries={trips}/{entries} "
                       f"V0={v0[0]:x} QK={qk_pc:x} P={b['pack'][0]:x} "
                       f"PV={pv_pc:x}-{b['pv'][-1]:x} K+/V+={next_k[0]:x}/{next_v[0]:x} use={first_use:x}")
    return summary


def main():
    require(os.getenv("LB_CLOCK_STATE", "").startswith("locked "), "card clock lock unavailable")
    ncu = shutil.which("ncu")
    require(ncu is not None, "NCU unavailable")
    api = report_api(ncu)
    summary = []
    failures = []
    with tempfile.TemporaryDirectory(prefix=".grouped_dot-", dir=ROOT / "notes") as tmp:
        env = {**os.environ, "TRITON_CACHE_DIR": str(Path(tmp) / "triton"),
               "TRITON_DISABLE_LINE_INFO": "0", "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": tmp,
               "FK_TARGET_SMS": os.getenv("FK_TARGET_SMS", "148")}
        for case in CASES:
            directory = Path(tmp) / case
            directory.mkdir()
            args = [ncu, "--profile-from-start", "off", "--kernel-name", "regex:^_(fused|long)$",
                    "--launch-count", "3", "--clock-control", "none", "--cache-control", "all",
                    "--section", "SourceCounters", "--metrics", ",".join(METRICS),
                    "--warp-sampling-interval", "1", "-o", str(directory / "ncu"),
                    sys.executable, str(Path(__file__).resolve()), "--capture", case, str(directory)]
            try:
                subprocess.run(args, env=env, check=True)
                summary.extend(analyze(case, directory, api))
            except (ValueError, StopIteration, KeyError, IndexError, subprocess.CalledProcessError) as error:
                failures.append(f"{case}: {error}")
                print(f"D0.6 case failed: {failures[-1]}", flush=True)
    print("D0.6 local/graded regs,shared,TMEM,CTA-limit; I/S/P index,softmax,PV")
    print("\n".join(summary))
    require(not failures, " | ".join(failures))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture(sys.argv[2], Path(sys.argv[3]))
    else:
        try:
            main()
        except (ValueError, StopIteration, KeyError, IndexError, subprocess.CalledProcessError) as error:
            print(f"D0.6 incomplete: {error}")
            print("PROBE FAIL max_diff=n/a")
            raise
        print("PROBE PASS max_diff=n/a")
