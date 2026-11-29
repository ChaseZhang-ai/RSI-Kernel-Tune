"""Audit the delivered GEMM's compiled pipeline and smoke the full card."""

import operator
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from bisect import bisect_left
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import torch
import triton

import kernel
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


# Prologue, supply, MMA, drain acquire, drain read, drain exchange, drain tail.
CAPS = {
    "wl30": (17, 27, 29, 21, 28, 28, 1),
    "wl28": (19, 27, 29, 23, 38, 38, 1),
    "wl24": (21, 28, 29, 24, 39, 39, 1),
    "wl16": (31, 25, 29, 35, 98, 98, 1),
    "wl0": (22, 25, 29, 26, 91, 57, 1),
    "wl40": (21, 26, 31, 27, 92, 58, 1),
}
DATA_REG = re.compile(r"%r(?:d|s)?\d+\b")
BLOCK = r"\$L__BB\d+_\d+"


def ptx_liveness(ptx):
    """Backward dataflow over PTX branches; count data-register words."""
    ops, defs, uses, branches = [], [], [], []
    labels = {}
    for raw in ptx.splitlines():
        line = raw.partition("//")[0].strip()
        if re.fullmatch(BLOCK + ":", line):
            labels[line[:-1]] = len(ops)
        match = re.fullmatch(r"(@!?%\w+\s+)?([a-z][\w.:]*)(?:\s+(.*))?;", line)
        if not match:
            continue
        guard, op, args = match.groups()
        args = args or ""
        # Wait loops are inline and leave their data registers unmodified.
        if args == "waitLoop":
            continue
        dest, _, rest = args.partition(",")
        if dest.startswith("{"):
            dest, _, rest = args.partition("}")
        side_effect = op.startswith(("st.", "stmatrix.", "bar.", "barrier.", "mbarrier.", "cp.async.",
                                     "tcgen05.", "fence.", "setmaxnreg.", "bra", "ret"))
        writes = set(DATA_REG.findall(dest)) if not side_effect or op.startswith("tcgen05.ld.") else set()
        read = set(DATA_REG.findall(rest if writes else args))
        ops.append(op)
        defs.append(writes)
        uses.append(read)
        branches.append((guard, args))

    jump_labels = re.search(r"\.branchtargets\s+(.*?);", ptx, re.S).group(1)
    successors = []
    for i, (op, (guard, args)) in enumerate(zip(ops, branches)):
        if op.startswith("bra") and args in labels:
            successors.append([labels[args], i + 1] if guard else [labels[args]])
        elif op.startswith("brx."):
            successors.append([labels[name] for name in re.findall(BLOCK, jump_labels)])
        elif op.startswith(("ret", "exit")):
            successors.append([])
        else:
            successors.append([i + 1])

    live_in = [set() for _ in range(len(ops) + 1)]
    live_out = live_in.copy()
    changed = True
    while changed:
        changed = False
        for i in reversed(range(len(ops))):
            out = set().union(*(live_in[j] for j in successors[i]))
            incoming = uses[i] | (out - defs[i])
            if incoming != live_in[i] or out != live_out[i]:
                live_in[i], live_out[i] = incoming, out
                changed = True

    def words(registers):
        return sum(2 if reg.startswith("%rd") else 1 for reg in registers)

    peaks = [max(words(a), words(b)) for a, b in zip(live_in, live_out)]
    return ops, labels, peaks, live_out, defs, uses, branches


def ptx_segments(ptx, en_count):
    ops, labels, peaks, live_out, defs, uses, branches = ptx_liveness(ptx)
    marks = lambda prefix: [i for i, op in enumerate(ops) if op.startswith(prefix)]
    reads = marks("tcgen05.ld.")
    read_waits = marks("tcgen05.wait::ld")
    store_waits = marks("cp.async.bulk.wait_group.read")
    stores = marks("cp.async.bulk.tensor.2d.global.shared")
    load_expects = marks("mbarrier.arrive.expect_tx")
    wait_barriers = marks("mbarrier.try_wait.parity")
    commits = marks("tcgen05.commit.")
    release = marks("mbarrier.arrive.shared")
    assert len(reads) == len(read_waits) == len(stores) == en_count
    assert len(store_waits) == en_count + 1
    assert len(wait_barriers) == 4 and len(commits) == 2 and len(release) == 1
    assert len(load_expects) == 1
    acc_ready, load_free, acc_free, load_ready = wait_barriers
    assert load_free < load_expects[0] < acc_free < load_ready < commits[0] < commits[1]
    assert acc_ready < reads[0] and stores[-1] < release[0] < store_waits[-1]

    # Role entries are the first two targets in the compiler's warp dispatch.
    targets = re.search(r"\.branchtargets\s+(" + BLOCK + r"),\s+(" + BLOCK + r"),", ptx)
    assert targets is not None
    supply, mma = (labels[target] for target in targets.groups())
    assert supply < load_free < mma < acc_free
    loop_branch = max(i for i in range(release[0], store_waits[-1]) if ops[i].startswith("bra"))
    drain_start = labels[branches[loop_branch][1]]
    assert drain_start < acc_ready
    drain_read = []
    drain_exchange = []
    for read, ready, wait, store in zip(reads, read_waits, store_waits, stores):
        assert read < ready < wait < store
        writes = [i for i in range(wait + 1, store) if ops[i].startswith(("st.shared", "stmatrix."))]
        assert writes and any(ops[i].startswith("fence.proxy.async") for i in range(writes[-1] + 1, store))
        # Follow data descendants of each TMEM load to the shared writes.
        # Ignore a register as soon as another instruction redefines it.
        payload = defs[read].copy()
        for i in range(read + 1, writes[-1] + 1):
            carries_data = bool(uses[i] & payload)
            payload.difference_update(defs[i])
            if carries_data:
                payload.update(defs[i])
        assert not (payload & live_out[writes[-1]])
        drain_read.append(max(peaks[read:wait]))
        drain_exchange.append(max(peaks[wait:store + 1]))
    assert all(previous < current for previous, current in zip(stores, reads[1:]))
    return (
        max(peaks[:drain_start]),
        max(peaks[supply:mma]),
        max(peaks[mma:]),
        max(peaks[drain_start:reads[0]]),
        max(drain_read),
        max(drain_exchange),
        peaks[store_waits[-1]],
    )


SSA = r"%[\w.#]+"
BINARY = {
    "addi": operator.add,
    "muli": operator.mul,
    "divsi": operator.floordiv,
    "remsi": operator.mod,
    "andi": operator.and_,
    "xori": operator.xor,
    "subi": operator.sub,
    "minsi": min,
}


class Region:
    def __init__(self, text, captures):
        self.lines = text.splitlines()
        self.captures = captures
        self.defs = dict(re.findall(r"^\s*(" + SSA + r") = ([^\n]+)", text, re.M))

    def ops(self, opcode):
        return [(i, line.split(opcode + " ", 1)[1].split(" : ", 1)[0])
                for i, line in enumerate(self.lines) if opcode + " " in line]

    def resolve(self, name, values):
        if name in values:
            return values[name]
        if name in self.captures:
            return values.get(self.captures[name], self.captures[name])
        if not name.startswith("%"):
            return int(name)
        op, arg = self.defs[name].split(" ", 1)
        if op == "arith.constant":
            constant = arg.split()[0]
            return True if constant == "true" else int(constant)
        if op == "tt.get_program_id":
            return values[arg.split()[0]]
        registers = re.findall(SSA, arg.split(" : ", 1)[0])
        operands = [self.resolve(reg, values) for reg in registers]
        if op.startswith("arith.") and op[6:] in BINARY:
            return BINARY[op[6:]](*operands)
        if op == "ttg.memdesc_index":
            return tuple(operands)
        if op == "ttg.memdesc_trans":
            assert "order = array<i32: 1, 0>" in arg
            return ("transpose", operands[0])
        if op == "ttng.tmem_subslice":
            return (*operands[0], int(re.search(r"\bN = (\d+)", arg)[1]))
        if op == "arith.cmpi":
            assert arg.startswith("ne,")
            return operands[0] != operands[1]
        raise AssertionError(f"unhandled definition {name} = {self.defs[name]}")

    def loops(self):
        loops = []
        for line in self.lines:
            if " = scf.for " not in line:
                continue
            match = re.search(
                rf"({SSA})(?::\d+)? = scf.for ({SSA}) = ({SSA}) to ({SSA}) step ({SSA}) iter_args\(([^)]*)\)",
                line,
            )
            result, var, low, high, stride, carried = match.groups()
            indent = len(line) - len(line.lstrip())
            yield_line, = (s for s in self.lines if s.startswith(" " * (indent + 2) + "scf.yield "))
            yielded = re.findall(SSA, yield_line.split(" : ", 1)[0])
            pairs = [tuple(pair.split(" = ")) for pair in carried.split(", ")]
            loops.append((result, var, low, high, stride, pairs, yielded))
        return loops


def ttgir_schedule(ttgir, config, splits):
    """Check the generated IR's dataflow around first issue and ring wraps."""
    tm, tn, tk, stages, swap, slots, _, _, en, _ = config
    beats_per_tile = 14336 // (tk * splits)
    subtiles = tn // (en or tn)
    capture_match = re.search(r"ttg.warp_specialize\(([^)]*)\)", ttgir)
    captured = capture_match[1].split(", ")
    prologue, regions = ttgir.split("    default {", 1)
    drain_block, supply_block, mma_block = re.split(r"^    partition[01]", regions, flags=re.M)
    drain = Region(drain_block, {reg: reg for reg in captured + ["%c"]})
    partitions = []
    for block in (supply_block, mma_block):
        header = block.splitlines()[0]
        assert "num_warps(1)" in header
        args = re.findall(r"(%arg\d+):", header)
        assert len(args) == len(captured)
        partitions.append(Region(block, dict(zip(args, captured))))
    supply, mma = partitions

    # Every slot starts at phase zero with one arrival required.
    init = Region(prologue, {reg: reg for reg in captured})
    drain.defs = {**init.defs, **drain.defs}
    initialized = set()
    for _, raw in init.ops("ttng.init_barrier"):
        barrier, arrival_count = raw.split(", ")
        assert arrival_count == "1"
        initialized.add(init.resolve(barrier, {}))
    assert initialized == {
        (ring, i)
        for ring, depth in (("%load_free", stages), ("%load_ready", stages),
                            ("%acc_free", slots), ("%acc_ready", slots))
        for i in range(depth)
    }

    # Validate that s starts at zero, advances once per MMA beat and carries
    # across tile boundaries, while q advances once per completed tile.
    state = {"%a_0": 4 * tm - 1, "%workers": 3, "x": 2, "y": 0}
    for region, carry_count in ((drain, 1), (supply, 1), (mma, 2)):
        outer, *inner = region.loops()
        _, tile, low, high, stride, carried, yielded = outer
        assert region.resolve(low, state) == 2
        assert region.resolve(high, state) == 4 * (4096 // tn)
        assert region.resolve(stride, state) == 3
        assert len(carried) == len(yielded) == carry_count
        assert all(region.resolve(initial, state) == 0 for _, initial in carried)
        if inner:
            (result, k, low, high, stride, [(beat, start)], [end]), = inner
            assert start == carried[0][0] and yielded[0] == result
            assert [region.resolve(v, state) for v in (low, high, stride)] == [0, beats_per_tile, 1]
            assert all(region.resolve(end, {**state, beat: s}) == s + 1
                       for s in (0, stages - 1, stages, beats_per_tile))
        if region is not supply:
            q = carried[-1][0]
            assert all(region.resolve(yielded[-1], {**state, q: n}) == n + 1
                       for n in (0, slots - 1, slots))

    (free_wait,) = supply.ops("ttng.wait_barrier")
    (expect,) = supply.ops("ttng.barrier_expect")
    copies = supply.ops("ttng.async_tma_copy_global_to_local")
    assert len(copies) == 2 and free_wait[0] < expect[0] < copies[0][0]
    assert not supply.ops("ttng.tc_gen5_mma")
    acquire, ready_wait = mma.ops("ttng.wait_barrier")
    (multiply,) = mma.ops("ttng.tc_gen5_mma")
    (complete,) = mma.ops("ttng.tc_gen5_commit")
    assert acquire[0] < ready_wait[0] < multiply[0] < complete[0]
    assert "{is_async}" in multiply[1] and not mma.ops("ttng.async_tma_copy_global_to_local")

    (drain_wait,) = drain.ops("ttng.wait_barrier")
    (release,) = drain.ops("ttng.arrive_barrier")
    (exchange,) = drain.ops("ttg.local_alloc")
    load = drain.ops("ttng.tmem_load")
    wait = drain.ops("ttng.async_tma_store_wait")
    stage = drain.ops("ttg.local_store")
    fence = drain.ops("ttng.fence_async_shared")
    stores = drain.ops("ttng.async_tma_copy_local_to_global")
    assert len(wait) == subtiles + 1
    assert len(load) == len(stage) == len(fence) == len(stores) == subtiles
    assert len(drain.ops("arith.truncf")) == (subtiles if splits == 1 else 0)
    assert drain_wait[0] < load[0][0] and stores[-1][0] < release[0] < wait[-1][0]
    assert all("pendings = 0" in op for _, op in wait)
    cursor = drain_wait[0]
    buffer = re.search(SSA, drain.lines[exchange[0]])[0]
    for i in range(subtiles):
        assert cursor < load[i][0] < wait[i][0] < stage[i][0] < fence[i][0] < stores[i][0]
        assert stage[i][1].endswith(", " + buffer) and stores[i][1].endswith(" " + buffer)
        cursor = stores[i][0]

    def tokens(region, op, values):
        args = re.findall(SSA + r"|(?<![\w.%])\d+\b", op[1])
        return [region.resolve(arg, values) for arg in args]

    _, s_tile, *_ = supply.loops()[0]
    _, s_k, *_, [(s_beat, _)], _ = supply.loops()[1]
    _, m_k, *_, [(m_beat, _)], _ = mma.loops()[1]
    m_q = mma.loops()[0][-2][-1][0]
    d_q = drain.loops()[0][-2][-1][0]
    for q in range(2 * slots + 1):
        acc_slot, acc_phase = q % slots, (q // slots) & 1
        d_state = {**state, d_q: q}
        assert tokens(drain, drain_wait, d_state) == [("%acc_ready", acc_slot), acc_phase, True]
        assert tokens(drain, release, d_state) == [("%acc_free", acc_slot), 1, True]
        for i, op in enumerate(load):
            location = ("%acc", acc_slot) if swap else ("%acc", acc_slot, i * (en or tn))
            assert tokens(drain, op, d_state) == [location]
        for k in range(beats_per_tile):
            s = q * beats_per_tile + k
            slot, phase = s % stages, (s // stages) & 1
            m_state = {**state, m_beat: s, m_q: q, m_k: k}
            assert tokens(mma, acquire, m_state) == [("%acc_free", acc_slot), acc_phase ^ 1, True]
            assert tokens(mma, ready_wait, m_state) == [("%load_ready", slot), phase, True]
            assert tokens(mma, complete, m_state) == [("%acc_ready", acc_slot)]
            lhs, rhs = ("%b_ring", "%a_ring") if swap else ("%a_ring", "%b_ring")
            assert tokens(mma, multiply, m_state) == [
                (lhs, slot), ("transpose", (rhs, slot)), ("%acc", acc_slot), k != 0,
                True, ("%load_free", slot), True,
            ]
            for split in range(splits):
                s_state = {**state, "y": split, s_tile: 2 + q * 3, s_k: k, s_beat: s}
                ready = ("%load_ready", slot)
                assert tokens(supply, free_wait, s_state) == [("%load_free", slot), phase ^ 1, True]
                assert tokens(supply, expect, s_state) == [ready, (tm + tn) * tk * 2, True]
                for copy, desc, ring in zip(copies, ("%a", "%b"), ("%a_ring", "%b_ring")):
                    # Coordinates may use the grouped tile order. K must cover each split.
                    registers = re.findall(SSA, copy[1])
                    assert supply.resolve(registers[0], s_state) == desc
                    assert supply.resolve(registers[2], s_state) == k * tk + split * (14336 // splits)
                    assert [supply.resolve(r, s_state) for r in registers[3:]] == [(ring, slot), ready, True]
    return 1, stages


def sass_counts(cubin):
    tool = shutil.which("nvdisasm") or shutil.which("cuobjdump")
    assert tool, "CUDA disassembly tool unavailable"
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        image = Path(scratch) / "compiled.cubin"
        image.write_bytes(cubin)
        command = [tool, str(image)] if Path(tool).name == "nvdisasm" else [tool, "-sass", str(image)]
        sass = subprocess.check_output(command, text=True)
    counts = tuple(len(re.findall(r"\b" + op + r"\b", sass))
                   for op in ("UTMALDG", "UTCHMMA", "UTCBAR", "LDTM", "UTMASTG"))
    assert counts[0] >= 2 and counts[1] >= 1 and counts[2] >= 2 and counts[3] >= 1 and counts[4] >= 1
    return counts


def launch_audit():
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(SOL_SEED)
    props = torch.cuda.get_device_properties(device)
    problem = load_problem()
    workloads = workload_views(problem)
    expected_names = [f"wl{i}" for i in range(43)]
    assert [view["_wl_name"] for view in workloads] == expected_names
    n = problem["definition"]["axes"]["N"]["value"]
    sms = kernel._target_sms(device)
    assert sms == min(int(os.environ["FK_TARGET_SMS"]), props.multi_processor_count)
    print(f"device={props.name} Triton={triton.__version__} effective_sms={sms}", flush=True)

    entries = [kernel._matmul, kernel._sum_partials, kernel._gemv, kernel._strided_gemm]
    launches = []
    resource_rows = {}

    def capture(entry, *args, **kwargs):
        compiled = entry(*args, **kwargs)
        launches.append((compiled, tuple(kwargs["grid"])))
        return compiled

    def check_resources(compiled):
        meta = compiled.metadata
        regs = compiled.n_regs
        spill = compiled.n_spills
        warps = meta.num_warps
        threads = warps * 32
        registers = triton.cdiv(regs, 8) * 8 * threads
        smem = meta.shared
        tmem = getattr(meta, "tmem_size", 0) or 0
        assert meta.num_ctas == 1 and 1 <= threads <= 1024
        assert 1 <= regs <= 255 and registers <= 65536
        assert smem <= 227 * 1024 and tmem <= 512
        resident = min(
            32, 64 // warps, 2048 // threads, 65536 // registers,
            (228 * 1024) // smem if smem else 32,
            512 // tmem if tmem else 32,
        )
        assert resident >= 1
        assert spill == 0, f"{compiled.name}: spills={spill}"
        resource_rows.setdefault(compiled.name, set()).add((threads, regs, smem, tmem, resident))

    def checked_run(args, expected):
        launches.clear()
        kernel.run(*args)
        torch.cuda.synchronize(device)
        got = [(compiled.name, grid) for compiled, grid in launches]
        assert got == expected, f"dispatch={got} expected={expected}"
        for compiled, _ in launches:
            check_resources(compiled)

    # The probe observes return values from the real JIT launches via the Python
    # interface; no compiled code or runtime launch arguments are modified.
    audits = {}
    with ExitStack() as stack:
        for entry in entries:
            stack.enter_context(patch.object(entry, "run", partial(capture, entry.run)))
        for view in workloads:
            name = view["_wl_name"]
            print(f"launch {name}", flush=True)
            inputs = gen_inputs(view, device)
            outputs = allocate_outputs(view, device)
            m = view["workload"]["axes"]["M"]
            if m == 1:
                checked_run([*inputs, *outputs], [("_gemv", (n // 2,))])
            else:
                config = kernel._GEMM_CONFIGS[bisect_left(kernel._GEMM_ROW_LIMITS, m)]
                splits = min(config.splits, sms)
                tiles = triton.cdiv(m, config.tm) * (n // config.tn)
                workers = min(tiles, sms // splits)
                expected = [("_matmul", (workers, splits))]
                if splits > 1:
                    expected.append(("_sum_partials", (m * (n // 256),)))
                checked_run([*inputs, *outputs], expected)
                if name in CAPS:
                    audits[name] = (launches[0][0], config, splits)
            del inputs, outputs

        # A real card extent with active row and column strides and unaligned
        # base pointers for both operands and the destination.
        inputs = gen_inputs(workloads[0], device)
        outputs = allocate_outputs(workloads[0], device)
        views = []
        for tensor in [*inputs, *outputs]:
            rows, cols = tensor.shape
            storage = torch.empty((rows, 2 * cols + 1), dtype=tensor.dtype, device=device)
            views.append(storage[:, 1::2])
        views[0].copy_(inputs[0])
        views[1].copy_(inputs[1])
        print("launch wl0 strided", flush=True)
        checked_run(views, [("_strided_gemm", (triton.cdiv(views[0].shape[0], 32), n // 64))])

    footprint = ", ".join(f"{name}={sorted(rows)}" for name, rows in resource_rows.items())
    print(f"smoke passed wl0-wl42 and wl0 strided, all four kernels synchronized; "
          f"resources (threads, regs, smem B, tmem cols, resident upper bound) {footprint}", flush=True)
    assert audits.keys() == CAPS.keys()
    for name, cap in CAPS.items():
        compiled, config, splits = audits[name]
        first = ttgir_schedule(compiled.asm["ttgir"], config, splits)
        peaks = ptx_segments(compiled.asm["ptx"], config.tn // (config.epilogue_n or config.tn))
        sass = sass_counts(compiled.asm["cubin"])
        print(f"{name} fill={first[0]}/{first[1]} acc_slots={config.acc_stages} "
              f"peaks/caps={','.join(f'{p}/{c}' for p, c in zip(peaks, cap))} "
              f"SASS load/MMA/commit/TMEM/store={sass} spills={compiled.n_spills}", flush=True)
        assert all(p <= c for p, c in zip(peaks, cap)), f"{name} live-word cap exceeded"
    print("waits verified: supply MMA(s-S); MMA beat s ready, drain(q-A); "
          "drain MMA(q), TMEM load before use, previous store before exchange reuse; "
          "payload registers dead after shared write, last read before release, tail store drained", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("FK_TARGET_SMS", "148")
    try:
        launch_audit()
    except AssertionError:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
