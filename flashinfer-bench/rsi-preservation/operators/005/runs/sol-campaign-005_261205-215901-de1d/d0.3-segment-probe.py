"""D0.3: profile the exact seed dispatch and pair its SASS schedule with live sets."""

from collections import deque
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from m0_smoke import CARD_ROWS, K, N, ROOT, SEED_SHA256


CASES = ("wl7", "wl4", "wl1", "wl10", "wl2", "wl3", "wl8", "wl9", "wl7_strided_unaligned")
METRICS = (
    "launch__registers_per_thread",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)
INSTRUCTION = re.compile(
    r"^\s*/\*([0-9a-f]+)\*/\s+((?:@!?\w+\s+)?)"
    r"([A-Z][\w.]*)\s*(.*?)\s*;\s*/\* (0x[0-9a-f]+) \*/"
)
LABEL = re.compile(r"^\s*(\.L_[\w]+):")
TARGET = re.compile(r"\((\.L_[\w]+)\)")
REGISTER = re.compile(r"\bR(\d+)\b")


def cuda_tool(name):
    found = shutil.which(name)
    if found:
        return found
    candidate = Path("/usr/local/cuda/bin") / name
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError(name)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def capture(directory):
    sys.path.insert(0, str(ROOT))
    import torch
    import kernel

    device = torch.cuda.get_device_name()
    if "B200" not in device:
        raise RuntimeError(f"D0.3 requires a B200, got {device}")
    manifest = []
    tensors = []
    active = []
    native_blob = None
    native_symbols = {}
    original_load = kernel.driver.cuModuleLoadData
    original_name = kernel.nvrtc.nvrtcGetLoweredName
    original_native = kernel._native

    def keep_image(blob, symbol, route):
        sha = digest(blob)
        (directory / f"{sha}.cubin").write_bytes(blob)
        active.append((sha, symbol, route))

    def load_module(blob):
        nonlocal native_blob
        native_blob = bytes(blob)
        return original_load(blob)

    def get_name(program, expression):
        result = original_name(program, expression)
        if int(result[0]) == 0:
            native_symbols[expression.decode()] = result[1].decode()
        return result

    def launch_native(a, b, c, name, *args):
        original_native(a, b, c, name, *args)
        keep_image(native_blob, native_symbols[kernel._VARIANTS[name]], name)

    class CaptureTriton:
        def __init__(self, jit):
            self.jit = jit

        def __getitem__(self, grid):
            launch = self.jit[grid]

            def captured_launch(*args, **kwargs):
                compiled = launch(*args, **kwargs)
                if self.jit.__name__ == "_strided_gemm":
                    route = "strided"
                else:
                    route = "descriptor_store" if args[2] is not None else "persistent"
                keep_image(compiled.asm["cubin"], compiled.name, route)
                return compiled

            return captured_launch

    options = {"device": "cuda", "dtype": torch.float16}
    with ExitStack() as stack:
        for owner, name, replacement in (
            (kernel.driver, "cuModuleLoadData", load_module),
            (kernel.nvrtc, "nvrtcGetLoweredName", get_name),
            (kernel, "_native", launch_native),
            (kernel, "_tma_gemm", CaptureTriton(kernel._tma_gemm)),
            (kernel, "_strided_gemm", CaptureTriton(kernel._strided_gemm)),
        ):
            stack.enter_context(patch.object(owner, name, replacement))
        for case in CASES:
            label = case.split("_", 1)[0]
            m = CARD_ROWS[int(label[2:])]
            if case.endswith("_unaligned"):
                a = torch.zeros((m, 2 * K), **options)[:, 1::2]
                b = torch.zeros((N, 2 * K), **options)[:, 1::2]
                c = torch.empty((m, 2 * N), **options)[:, 1::2]
            else:
                a = torch.zeros((m, K), **options)
                b = torch.zeros((N, K), **options)
                c = torch.empty((m, N), **options)
            active.clear()
            kernel.run(a, b, c)
            torch.cuda.synchronize()
            if len(active) != 1:
                raise RuntimeError(f"{case}: expected one captured binary, got {active}")
            sha, symbol, route = active[0]
            manifest.append(dict(case=case, m=m, sha=sha, symbol=symbol, route=route))
            tensors.append((a, b, c))

    (directory / "launches.json").write_text(json.dumps(manifest))
    print(f"capture_device={device} capability={torch.cuda.get_device_capability()} "
          f"driver_job={os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', 'see-driver-log'))}",
          flush=True)
    torch.cuda.profiler.start()
    try:
        for a, b, c in tensors:
            kernel.run(a, b, c)
            torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


@dataclass
class Instruction:
    pc: int
    pred: str
    op: str
    operands: str
    encoding: str
    cells: tuple

    @property
    def family(self):
        return self.op.split(".", 1)[0]

    def line(self):
        return f"{self.pc:04x}:{self.pred}{self.op} {self.operands}"


def read_sass(sass, symbol):
    marker = re.search(r"^\s*\.section\s+\.text\." + re.escape(symbol) + r",.*$", sass, re.M)
    if not marker:
        raise ValueError(f"symbol absent from disassembly: {symbol}")
    section = re.split(r"^//--------------------- ", sass[marker.end():], maxsplit=1, flags=re.M)[0]
    lines = section.splitlines()
    instructions, labels, pending = [], {}, []
    for i, line in enumerate(lines):
        if label := LABEL.match(line):
            pending.append(label[1])
        if not (match := INSTRUCTION.match(line)):
            continue
        pc, pred, op, args, lo = match.groups()
        hi, table = lines[i + 1].split("//", 1)
        encoding = lo + "/" + re.search(r"0x[0-9a-f]+", hi)[0]
        cells = tuple(table.split("|")[1:5])
        if len(cells) != 4:
            raise ValueError(f"live-range columns missing at {pc}")
        for label in pending:
            labels[label] = len(instructions)
        pending.clear()
        instructions.append(Instruction(int(pc, 16), pred, op, args, encoding, cells))
    if not instructions:
        raise ValueError(f"no instructions with register ranges: {symbol}")
    return instructions, labels


def occupied(cell, symbols):
    header = re.match(r"\s*(\d+) ", cell)
    if not header:
        if cell.strip():
            raise ValueError(f"unrecognized live-range column: {cell!r}")
        return set()
    registers = {i for i, marker in enumerate(cell[header.end():]) if marker in symbols}
    if symbols == ":v^x" and int(header[1]) != len(registers):
        raise ValueError(f"register count and live-range columns disagree: {cell!r}")
    return registers


def update_accumulators(ins, old):
    gpr = ins.cells[0]
    writes = occupied(gpr, "^x")
    new = old - writes
    if ins.family == "HMMA":
        dest = REGISTER.search(ins.operands)
        if dest is None:
            raise ValueError(f"HMMA lacks a register destination: {ins.line()}")
        base = int(dest[1])
        new |= writes & set(range(base, base + 4))
    elif ins.family in {"FADD", "FADD2", "LDTM"}:
        # All scalar FP32 sums in the clustered routes are reductions.
        # LDTM is the FP32 result readback in the tiled routes.
        new |= writes
    elif ins.op == "MOV":
        args = ins.operands.split(",")
        source = REGISTER.search(args[1]) if len(args) == 2 else None
        if source and int(source[1]) in old:
            new |= writes
    if ins.pred:
        # Keep only values that are accumulators on both outcomes of predication.
        new &= old
    return new


def accumulator_sets(instructions, labels):
    incoming = [None] * len(instructions)
    outgoing = [None] * len(instructions)
    incoming[0] = set()
    work = deque([0])
    edges = []
    for i, ins in enumerate(instructions):
        successors = []
        falls_through = ins.family not in {"BRA", "EXIT", "RET"} or bool(ins.pred)
        if ins.family == "BRA":
            target = TARGET.search(ins.operands)
            if not target or target[1] not in labels:
                raise ValueError(f"unresolved branch: {ins.line()}")
            successors.append(labels[target[1]])
            falls_through |= ins.op.startswith("BRA.U") and "," in ins.operands
            edges.append((i, successors[0]))
        if falls_through and i + 1 < len(instructions):
            successors.append(i + 1)
        outgoing[i] = successors

    after = [None] * len(instructions)
    while work:
        i = work.popleft()
        value = update_accumulators(instructions[i], incoming[i])
        if after[i] == value:
            continue
        after[i] = value
        for successor in outgoing[i]:
            prev = incoming[successor]
            merged = value if prev is None else prev & value
            if merged != prev:
                incoming[successor] = merged
                work.append(successor)
    return incoming, after, edges


def explain_segment(name, pairs, sections):
    if not pairs:
        raise ValueError(f"empty segment: {name}")
    peaks = []
    for i, ins in pairs:
        before, after = sections[0][i], sections[1][i]
        if before is None:
            continue
        gpr, pred, ugpr, upred = ins.cells
        full = occupied(gpr, ":v^x")
        uniform = len(occupied(ugpr, ":v^x"))
        predicates = len(occupied(pred, ":v^x")) + len(occupied(upred, ":v^x"))
        # The read and write operands can overlap in the instruction's allocated
        # live set. Subtract only words known to be accumulators on every path.
        old = occupied(gpr, ":vx")
        new = occupied(gpr, ":^x")
        acc = (full - ((old - before) | (new - after)))
        peaks.append((len(full - acc), len(full), uniform, predicates, i, full, acc))
    if not peaks:
        raise ValueError(f"unreachable segment: {name}")
    working, total, ugpr, predicates, index, full, acc = max(peaks, key=lambda row: row[:5])
    peak = next(ins for i, ins in pairs if i == index)
    print(f"segment={name} span={pairs[0][1].pc:04x}..{pairs[-1][1].pc:04x} "
          f"gpr_working_peak={working} gpr_total_at_peak={total} "
          f"ugpr_at_peak={ugpr} predicates_at_peak={predicates} "
          f"ugpr_segment_peak={max(row[2] for row in peaks)} "
          f"predicate_segment_peak={max(row[3] for row in peaks)} "
          f"acc_gpr={sorted(acc)} working_gpr={sorted(full - acc)} "
          f"peak={peak.line()} encoding={peak.encoding}")

    def kind(ins):
        op = ins.op
        if op.startswith(("SYNCS.", "UCGABAR_", "UTMA", "UTCBAR", "DEPBAR", "BAR.",
                          "MEMBAR.", "FENCE.", "LDGDEPBAR")):
            return op
        if ins.family in {"HMMA", "UTCHMMA", "LDG", "LDGSTS", "LDSM", "LDS", "STS",
                          "STAS", "STSM", "LDTM", "STG", "FADD", "FADD2", "F2FP"}:
            return ins.family
        return None

    events = {}
    for _, ins in pairs:
        if label := kind(ins):
            events.setdefault(label, []).append(ins)
    print("  event_counts " + " ".join(f"{k}={len(v)}" for k, v in events.items()))
    samples = []
    for op, items in events.items():
        if op.startswith(("SYNCS.", "UCGABAR_", "UTMA", "UTCBAR", "DEPBAR", "BAR.",
                          "MEMBAR.", "FENCE.", "LDGDEPBAR")):
            samples.extend(items)
        else:
            samples.extend(items if len(items) <= 4 else (items[0], items[1], items[-1]))
    for ins in sorted(samples, key=lambda ins: ins.pc):
        print(f"  {ins.line()} encoding={ins.encoding}")
    return f"{name}={working}@{peak.pc:04x}"


def segment_ranges(sequence, route, edges):
    def positions(*prefixes):
        return [i for i, ins in enumerate(sequence) if ins.op.startswith(prefixes)]

    dot = positions("HMMA.", "UTCHMMA")
    packs = positions("F2FP.", "F2F.")
    if route.startswith("mma_"):
        st = [i for i, ins in enumerate(sequence) if ins.family == "STS"]
        ar = positions("UCGABAR_ARV")
        cw = positions("UCGABAR_WAIT")
        phase = positions("SYNCS.PHASECHK")
        store = positions("STG.")
        if not (dot and st and ar and cw and phase and packs and store
                and positions("STAS.") and positions("BAR.")):
            raise ValueError("incomplete cluster schedule")
        print(f"  cluster_arrival={sequence[ar[0]].pc:04x} "
              f"mma_sites_after_arrival={sum(i > ar[0] for i in dot)} "
              f"partial_stores_before_arrival={sum(i < ar[0] for i in st)} "
              f"partial_stores_between_arrive_and_wait={sum(ar[0] < i < cw[0] for i in st)} "
              f"exchange={'peer_only_retains_owner_sum' if route.startswith('mma_32_16') else 'all_ranks_send'}")
        return (
            ("operand_feed_and_warp_mma", 0, max(ar[0], dot[-1])),
            ("partial_deposit_and_rendezvous", st[0], cw[0]),
            ("exchange_local_reduce_and_send", cw[0] + 1, phase[0] - 1),
            ("exchange_receive_and_owner_reduce", phase[0], packs[0] - 1),
            ("writeback", packs[0], store[-1]),
        )

    if not (dot and packs):
        raise ValueError("incomplete tiled schedule")
    loop = [(i, j) for i, j in edges if j <= dot[0] <= i and i < packs[0]]
    if not loop:
        loop = [(i, j) for i, j in edges if j <= dot[-1] <= i and i < packs[0]]
    if not loop:
        raise ValueError("reduction backedge absent")
    end, start = max(loop, key=lambda edge: edge[0] - edge[1])
    if route == "strided":
        if not (positions("LDG.") and positions("LDSM.") and positions("BAR.") and positions("STG.")):
            raise ValueError("incomplete strided supply or writeback")
        prologue_end = min(dot[0] - 1, positions("LDSM.")[0])
    else:
        required = ("UTMALDG", "UTCBAR", "SYNCS.PHASECHK", "LDTM",
                    "UTMASTG" if route == "descriptor_store" else "STG.")
        if not all(positions(op) for op in required):
            raise ValueError("incomplete descriptor supply, dot wait or writeback")
        prologue_end = dot[0] - 1
    exit_index = next(i for i, ins in enumerate(sequence)
                      if i > packs[-1] and ins.family == "EXIT" and not ins.pred)
    print(f"  reduction_backedge={sequence[end].pc:04x}->{sequence[start].pc:04x}")
    return (
        ("prologue_and_first_tile_ready", 0, prologue_end),
        ("steady_reduction", min(start, prologue_end + 1), end),
        ("drain_and_writeback", end + 1, exit_index),
    )


def read_ncu(path):
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith('"ID","'))
    rows = {}
    for row in csv.DictReader(lines[start:]):
        if row.get("Metric Name") in METRICS:
            raise ValueError("expected NCU raw CSV with one row per launch")
        if not row.get("ID", "").isdigit():
            continue
        def number(metric):
            return int(float(row[metric].replace(",", "")))
        index = int(row["ID"])
        rows[index] = (row["Kernel Name"], tuple(number(metric) for metric in METRICS))
    return [rows[index] for index in sorted(rows)]


def report_case(case, metrics, directory, disassemblies):
    sha, symbol, route = (case[key] for key in ("sha", "symbol", "route"))
    if metrics[0] != symbol:
        raise ValueError(f"{case['case']}: NCU logged {metrics[0]}, warm cubin entry was {symbol}")
    image = directory / f"{sha}.cubin"
    if digest(image.read_bytes()) != sha:
        raise ValueError("captured cubin digest mismatch")
    if sha not in disassemblies:
        sass = subprocess.check_output(
            [cuda_tool("nvdisasm"), "-c", "-lrm", "narrow", "-hex", str(image)], text=True
        )
        usage = subprocess.check_output([cuda_tool("cuobjdump"), "-res-usage", str(image)], text=True)
        disassemblies[sha] = (sass, usage)
    sass, usage = disassemblies[sha]
    alloc = re.search(r"Function\s+" + re.escape(symbol) + r":\s*([^\n]+)", usage)
    if not alloc:
        raise ValueError(f"allocation metadata missing for {symbol}")
    registers, spill_load, spill_store = metrics[1]
    if f"REG:{registers} " not in alloc[1] + " ":
        raise ValueError(f"NCU and cubin register allocations differ for {symbol}")
    print(f"workload={case['case']} M={case['m']} route={route} cubin_sha256={sha} symbol={symbol}")
    print(f"  seed_and_gate allocation={alloc[1].strip()} "
          f"ncu_spill_load_sectors={spill_load} ncu_spill_store_sectors={spill_store}")
    instructions, labels = read_sass(sass, symbol)
    before, after, edges = accumulator_sets(instructions, labels)
    ranges = segment_ranges(instructions, route, edges)
    end_of_main = ranges[-1][2]
    edge_targets = dict(edges)
    peaks = []
    for name, first, last in ranges:
        indexes = set(range(first, last + 1))
        # TMA try-wait slow paths are emitted after the main exit. Attribute
        # each to the segment that branches to it, up to its return to main.
        if not route.startswith("mma_"):
            for source, target in edges:
                if source not in indexes or target <= end_of_main:
                    continue
                for index in range(target, len(instructions)):
                    indexes.add(index)
                    if edge_targets.get(index, len(instructions)) <= end_of_main:
                        break
        pairs = [(i, instructions[i]) for i in sorted(indexes)]
        peaks.append(explain_segment(name, pairs, (before, after)))
    for i, j in edges:
        if j <= i and before[i] is not None:
            branch = instructions[i]
            print(f"  backedge {branch.line()} -> {instructions[j].pc:04x} encoding={branch.encoding}")
            if route == "persistent" and ranges[-1][1] <= i <= end_of_main:
                for nearby in instructions[max(j, i - 5):i]:
                    print(f"    tile_boundary {nearby.line()} encoding={nearby.encoding}")
    return (f"{case['case']} route={route} sha256={sha} regs={registers} "
            f"spill_ld={spill_load} spill_st={spill_store} " + " ".join(peaks))


def main():
    if digest((ROOT / "kernel.py").read_bytes()) != SEED_SHA256:
        raise RuntimeError("candidate tree does not contain the exact seed source")
    print(f"gate_and_seed_source_sha256={SEED_SHA256}", flush=True)
    with TemporaryDirectory(prefix=".m0-segments-", dir=ROOT) as scratch:
        directory = Path(scratch)
        report = directory / "ncu.csv"
        env = dict(os.environ, TRITON_CACHE_DIR=str(directory / "triton"),
                   PYTHONDONTWRITEBYTECODE="1")
        command = [
            cuda_tool("ncu"), "--profile-from-start", "off", "--metrics", ",".join(METRICS),
            "--csv", "--page", "raw", "--print-kernel-base", "mangled",
            "--log-file", str(report), sys.executable, str(Path(__file__).resolve()),
            "--capture", str(directory),
        ]
        result = subprocess.run(command, cwd=ROOT, env=env, check=False)
        if result.returncode:
            if report.exists():
                print(report.read_text()[-4000:], flush=True)
            result.check_returncode()
        launches = json.loads((directory / "launches.json").read_text())
        metrics = read_ncu(report)
        if len(launches) != len(CASES) or len(metrics) != len(CASES):
            raise RuntimeError(f"expected {len(CASES)} profiled launches, received {len(metrics)}")
        print("Live sets use nvdisasm occupied scalar GPRs and definite accumulator "
              "provenance across branches. UGPRs and predicates are shown separately.")
        disassemblies = {}
        summary = [
            report_case(case, values, directory, disassemblies)
            for case, values in zip(launches, metrics, strict=True)
        ]
        for row in summary:
            print(f"seed_gate_segment_caps {row}")
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--capture":
        capture(Path(sys.argv[2]))
    else:
        try:
            main()
        except subprocess.CalledProcessError:
            raise
        except Exception as error:
            print(f"segment_probe_error={type(error).__name__}: {error}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
            raise
