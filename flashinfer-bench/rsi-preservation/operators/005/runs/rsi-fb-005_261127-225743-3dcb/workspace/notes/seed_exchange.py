"""Audit SM100a shared-memory exchanges and smoke the delivered seed."""

import hashlib
import os
import re
import subprocess
from collections import defaultdict
from typing import NamedTuple

import seed_smoke


class Instruction(NamedTuple):
    pc: str
    opcode: str
    operands: str
    line: int


def parse_sass(sass):
    functions = defaultdict(list)
    symbol, source_line = "", 0
    for row in sass.splitlines():
        if section := re.match(r'\s*\.section\s+\.text\.([^,\s]+)', row):
            symbol, source_line = section[1], 0
        if location := re.search(r'//## File ".*kernel\.py", line (\d+)', row):
            source_line = int(location[1])
        insn = re.match(r"\s*/\*([\da-f]+)\*/\s+(?:@(!?\w+)\s+)?([A-Z][\w.]+)\s*(.*?);", row)
        if insn and insn[2] not in ("!PT", "!UPT"):
            functions[symbol].append(Instruction(insn[1], insn[3], insn[4].strip(), source_line))
    return functions


def select(instructions, *families):
    return [insn for insn in instructions if insn.opcode.split(".")[0] in families]


def at_line(instructions, snippet, indent=None):
    lines = (seed_smoke.ROOT / "kernel.py").read_text().splitlines()
    line, = (
        n for n, text in enumerate(lines, 1)
        if text.lstrip().startswith(snippet) and (indent is None or len(text) - len(text.lstrip()) == indent)
    )
    return [insn for insn in instructions if insn.line == line]


def offsets(instructions):
    result = []
    for insn in instructions:
        address = re.search(r"\[([^]]+)\]", insn.operands)[1]
        displacement = re.search(r"\+(-?0x[\da-f]+)$", address)
        result.append(int(displacement[1], 16) if displacement else 0)
    return sorted(result)


def spaced(values, count, stride):
    return len(values) == count and values == [values[0] + i * stride for i in range(count)]


def memdesc_roots(ir):
    sources = dict(re.findall(r"(%\w+) = ttg\.memdesc_(?:index|trans) (%\w+)", ir))

    def root(value):
        while value in sources:
            value = sources[value]
        return value

    return root


class ExchangeSmoke(seed_smoke.Smoke):
    def __init__(self, *args):
        super().__init__(*args)
        self.mismatches = []
        self.native_functions = {}
        self.checked_native = set()

    def report(self, buffer, side, expected, observed, matches):
        status = "match" if matches else "mismatch"
        message = (
            f"{self.label} route={self.route} buffer={buffer} side={side} {status} "
            f"expected={expected} observed={observed}"
        )
        print(message, flush=True)
        if not matches:
            self.mismatches.append(message)

    def family(self, buffer, side, instructions, expected):
        families = {insn.opcode for insn in instructions}
        evidence = ", ".join(
            f"0x{insn.pc} {insn.opcode} {insn.operands}" for insn in instructions[:4]
        )
        self.report(buffer, side, expected, f"{sorted(families)} [{evidence}]", families == {expected})

    def link(self, buffer, evidence, matches):
        self.report(buffer, "handoff", "same shared buffer", evidence, matches)

    def disassemble(self):
        sass = subprocess.check_output(["nvdisasm", "-c", "-g", str(self.path)], text=True)
        if not re.search(r"(?m)^\s*\.target\s+sm_100a\b", sass):
            raise RuntimeError("Disassembly target differs from SM100a")
        return parse_sass(sass)

    def audit_native(self, variants):
        functions = self.disassemble()
        self.native_functions = {route: functions[symbol] for route, (symbol, _) in variants.items()}
        print(f"native SM100a cubin sha256={hashlib.sha256(self.path.read_bytes()).hexdigest()}", flush=True)

    def observe(self, route, grid, threads, cluster, resources):
        if route in self.native_functions and route not in self.checked_native:
            self.stage = "SM100a native exchange audit"
            self.check_native(route, self.native_functions[route])
            self.checked_native.add(route)
        super().observe(route, grid, threads, cluster, resources)

    def check_native(self, route, instructions):
        barrier = next(i for i, insn in enumerate(instructions) if insn.opcode.startswith("BAR.SYNC"))
        writes = select(instructions[:barrier], "STS", "STSM")
        if route == "gemv_direct_2":
            reads = select(instructions[barrier:], "LDS", "LDSM")
            self.family("warp_sums", "write", writes, "STS")
            self.family("warp_sums", "read", reads, "LDS.64")
            self.link("warp_sums", f"CTA barrier, read_offsets={offsets(reads)}",
                      spaced(offsets(reads), 7, 8))
            return

        _, tm, tn, cluster, warps, order = route.split("_")
        tm, tn, cluster, warps = map(int, (tm, tn, cluster, warps))
        receive = next(i for i, insn in enumerate(instructions)
                       if insn.opcode.startswith("SYNCS.PHASECHK.TRANS64"))
        reducers = select(instructions[barrier:receive], "LDS", "LDSM")
        sends = select(instructions[barrier:receive], "STAS")
        owners = select(instructions[receive:], "LDS", "LDSM")
        self.family("warp_partials", "write", writes, "STS" if order == "swap" else "STS.64")
        self.family("warp_partials", "read", reducers, "LDS.128")
        warp_stride = tm * (tn + 8) * 4
        self.link("warp_partials", f"CTA barrier, warp_stride={warp_stride}, read_offsets={offsets(reducers)}",
                  spaced(offsets(reducers), warps, warp_stride))
        self.family("cluster_partials", "write", sends, "STAS.128")
        self.family("cluster_partials", "read", owners, "LDS.128")
        rank_stride = ((tm * tn // 4 + cluster - 1) // cluster) * 16
        remote = all(re.search(r"\[R\d+\.64\]", insn.operands) for insn in sends)
        self.link("cluster_partials",
                  f"remote_send={remote}, receive barrier, rank_stride={rank_stride}, read_offsets={offsets(owners)}",
                  bool(sends) and remote and spaced(offsets(owners), cluster, rank_stride))

    def audit_triton(self, cross):
        self.stage = "SM100a Triton exchange audit"
        instructions = self.disassemble()[cross.name]
        if cross.name == "_strided_gemm":
            self.check_strided(instructions, cross.asm["ttgir"])
        else:
            self.check_tma(instructions, cross.asm["ttgir"], self.route.endswith("store=1"))

    def check_tma(self, instructions, ir, descriptor_store):
        root = memdesc_roots(ir)
        producers = re.findall(r"ttng\.async_tma_copy_global_to_local %([ab])\[[^]]+\] (%\w+)", ir)
        consumers = re.findall(r"ttng\.tc_gen5_mma (%\w+), (%\w+),", ir)
        dot = ("acc = tl.dot(bv, tl.trans(av), acc)" if descriptor_store
               else "acc = tl.dot(av, tl.trans(bv), acc)")
        mma = select(at_line(instructions, dot, indent=16), "UTCHMMA", "HMMA")
        for arg, dst in (("a", "av"), ("b", "bv")):
            buffer = f"staged_{arg.upper()}"
            writes = select(at_line(instructions, f"{dst} = {arg}.load("), "UTMALDG", "LDGSTS", "STS", "STSM")
            self.family(buffer, "write", writes, "UTMALDG.2D")
            self.family(buffer, "read", mma, "UTCHMMA")
            written = {root(out) for src, out in producers if src == arg}
            position = int(arg == ("a" if descriptor_store else "b"))
            read = {root(operands[position]) for operands in consumers}
            self.link(buffer, f"copy_roots={sorted(written)}, mma_roots={sorted(read)}, operand={position}",
                      len(written) == 1 and written == read and bool(mma)
                      and all(insn.operands.count("gdesc[") == 2 for insn in mma))

        if descriptor_store:
            output = at_line(instructions, "c.store([row, col],")
            stores = re.findall(r"ttg\.local_store %\w+, (%\w+)", ir)
            loads = re.findall(r"ttng\.async_tma_copy_local_to_global %c\[[^]]+\] (%\w+)", ir)
            self.family("output_staging", "write", select(output, "STS", "STSM"), "STSM.16.MT88.4")
            self.family("output_staging", "read", select(output, "UTMASTG"), "UTMASTG.2D")
            self.link("output_staging", f"store={stores}, TMA_source={loads}", bool(stores) and stores == loads)
        else:
            output = at_line(instructions, "tl.store(C + rows[:, None] * 256")
            self.check_output(output, ir, "STS.128", "LDSM.16.M88.4")

    def check_output(self, instructions, ir, write, read):
        self.family("output_layout_scratch", "write", select(instructions, "STS", "STSM"), write)
        self.family("output_layout_scratch", "read", select(instructions, "LDS", "LDSM"), read)
        converted = set(re.findall(r"(%\w+) = ttg\.convert_layout %\w+ : tensor<[^>]*xf16,", ir))
        stores = set(re.findall(r"tt\.store %\w+, (%\w+),", ir))
        self.link("output_layout_scratch", f"converted_store_values={sorted(stores & converted)}",
                  bool(stores & converted) and bool(select(instructions, "STG")))

    def check_strided(self, instructions, ir):
        a = at_line(instructions, "av = tl.load(")
        b_write = at_line(instructions, "bv = tl.load(")
        b_read = at_line(instructions, "acc = tl.dot(av, tl.trans(bv), acc)", indent=8)
        self.family("staged_A", "write", select(a, "STS", "STSM"), "STS.U16")
        self.family("staged_A", "read", select(a, "LDS", "LDSM"), "LDSM.16.MT88.4")
        self.family("staged_B", "write", select(b_write, "LDGSTS", "STS"), "LDGSTS.E.BYPASS.128")
        # The async B staging layout uses the non-transposing matrix load.
        self.family("staged_B", "read", select(b_read, "LDS", "LDSM"), "LDSM.16.M88.4")
        root = memdesc_roots(ir)
        dot_a, dot_b = re.search(r"tt\.dot (%\w+), (%\w+),", ir).groups()
        a_load = re.search(rf"{dot_a} = ttg\.local_load (%\w+)", ir)[1]
        a_source = re.search(rf"{a_load} = ttg\.local_alloc (%\w+)", ir)[1]
        self.link("staged_A", f"global_value={a_source}, alloc={a_load}, MMA_value={dot_a}",
                  bool(re.search(rf"{a_source} = tt\.load ", ir)))
        b_raw = re.search(rf"{dot_b} = tt\.trans (%\w+)", ir)[1]
        b_load = re.search(rf"{b_raw} = ttg\.local_load (%\w+)", ir)[1]
        b_writes = {root(out) for out in re.findall(r"ttg\.async_copy_global_to_local %\w+, (%\w+)", ir)}
        self.link("staged_B", f"async_copy_roots={sorted(b_writes)}, MMA_read_root={root(b_load)}",
                  b_writes == {root(b_load)} and bool(select(b_read, "HMMA")))
        self.check_output(at_line(instructions, "tl.store(C + rows[:, None] * CM"), ir,
                          "STSM.16.M88.4", "LDS.128")


if __name__ == "__main__":
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    print("B200 submission 107674: SOL 0.629660, 16/17, wl6 runtime error. "
          "Auditing delivered seed 106581 (SOL 0.669531, 17/17).", flush=True)
    try:
        smoke = seed_smoke.main(ExchangeSmoke, ("wl6", "wl5", "wl4", "wl13", "wl16", "wl3"))
    except Exception as error:
        print(f"{type(error).__name__}: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    if smoke.mismatches:
        print(f"First exchange mismatch: {smoke.mismatches[0]}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise SystemExit(1)
    print("PROBE PASS max_diff=n/a", flush=True)
