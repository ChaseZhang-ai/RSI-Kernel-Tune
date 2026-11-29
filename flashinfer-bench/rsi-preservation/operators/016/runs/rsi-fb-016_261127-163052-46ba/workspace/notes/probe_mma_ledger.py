"""Synchronize each card launch and audit its MMA operands on both targets."""

import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
ROUTES = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
EXPECTED = {
    "_one_key": ("wl1", "wl7", "wl11"),
    "_tiny": ("wl0", "wl6", "wl10"),
    "_single_sequence": ("wl2", "wl8", "wl9", "wl12", "wl13"),
    "_packed": ("wl3",),
    "_gluon_long": ("wl4", "wl5", "wl14"),
}
SOURCE_LINES = (ROOT / "kernel.py").read_text().splitlines()
VALUE = r"%[\w]+(?:#\d+)?"
SASS_OP = re.compile(r"\s*/\*([a-f0-9]+)\*/\s+(?:@!?\w+\s+)?([A-Z][\w.]*)\s+([^;]+);")
SASS_LINE = re.compile(r'\s*//## File "([^"]+)", line (\d+)')


def require(condition, failure):
    if not condition:
        raise RuntimeError(failure)


def source_line(fragment, start=1):
    return next(i for i, text in enumerate(SOURCE_LINES, 1) if i >= start and fragment in text)


def on_line(fragment, relative=0, start=1):
    return {source_line(fragment, start) + relative}


def sass_ops(sass):
    line_number = 0
    for line in sass.splitlines():
        location = SASS_LINE.match(line)
        if location:
            line_number = int(location[2]) if Path(location[1]).name == "kernel.py" else 0
        instruction = SASS_OP.match(line)
        if instruction:
            pc, opcode, operands = instruction.groups()
            yield line_number, pc, opcode, tuple(x.strip() for x in operands.split(","))


def definitions(ir):
    return dict(re.findall(rf"^\s*({VALUE}) = (.*)$", ir, re.M))


def base_buffer(value, defs, aliases):
    while value in defs and defs[value].startswith("ttg.memdesc_"):
        value = re.findall(VALUE, defs[value])[0]
    return aliases.get(value, value)


def is_probability(value, defs):
    definition = defs[value]
    if definition.startswith("ttg.convert_layout"):
        definition = defs[re.findall(VALUE, definition)[0]]
    return (definition.startswith("arith.truncf") and "xbf16" in definition
            and defs[re.findall(VALUE, definition)[0]].startswith("math.exp2"))


class Ledger:
    def __init__(self, sass, ir):
        self.ops = tuple(sass_ops(sass))
        self.ir = ir
        self.defs = definitions(ir)

    def ops_at(self, opcode, lines):
        return [op for op in self.ops if op[0] in lines and re.fullmatch(opcode, op[2])]

    def exchange(self, name, writers, readers):
        require(writers and readers, f"{name} is missing a write or read instruction")
        evidence = [f"{len(ops)}x {ops[0][2]}@0x{ops[0][1]} {' '.join(ops[0][3])}"
                    for ops in (writers, readers)]
        print(f"  {name} | {' -> '.join(evidence)}", flush=True)

    def hmma(self, packed):
        dot_rows = re.findall(rf"^\s*({VALUE}) = tt\.dot ({VALUE}), ({VALUE}), ({VALUE}), (.*)$",
                              self.ir, re.M)
        require(len(dot_rows) == 2, "expected QK and PV register dots")
        qk, pv = dot_rows
        for dot in (qk, pv):
            require("xf32, #mma" in dot[-1], "dot lost its FP32 MMA accumulator")
        for operand, index in ((qk[1], 0), (pv[1], 0), (pv[2], 1)):
            load = self.defs[operand]
            require(load.startswith("ttg.local_load") and f"opIdx = {index}" in load,
                    f"{operand} does not load the expected MMA fragment")
            buffer = re.findall(VALUE, load)[0]
            require(self.defs[buffer].startswith("ttg.local_alloc"), f"{buffer} lost its shared writer")
        prob_buffer = re.findall(VALUE, self.defs[pv[1]])[0]
        probs = re.findall(VALUE, self.defs[prob_buffer])[0]
        require(is_probability(probs, self.defs) and "xbf16, #mma" in self.defs[probs],
                "PV A is not formed from a BF16 conversion of the softmax tile in QK layout")
        keys = self.defs[qk[2]]
        require(keys.startswith("tt.trans") and "opIdx = 1" in keys
                and self.defs[re.findall(VALUE, keys)[0]].startswith("ttg.convert_layout"),
                "QK B is missing the K layout conversion")
        if packed:
            require(self.defs[pv[3]].startswith("arith.mulf")
                    and re.search(rf"scf\.yield [^\n]*{pv[0]} :", self.ir),
                    "PV C does not rescale and carry the FP32 register accumulator")

        qk_site = on_line("score = tl.dot(Q" if packed else "x = tl.dot(q")
        pv_site = on_line("a = tl.dot(p" if packed else "out = tl.dot(p")
        q_site = (on_line("active_row[:, None] & (limit") if packed
                  else on_line("row[:, None] < NQ, 0)"))
        v_site = (on_line("v = tl.load(V + kth", relative=1) if packed
                  else on_line("v = tl.load(V + col", relative=1))
        out_site = on_line("out, active_row[:, None])" if packed else "out, row[:, None] < NQ)")
        matrix_load = r"LDSM\.16\.M88\.4"
        matrix_store = r"STSM\.16\.M88\.4"
        hmma = r"HMMA\.\w+\.F32\.BF16"
        for name, site, opcode, dot_site, reg_index in (
            ("Q to QK A", q_site, matrix_load, qk_site, 1),
            ("K to QK B", qk_site, matrix_load, qk_site, 2),
            ("V to PV B", v_site, r"LDSM\.16\.MT88\.4", pv_site, 2),
            ("P to PV A", pv_site, matrix_load, pv_site, 1),
        ):
            loads = self.ops_at(opcode, site)
            mma_sources = {op[3][reg_index].split(".")[0] for op in self.ops_at(hmma, dot_site)}
            feeding = [op for op in loads if op[3][0] in mma_sources]
            stores = self.ops_at(matrix_store if name.startswith("P") else r"STS\.128", site)
            self.exchange(name, stores, feeding)

        score_end = int(self.ops_at(hmma, qk_site)[-1][1], 16)
        prob_start = int(self.ops_at(matrix_store, pv_site)[0][1], 16)
        reductions = [op for op in self.ops if score_end < int(op[1], 16) < prob_start]
        self.exchange("row reductions", [op for op in reductions if op[2] == "STS"],
                      [op for op in reductions if op[2] == "LDS"])
        self.exchange("output reorder", self.ops_at(matrix_store, out_site), self.ops_at(r"LDS\.128", out_site))
        if packed:
            print(f"  PV C | {pv[3]} FP32 register rescale -> {pv[0]} -> loop yield", flush=True)

    def tcgen(self, descriptor):
        softmax_ir = self.ir.split("partition0(", 1)[0] if descriptor else self.ir
        softmax_defs = definitions(softmax_ir)
        stores = re.findall(rf"ttng\.tmem_store ({VALUE}), ({VALUE}),", softmax_ir)
        loads = re.findall(rf"({VALUE}) = ttng\.tmem_load ({VALUE})", softmax_ir)
        aliases = {}
        matrix_ir = self.ir
        if descriptor:
            captures = re.search(r"ttg\.warp_specialize\(([^)]*)\)", self.ir)[1].split(", ")
            partitions = re.findall(r"^\s*partition[01]\(([^\n]*)\) num_warps[^\n]*\n(.*?)^\s*ttg.warp_return",
                                    self.ir, re.M | re.S)
            (loader_args, loader_ir), (matrix_args, matrix_ir) = partitions
            writer_aliases = dict(zip(re.findall(rf"({VALUE}):", loader_args), captures, strict=True))
            aliases = dict(zip(re.findall(rf"({VALUE}):", matrix_args), captures, strict=True))
            loader_defs = definitions(loader_ir)
            copies = re.findall(rf"ttng\.async_tma_copy_global_to_local ({VALUE})\[[^\]]+\] ({VALUE}),", loader_ir)
            staged = {writer_aliases[src]: {base_buffer(dst, loader_defs, writer_aliases)} for src, dst in copies}
        else:
            staged = {"%Q": set(), "%K": set(), "%V": set()}
            copies = re.findall(rf"ttg\.async_copy_global_to_local ({VALUE}), ({VALUE})", self.ir)
            for pointer, dst in copies:
                operand = "%K" if pointer.startswith("%k_") else "%V" if pointer.startswith("%v_") else None
                require(operand is not None, f"unresolved asynchronous shared writer {pointer}")
                staged[operand].add(base_buffer(dst, self.defs, aliases))
            staged["%Q"] = {k for k, v in self.defs.items() if k.startswith("%q_") and v.startswith("ttg.local_alloc")}

        matrix_defs = definitions(matrix_ir)
        dots = re.findall(rf"ttng\.tc_gen5_mma ({VALUE}), ({VALUE}), ({VALUE})(?:\[\])?, ({VALUE}),", matrix_ir)
        load_buffers = {buf for _, buf in loads}
        qks, pvs = [], []
        for a_arg, b, c_arg, use_acc in dots:
            a, c = (aliases.get(arg, arg) for arg in (a_arg, c_arg))
            b_tile = base_buffer(b, matrix_defs, aliases)
            require(c in load_buffers and "xf32" in softmax_defs[c], f"no FP32 read for MMA output {c}")
            if softmax_defs.get(a, "").startswith("ttng.tmem_alloc"):
                require(a != c and "xbf16" in softmax_defs[a], f"PV A {a} is not the BF16 probability tile")
                require(any(buf == a and is_probability(value, softmax_defs) for value, buf in stores),
                        f"no probability writer for {a}")
                require(use_acc != "%false", f"PV cannot recur through C {c}")
                c_values = {value for value, buf in loads if buf == c}
                require(any(buf == c and softmax_defs[value].startswith("arith.mulf")
                            and c_values.intersection(re.findall(VALUE, softmax_defs[value]))
                            for value, buf in stores), f"no FP32 read, rescale and write chain for {c}")
                require(b_tile in staged["%V"], f"no V writer for PV B {b}")
                pvs.append((a, b_tile, c))
            else:
                a_tile = base_buffer(a_arg, matrix_defs, aliases)
                require(a_tile in staged["%Q"] and b_tile in staged["%K"] and use_acc == "%false",
                        f"missing shared Q or K writer or score overwrite for {(a, b, c)}")
                qks.append((a_tile, b_tile, c))
        require(qks and len(pvs) >= 2, "missing QK or one of the PV consumer paths")
        if not descriptor:
            require(len({a for a, _, _ in pvs}) >= 2, "packed full and masked PV do not have separate IR sites")
        print(f"  IR QK (A, B, score) {qks} | PV (P, B, C) {pvs}", flush=True)

        if descriptor:
            qk_site = on_line("tcgen05_mma(qbuf.reshape")
            pv_sites = [on_line("use_acc=prev > 0"), on_line("use_acc=last > 0")]
            p_site = on_line("probs.store(")
            score_site = on_line("scores.load(")
            c_store_site = on_line("accum.store(")
            c_load_site = on_line("a = accum.load(")
        else:
            qk_site = on_line("score = tl.dot(Q")
            pv_sites = [on_line("a = tl.dot(p")]
            score_site = qk_site
            p_site = c_store_site = c_load_site = pv_sites[0]

        qk_ops = self.ops_at("UTCHMMA", qk_site)
        require(qk_ops and all(op[3][0].startswith("gdesc[") and op[3][1].startswith("gdesc[")
                              for op in qk_ops), "QK lost its shared descriptors")
        self.exchange("QK score to softmax", qk_ops, self.ops_at(r"LDTM\..*", score_site))
        pv_ops = []
        for site in pv_sites:
            consumers = self.ops_at("UTCHMMA", site)
            require(consumers and all(op[3][0].startswith("tmem[") and op[3][1].startswith("gdesc[")
                                     and op[3][2].startswith("tmem[") and op[3][0] != op[3][2]
                                     for op in consumers), "PV A is not TMEM or was mistaken for C")
            pv_ops.extend(consumers)
            print(f"  PV consumer at kernel.py:{min(site)} | {len(consumers)} operations, "
                  f"first at 0x{consumers[0][1]} {' '.join(consumers[0][3])}", flush=True)

        p_writes = self.ops_at(r"STTM\..*", p_site)
        c_writes = self.ops_at(r"STTM\..*", c_store_site)
        c_reads = self.ops_at(r"LDTM\..*", c_load_site)
        if not descriptor:
            c_load_opcodes = {op[2].replace("LDTM", "STTM", 1) for op in c_reads}
            p_writes = [op for op in p_writes if op[2] not in c_load_opcodes]
            c_writes = [op for op in c_writes if op[2] in c_load_opcodes and op[3][-1] != "RZ"]
        self.exchange("P to PV A", p_writes, pv_ops)
        self.exchange("PV C rescale", c_writes, c_reads)

        if descriptor:
            for operand, atom, readers in (("Q", r"UTMALDG\.4D", qk_ops),
                                           ("K", r"UTMALDG\.3D", qk_ops),
                                           ("V", r"UTMALDG\.3D", pv_ops)):
                self.exchange(f"{operand} TMA staging", self.ops_at(atom, on_line(
                    f"tma.async_copy_global_to_shared({operand},")), readers)
            score_read = int(self.ops_at(r"LDTM\..*", score_site)[-1][1], 16)
            c_read = int(c_reads[0][1], 16)
            rescale = [op for op in self.ops if score_read < int(op[1], 16) < c_read]
            self.exchange("rescale predicate", [op for op in rescale if op[2] == "STS"],
                          [op for op in rescale if op[2] == "LDS"])
        else:
            q_site = on_line("active_row[:, None] & (limit")
            self.exchange("Q to QK A", self.ops_at(r"STS\.128", q_site), qk_ops)
            for operand, readers in (("K", qk_ops), ("V", pv_ops)):
                load = f"{operand.lower()} = tl.load({operand} + kth"
                for kind, site in (("masked", on_line(load, relative=1)),
                                   ("full", on_line(load, start=source_line("    else:", source_line(load))))):
                    self.exchange(f"{operand} {kind} staging", self.ops_at(r"LDGSTS\..*", site), readers)
            out_site = on_line("out, active_row[:, None])")
            self.exchange("output reorder", self.ops_at(r"STS\.128", out_site),
                          self.ops_at(r"LDSM\.16\.M88\.4", out_site))
            lse_site = on_line("tl.store(L + row * S[12] + head * S[13], m + tl.log2(z), active_row)")
            lse_writes = self.ops_at(r"STSM\.16\.M88", lse_site)
            lse_reads = self.ops_at(r"LDSM\.16\.M88", lse_site)
            if lse_writes or lse_reads:
                self.exchange("LSE reorder", lse_writes, lse_reads)


class Capture:
    def __init__(self, route, jit, records):
        self.route = route
        self.jit = jit
        self.records = records

    def __getitem__(self, grid):
        def launch(*args, **options):
            print(f"  launching {self.route} grid={grid} options={options}", flush=True)
            if self.route == "_gluon_long":
                print(f"  TMA shapes={[arg.shape for arg in args[:3]]} "
                      f"strides={[arg.strides for arg in args[:3]]} tiles={[arg.block_shape for arg in args[:3]]} "
                      f"base mod 16={[arg.base.data_ptr() % 16 for arg in args[:3]]}", flush=True)
            compiled = self.jit[grid](*args, **options)
            self.records.append((self.route, grid, options, compiled))

        return launch


def audit_binary(label, route, compiled, cubin_path):
    cubin = compiled.asm["cubin"]
    cubin_path.write_bytes(cubin)
    sass = subprocess.check_output(["nvdisasm", "-gi", str(cubin_path)], text=True, timeout=15)
    usage = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True, timeout=15)
    regs, static_shared = (int(re.search(rf"\b{key}:(\d+)", usage)[1]) for key in ("REG", "SHARED"))
    meta = compiled.metadata
    tmem = meta.tmem_size or 0
    tmem_alloc = [int(n) for n in re.findall(r"tcgen05\.alloc\.[^;]*,\s*(\d+);", compiled.asm["ptx"])]
    require(tmem_alloc == ([tmem] if tmem else []), f"TMEM allocation mismatch {tmem_alloc} and {tmem}")
    shared = meta.shared + static_shared
    threads = meta.num_warps * 32
    resident = min(32, 2048 // threads, 64 // meta.num_warps)
    if regs:
        resident = min(resident, 65536 // (math.ceil(regs / 8) * 8 * threads))
    if shared:
        resident = min(resident, (228 * 1024) // (math.ceil(shared / 256) * 256))
    if tmem:
        resident = min(resident, 512 // tmem)
    print(f"{label} {route} arch={meta.target.arch} cubin_sha256={hashlib.sha256(cubin).hexdigest()} "
          f"dynamic_smem={meta.shared} static_smem={static_shared} regs={regs} threads={threads} "
          f"tmem_cols={tmem} cluster_ctas={meta.num_ctas} resident_cta_bound={resident}", flush=True)
    require(static_shared <= 48 * 1024 and shared <= 227 * 1024 and regs <= 255
            and threads <= 1024 and tmem <= 512 and meta.num_ctas <= 8 and resident >= 1,
            "compiled kernel exceeds the B200 launch envelope")

    ledger = Ledger(sass, compiled.asm["ttgir"])
    if route in ("_tiny", "_one_key"):
        require(not any(re.search("MMA", op[2]) for op in ledger.ops), "reduction route contains MMA")
        print("  scalar reduction route has no MMA exchange", flush=True)
    elif route == "_single_sequence" or (route == "_packed" and tmem == 0):
        ledger.hmma(route == "_packed")
    else:
        ledger.tcgen(route == "_gluon_long")


def run_probe(scratch):
    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    import torch
    import triton
    from triton.backends.compiler import GPUTarget

    import kernel
    from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views

    cases = {p["_wl_name"]: p for p in workload_views(load_problem())}
    expected = {name: route for route, names in EXPECTED.items() for name in names}
    require(cases.keys() == expected.keys(), "probe coverage differs from the frozen card")
    records = []
    for route in ROUTES:
        setattr(kernel, route, Capture(route, getattr(kernel, route), records))

    print(f"source_sha256={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()} "
          f"triton={triton.__version__}", flush=True)
    order = ["wl5", "wl7"] + [name for name in cases if name not in ("wl5", "wl7")]
    launches = {}
    for name, fallback in [(name, False) for name in order] + [("wl14", True), ("wl5", True)]:
        case = cases[name]
        workload = case["workload"]
        label = f"{name}{'-strided-q' if fallback else ''} {workload['uuid']}"
        route = "_packed" if fallback else expected[name]
        print(f"case={label} axes={workload['axes']} expected_route={route}", flush=True)
        torch.manual_seed(SOL_SEED)
        args = gen_inputs(case, "cuda")
        outputs = allocate_outputs(case, "cuda")
        if fallback:
            q = args[0]
            args[0] = q.new_empty((q.shape[0], 4128))[:, :4096].view_as(q).copy_(q)
            require(not args[0].is_contiguous(), "fallback Q must be descriptor-ineligible")
        qo, ko = (indptr.tolist() for indptr in args[3:5])
        if name in ("wl5", "wl7"):
            print(f"  qo={qo} ko={ko}", flush=True)
        records.clear()
        torch.cuda.synchronize()
        kernel.run(*args, *outputs)
        torch.cuda.synchronize()
        require(len(records) == 1 and records[0][0] == route, f"unexpected dispatch for {label}")
        _, grid, options, compiled = records[0]
        nq, nk = args[0].shape[0], args[1].shape[0]
        bucket = 4096 if nq >= 4096 else 512 if nq >= 512 else 0
        if route in ("_packed", "_gluon_long"):
            configs = kernel._LONG_CONFIGS if route == "_gluon_long" else kernel._PACKED_CONFIGS
            mt = configs[bucket][0]
            tiles = sum(triton.cdiv(b - a, mt) for a, b in zip(qo, qo[1:]))
            coverage = (len(grid) == 1 and grid[0] % 4 == 0 and grid[0] // 4 >= tiles
                        if route == "_gluon_long" else len(grid) == 2 and grid[1] == 4 and grid[0] >= tiles)
            require(coverage, f"grid cannot cover {tiles} query tiles for all groups")
            max_keys = max(b - a for a, b in zip(ko, ko[1:]))
            print(f"  occupied query tiles={tiles} maximum key tiles={triton.cdiv(max_keys, configs[bucket][1])}",
                  flush=True)
        elif route == "_single_sequence":
            mt = kernel._SHORT_CONFIGS[triton.next_power_of_2(nk)][0]
            require(grid == (triton.cdiv(nq, mt), 32), "short query tiles are not covered")
        else:
            require(grid == ((32,) if route == "_one_key" else (nq, 32)), "scalar grid does not cover Q")
        print(f"  synchronized route={route} grid={grid} binary={compiled.hash}", flush=True)
        launches[compiled.hash] = (label, route, options, compiled)

    target = GPUTarget("cuda", 100, 32)
    cubin_path = scratch / "kernel.cubin"
    for label, route, options, compiled in launches.values():
        audit_binary(label, route, compiled, cubin_path)
        export = triton.compile(compiled.src, target=target, options=options)
        audit_binary(label, route, export, cubin_path)


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / "notes") as temp:
            scratch = Path(temp)
            sys.dont_write_bytecode = True
            tempfile.tempdir = temp
            os.environ["TMPDIR"] = temp
            os.environ["TRITON_CACHE_DIR"] = str(scratch / "cache")
            os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
            run_probe(scratch)
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
    else:
        print("PROBE PASS max_diff=n/a", flush=True)
