"""Capture and audit the SASS of the exact cubins used by the M0 seed."""

from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

import m0_seed_smoke as smoke

kernel, driver, torch = smoke.kernel, smoke.driver, smoke.torch
ACC = "accumulator"
OTHER = "address/control/other"
PARTIAL = "partial"
HIDDEN = "retained hidden"
STAT_ONLY = "statistic-only hidden"
WEIGHT = "weight"
SCALE = "mean/scale"
FP32 = "epilogue FP32"
BF16 = "output BF16"


@dataclass(frozen=True)
class Image:
    symbol: str
    cubin: bytes
    regs: int
    local: int


def capture():
    """Pair the smoke's synchronized dispatches with the objects actually launched."""
    images = []
    modules = {}
    functions = {}
    load = driver.cuModuleLoadData
    get = driver.cuModuleGetFunction
    attrs = driver.CUfunction_attribute

    def image_for(symbol, cubin, handle):
        regs = kernel._checked(driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_NUM_REGS, handle))
        local = kernel._checked(driver.cuFuncGetAttribute(attrs.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, handle))
        return Image(symbol, cubin, regs, local)

    def capture_load(image):
        cubin = bytes(image)
        result = load(image)
        modules[int(kernel._checked(result))] = cubin
        return result

    def capture_function(module, name):
        result = get(module, name)
        if int(module) in modules:
            functions[int(kernel._checked(result))] = (name.decode(), modules[int(module)])
        return result

    def capture_launch(launch, function_arg):
        def wrapped(*args):
            handle = args[function_arg]
            result = launch(*args)
            if int(handle) in functions:
                name, cubin = functions[int(handle)]
                images.append(image_for(name, cubin, handle))
            return result

        return wrapped

    def capture_triton(run):
        def wrapped(*args, **kwargs):
            binary = run(*args, **kwargs)
            if not kwargs.get("warmup", False):
                metadata = binary.metadata
                assert not getattr(metadata, "tmem_size", 0) and not getattr(metadata, "global_scratch_size", 0)
                handle = driver.CUfunction(binary.function)
                image = image_for(binary.name, binary.asm["cubin"], handle)
                assert image.regs == binary.n_regs and binary.n_spills == 0
                images.append(image)
            return binary

        return wrapped

    with ExitStack() as patches:
        patches.enter_context(patch.object(driver, "cuModuleLoadData", capture_load))
        patches.enter_context(patch.object(driver, "cuModuleGetFunction", capture_function))
        for api, index in (("cuLaunchKernelEx", 1), ("cuLaunchKernel", 0)):
            patches.enter_context(patch.object(driver, api, capture_launch(getattr(driver, api), index)))
        for fn in (kernel._exact_rows, kernel._strided_row):
            patches.enter_context(patch.object(fn, "run", capture_triton(fn.run)))
        smoke_ok = smoke.main()
    return smoke_ok, images


@dataclass(frozen=True)
class Instruction:
    pc: int
    predicate: str
    op: str
    operands: tuple
    live: dict

    @property
    def family(self):
        return self.op.partition(".")[0]

    def asm(self):
        return f"{self.predicate} {self.op} {', '.join(self.operands)}".strip()


# nvdisasm supplies the physical-register life ranges and control-flow analysis.
# Read its narrow GPR column by the indices printed in the header.
LINE = re.compile(r"\s*/\*([a-f\d]+)\*/\s+(?:(@!?\w+)\s+)?([\w.]+)\s*(.*?)\s*;")
REGISTER = re.compile(r"\bR(\d+)\b(\.(?:64|F32x2)\b)?")


def read_sass(text, symbol):
    instructions = []
    found = False
    for row in text.splitlines():
        asm, _, columns = row.partition("// |")
        if asm.strip().startswith(".section"):
            section = asm.strip().split()[1].split(",")[0].strip('"')
            found = section == f".text.{symbol}"
            start = end = None
            continue
        if not found:
            continue
        gpr = columns.split("|", 1)[0]
        header = re.search(r"0123456789\d*", gpr)
        if "#" in gpr and header:
            start, end = header.span()
        match = LINE.match(asm)
        if not match:
            continue
        pc, predicate, op, operands = match.groups()
        assert start is not None, (symbol, "missing nvdisasm GPR table")
        marks = {r: mark for r, mark in enumerate(gpr[start:end]) if mark != " "}
        count = int(gpr[:start].strip() or 0)
        assert len(marks) == count and set(marks.values()) <= set("^:vx"), (symbol, pc, gpr)
        instructions.append(Instruction(
            int(pc, 16), predicate or "", op, tuple(part.strip() for part in operands.split(",") if part), marks
        ))
        # Padding and the self-branch beyond the final exit have no reachable use.
        if op == "EXIT" and not predicate:
            break
    assert instructions and instructions[-1].family == "EXIT" and not instructions[-1].predicate, symbol
    assert not any(i.family in {"BRA", "BRX", "CALL", "RET", "JMP"} for i in instructions), symbol
    return instructions


def regs_in(operand, width=1):
    return {
        int(r) + word
        for r, packed in REGISTER.findall(operand)
        for word in range(max(width, 2 if packed else 1))
    }


NO_DEST = {
    "ACQBULK", "BAR", "CCTL", "DEPBAR", "EXIT", "FSETP", "ISETP", "NOP",
    "PREEXIT", "STG", "STS", "UISETP", "WARPSYNC",
}


def memory_width(op):
    if ".128" in op:
        return 4
    if ".64" in op:
        return 2
    return 1


def access(instruction):
    op, args = instruction.family, instruction.operands
    width = memory_width(instruction.op)
    if op in {"STG", "STS"}:
        return set(), regs_in(args[0]) | regs_in(args[1], width)
    if op in NO_DEST or not args:
        return set(), set().union(*(regs_in(arg) for arg in args))
    if op == "SHFL":
        return regs_in(args[1]), set().union(*(regs_in(arg) for arg in args[2:]))
    if op in {"CS2R", "FFMA2", "FADD2", "FMUL2"} or ".WIDE" in instruction.op:
        width = 2
    return regs_in(args[0], width), set().union(*(regs_in(arg) for arg in args[1:]))


class Trace:
    """Track definitions per physical word and retain both values of a predicated write."""

    def __init__(self, instructions):
        self.instructions = instructions
        self.parents = {}
        self.last_use = {}
        self.reads = []
        self.live = []
        latest = {}
        for pc, instruction in enumerate(instructions):
            writes, reads = access(instruction)
            # Fail if the dataflow adapter missed a definition in the compiler's listing.
            defined = {r for r, mark in instruction.live.items() if mark in "^x"}
            assert defined <= writes, (hex(instruction.pc), instruction.asm(), defined - writes)
            before = latest.copy()
            self.reads.append(before)
            sources = self.origins(pc, reads)
            for node in sources:
                self.last_use[node] = pc
            for r in writes:
                node = (pc, r)
                self.parents[node] = sources
                latest[r] = {node} | (before.get(r, set()) if instruction.predicate else set())
            live = {}
            for r, mark in instruction.live.items():
                active = latest.get(r, set()) if r in writes else before.get(r, set())
                if mark == "x" and r in reads:
                    active = active | before.get(r, set())
                live[r] = active
            self.live.append(live)

    def origins(self, pc, registers):
        return set().union(*(self.reads[pc].get(r, set()) for r in registers))

    def ancestry(self, roots, stop):
        visited = set()
        pending = list(roots)
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            if self.instructions[node[0]].family not in stop:
                pending.extend(self.parents[node])
        return visited


def epsilon_fma(ins):
    if ins.family != "FFMA":
        return False
    try:
        return 0.99e-6 < float(ins.operands[-1]) < 1.01e-6
    except ValueError:
        return False


def measure(text, image):
    ins = read_sass(text, image.symbol)
    trace = Trace(ins)
    hits = {
        op: [i for i, row in enumerate(ins) if row.family == op]
        for op in ("CCTL", "PREEXIT", "ACQBULK", "LDG", "SHFL", "STS", "BAR", "LDS", "MUFU", "F2FP", "STG")
    }
    pubs, barriers, reloads, stats = (hits[op] for op in ("STS", "BAR", "LDS", "MUFU"))
    conversions, stores = hits["F2FP"], hits["STG"]
    assert stats and all(ins[i].op == "MUFU.RSQ" for i in stats)
    assert pubs and barriers and reloads and hits["SHFL"] and conversions and stores
    assert pubs[0] < barriers[0] < reloads[0] and pubs[-1] < barriers[-1] < reloads[-1] < stats[-1]
    assert stats[0] < conversions[0] < stores[-1]
    assert all(".BF16." in ins[i].op for i in conversions)
    assert all(row.family not in {"LDL", "STL"} for row in ins)

    def store_sources(points):
        result = set()
        for i in points:
            result.update(trace.origins(i, regs_in(ins[i].operands[1], memory_width(ins[i].op))))
        return result

    pub_words = store_sources(pubs)
    scale_inputs = set().union(*(trace.origins(i, access(ins[i])[1]) for i in stats))
    stat_path = trace.ancestry(pub_words | scale_inputs, {"LDG", "LDS"})
    out_path = trace.ancestry(store_sources(stores), {"LDG", "MUFU"})
    hidden_loads = {i for i, _ in stat_path if ins[i].family == "LDG"}
    out_loads = {i for i, _ in out_path if ins[i].family == "LDG"}
    retained_loads = hidden_loads & out_loads
    only_stat_loads = hidden_loads - out_loads
    weight_loads = out_loads - hidden_loads
    assert retained_loads and weight_loads and hidden_loads | weight_loads == set(hits["LDG"])
    assert len(only_stat_loads) == int(image.symbol.startswith("rmsnorm_split")), (image.symbol, only_stat_loads)
    assert all(ins[i].op.startswith("CCTL.E.PF") for i in hits["CCTL"])
    if image.symbol.endswith("_pdl"):
        assert len(hits["PREEXIT"]) == len(hits["ACQBULK"]) == 1
        assert hits["CCTL"][0] < hits["PREEXIT"][0] < hits["ACQBULK"][0] < min(hits["LDG"])
    else:
        assert not hits["PREEXIT"] and not hits["ACQBULK"]

    roles = {}
    for node, parents in trace.parents.items():
        i, _ = node
        row = ins[i]
        inherited = {roles.get(parent, OTHER) for parent in parents}
        inherited.discard(OTHER)
        if row.family == "LDG":
            role = HIDDEN if i in retained_loads else STAT_ONLY if i in only_stat_loads else WEIGHT
        elif node in pub_words or row.family in {"LDS", "SHFL"}:
            role = PARTIAL
        elif row.family == "MUFU" or (node in stat_path and epsilon_fma(row)):
            role = SCALE
        elif row.family == "F2FP":
            role = BF16
        elif node in out_path and row.family in {"FMUL", "FMUL2"}:
            role = FP32
        elif node in stat_path and row.family in {"FADD", "FADD2", "FFMA", "FFMA2", "FMUL", "FMUL2"}:
            role = SCALE if SCALE in inherited else ACC
        elif len(inherited) == 1:
            role = next(iter(inherited))
        else:
            role = OTHER
        roles[node] = role

    def live_roles(i):
        counts = Counter()
        for nodes in trace.live[i].values():
            possibilities = {roles[node] for node in nodes}
            if possibilities == {ACC}:
                counts[ACC] += 1
            elif len(possibilities) == 1:
                counts[next(iter(possibilities))] += 1
            else:
                counts[OTHER] += 1
        return counts

    counts = [live_roles(i) for i in range(len(ins))]
    def there(i):
        return f"{ins[i].pc:x}"

    def addresses(points):
        return ",".join(there(i) for i in sorted(points)) or "-"

    last_stat_input = max((trace.last_use[node] for node in trace.last_use
                           if roles[node] == STAT_ONLY), default=None)
    if last_stat_input is not None:
        assert last_stat_input < pubs[0]
    peaks = []
    segments = (
        ("dependency/input", 0, min(hits["LDG"])),
        ("reduction/publication", min(hidden_loads), max(i for i in pubs if i < barriers[0])),
        ("consume", barriers[0], stats[-1]),
        ("conversion/writeback", stats[0], stores[-1]),
    )
    print(f"SASS {image.symbol} regs/thread={image.regs} local/thread={image.local}")
    print(f"hidden LDG={addresses(retained_loads)} statistic-only LDG={addresses(only_stat_loads)} "
          f"weight LDG={addresses(weight_loads)}")
    if last_stat_input is not None:
        print(f"last use of statistic-only hidden operand at {there(last_stat_input)}")
    for label, first, last in segments:
        peak = max(range(first, last + 1), key=lambda i: len(ins[i].live) - counts[i][ACC])
        cap = len(ins[peak].live) - counts[peak][ACC]
        peaks.append(cap)
        print(f"{label} [{there(first)}-{there(last)}] cap={cap} words/thread at {there(peak)} "
              f"GPR={len(ins[peak].live)} live={dict(counts[peak])}")
    boundaries = set(hits["CCTL"] + hits["PREEXIT"] + hits["ACQBULK"] + pubs + barriers + reloads + stats + stores)
    for i, row in enumerate(ins):
        if i in boundaries:
            print(f"boundary {there(i)} live={dict(counts[i])}")
        if i in conversions:
            sources = sorted(trace.origins(i, access(row)[1]))
            assert sources and all(roles[node] == FP32 for node in sources), (image.symbol, there(i), sources)
            print(f"convert {there(i)} FP32 source/definition/last-use "
                  + " ".join(f"R{r}/{there(definition)}/{there(trace.last_use[(definition, r)])}"
                             for definition, r in sources))
        print(f"{row.pc:04x} {row.asm()} | GPR={len(row.live)} acc={counts[i][ACC]}")
    assert max(len(row.live) for row in ins) <= image.regs and not image.local
    return (
        f"{image.symbol} alloc={image.regs}/local={image.local} caps={','.join(map(str, peaks))} "
        f"in={there(min(hits['LDG']))} wait={addresses(hits['ACQBULK'])} "
        f"pub={addresses(pubs)} bar={addresses(barriers)} read={addresses(reloads)} "
        f"rsq={addresses(stats)} end={there(stores[-1])}"
    )


def main():
    smoke_ok, images = capture()
    if not smoke_ok or len(images) != len(smoke.CASES):
        print(f"Exact-launch capture failed: smoke={smoke_ok}, captured={len(images)}")
        return False

    cc = "".join(map(str, torch.cuda.get_device_capability()))
    tree = subprocess.run(["git", "rev-parse", "HEAD"], cwd=smoke.ROOT, capture_output=True, text=True)
    tree_id = tree.stdout.strip() if tree.returncode == 0 else "runner snapshot"
    print(f"tree={tree_id} source={smoke.SEED_SHA256} compute capability={cc} clocks={os.getenv('LB_CLOCK_STATE')}")
    disassemblies = {}
    summary = {}
    mapping = []
    with TemporaryDirectory(prefix="schedule-", dir=smoke.ROOT / "notes") as directory:
        for (batch, symbol, _, threads, *_), image in zip(smoke.CASES, images):
            assert image.symbol == symbol and 0 < image.regs <= 255
            assert ((image.regs + 7) // 8) * 8 * threads <= 65536
            digest = sha256(image.cubin).hexdigest()
            key = (digest, symbol)
            if digest not in disassemblies:
                path = Path(directory) / f"{digest}.cubin"
                path.write_bytes(image.cubin)
                result = subprocess.run(["nvdisasm", "-c", "-lrm", "narrow", str(path)],
                                        capture_output=True, text=True, check=True)
                arch = re.search(r"^\s*\.target\s+(sm_\w+)", result.stdout, re.MULTILINE)
                assert arch and re.fullmatch(rf"sm_{cc}[af]?", arch[1]), arch
                disassemblies[digest] = result.stdout
                print(f"cubin={digest} target={arch[1]}")
            print(f"B={batch} symbol={symbol} exact_cubin_sha256={digest}")
            if key not in summary:
                summary[key] = measure(disassemblies[digest], image)
            mapping.append(f"{batch}:{symbol}@{digest[:12]}")
    print(f"source={smoke.SEED_SHA256} tree={tree_id} cc={cc}")
    print("completed batches " + " ".join(mapping))
    print("Non-accumulator peaks ordered input/reduction/consume/writeback, in GPR words/thread")
    for (digest, _), line in summary.items():
        print(f"{digest[:12]} {line}")
    return True


if __name__ == "__main__":
    try:
        result = main()
    except (AssertionError, subprocess.CalledProcessError) as exc:
        print(f"Schedule evidence incomplete: {exc!r}")
        result = False
    print("PROBE PASS max_diff=n/a" if result else "PROBE FAIL max_diff=n/a")
