"""Audit the issue schedule and register live ranges of the launched cubins."""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import _rmsnorm, run


WORKLOADS = (7, 1, 32, 18, 539, 14521, 11949, 64)
CAPS = {1: (10, 14, 13, 7), 4: (23, 30, 30, 26), 8: (37, 53, 53, 50)}
SEGMENTS = ("input", "reduction", "scale_weight", "pack_write")
INSTRUCTION = re.compile(
    r"/\*([0-9a-f]+)\*/\s+((?:@!?\w+\s+)?(\w[\w.]*)(?:\s+.*?)?)\s*;\s*//\s*\|(.*)\|"
)
REGISTER_CLASSES = ("R", "P", "UR")
# Parameter constant bank slots in the inspected CUDA ABI.
POINTER_SLOTS = {"0x380": "input_ptr", "0x388": "weight_ptr", "0x390": "output_ptr"}


@dataclass
class Instruction:
    pc: int
    text: str
    op: str
    live: tuple
    reads: set
    writes: set

    def __str__(self):
        return f"{self.pc:04x} {self.text}"


def instructions(disassembly):
    columns = None
    for line in disassembly.splitlines():
        if "// |" in line and "#" in line:
            groups = line.split("// |", 1)[1].split("|")[:3]
            if len(groups) == 3 and all("#" in group for group in groups):
                columns = [
                    [(col, f"{prefix}{reg}") for reg, col in enumerate(
                        i for i, char in enumerate(group) if char.isdigit()
                    )]
                    for prefix, group in zip(REGISTER_CLASSES, groups)
                ]
        match = INSTRUCTION.search(line)
        if match is None:
            continue
        assert columns is not None, "missing nvdisasm register columns"
        pc, text, op, cells = match.groups()
        groups = cells.split("|")
        usage = {reg: group[col] for group, registers in zip(groups, columns)
                 for col, reg in registers}
        live = tuple(int(group.split()[0]) if group.strip() else 0 for group in groups)
        yield Instruction(int(pc, 16), text, op, live,
                          {reg for reg, mark in usage.items() if mark in "vx"},
                          {reg for reg, mark in usage.items() if mark in "^x"})


def dependency_trace(code):
    """Follow the narrow table's explicit and implicit register operands."""
    definitions = {}
    tags_by_reg = {}
    reads_of = defaultdict(list)
    sources, tags = [], []
    shared = set()
    for index, ins in enumerate(code):
        operands = {definitions[reg] for reg in ins.reads if reg in definitions}
        incoming = set().union(*(tags_by_reg.get(reg, set()) for reg in ins.reads))
        for definition in operands:
            reads_of[definition].append(index)
        sources.append(operands)
        tags.append(incoming)

        result = incoming
        if ins.op.startswith("LDC"):
            slot = re.search(r"c\[0x0\]\[(0x[0-9a-f]+)\]", ins.text)
            if slot and slot[1] in POINTER_SLOTS:
                result = {POINTER_SLOTS[slot[1]]}
        elif ins.op.startswith("LDG"):
            pointers = incoming.intersection(POINTER_SLOTS.values())
            assert pointers in ({"input_ptr"}, {"weight_ptr"}), (ins, pointers)
            result = {"input"} if "input_ptr" in pointers else {index}
        elif ins.op.startswith("STS"):
            shared.update(incoming)
        elif ins.op.startswith("LDS"):
            result = incoming | shared
        elif ins.op == "MUFU.RSQ":
            result = incoming | {"scale"}

        for reg in ins.writes:
            definitions[reg] = (index, reg)
            tags_by_reg[reg] = result
    return sources, tags, reads_of


def uses_discarded_half(code, readers, index, reg):
    """Recognize a PRMT that preserves high bytes solely to discard them."""
    ins = code[index]
    if ins.op != "PRMT":
        return False
    dst, _, selector, high = ins.text.split(" ", 1)[1].split(", ")
    if dst != reg or high != reg or selector != "0x7632":
        return False
    consumers = readers[(index, reg)]
    return bool(consumers) and all(
        code[i].op == "SHF.L.U32" and code[i].text.endswith(f", {reg}, 0x10, RZ")
        for i in consumers
    )


def check_schedule(disassembly, rows):
    code = list(instructions(disassembly))
    sources, tags, readers = dependency_trace(code)
    select = lambda predicate: [i for i, ins in enumerate(code) if predicate(i, ins)]
    squares = select(lambda i, ins: ins.op.startswith(("FMUL", "FFMA"))
                     and "input" in tags[i]
                     and len(ops := ins.text.replace(".reuse", "").split(", ")) >= 3
                     and ops[1] == ops[2])
    scales = select(lambda _, ins: ins.op == "MUFU.RSQ")
    packs = select(lambda _, ins: ins.op.startswith("F2FP.BF16.F32.PACK"))
    stores = select(lambda _, ins: ins.op.startswith("STG"))
    shuffles = select(lambda _, ins: ins.op.startswith("SHFL"))
    barriers = select(lambda _, ins: ins.op.startswith("BAR"))
    inputs = select(lambda i, ins: ins.op.startswith("LDG") and "input_ptr" in tags[i])
    weights = select(lambda i, ins: ins.op.startswith("LDG") and "weight_ptr" in tags[i])
    first_square, first_scale = squares[0], scales[0]
    boundaries = (0, first_square, first_scale, packs[0], stores[-1] + 1)
    print(f"  inputs={[str(code[i]) for i in inputs]}")
    print(f"  first_square={code[first_square]} scale={[str(code[i]) for i in scales]}")
    peaks = []
    for segment, lo, hi in zip(SEGMENTS, boundaries, boundaries[1:]):
        peak = tuple(max(ins.live[col] for ins in code[lo:hi]) for col in range(3))
        peaks.append(peak)
        print(f"  {segment} {code[lo].pc:04x}-{code[hi - 1].pc:04x}"
              f" GPR={peak[0]} PRED={peak[1]} UGPR={peak[2]}")
    assert all(peak[0] <= cap for peak, cap in zip(peaks, CAPS[rows])), (peaks, CAPS[rows])
    assert len(inputs) == max(1, rows // 2)
    assert len(weights) == (1 if rows == 1 else 2)
    assert shuffles[0] > first_square and shuffles[-1] < first_scale

    for scale in scales:
        scale_source, = sources[scale]
        scale_reg, = code[scale].writes
        first_use = readers[(scale, scale_reg)][0]
        assert "input" in tags[scale] and code[scale_source[0]].op == "FFMA"
        assert code[first_use].op.startswith("FMUL") and "input" in tags[first_use]
        print(f"  row_stat={code[scale_source[0]]} -> {code[scale]} -> {code[first_use]}")

    first_reads = []
    for weight in weights:
        unpack = next(i for i in range(weight + 1, len(code)) if weight in tags[i])
        use = next(i for i in range(unpack, len(code))
                   if weight in tags[i] and "scale" in tags[i] and code[i].op.startswith("FMUL"))
        window = range(weight + 1, unpack)
        work = {}
        for i in window:
            ins = code[i]
            if "output_ptr" in tags[i] or "c[0x0][0x390]" in ins.text:
                kind = "output address"
            elif i in squares:
                kind = "square"
            elif i in shuffles:
                kind = "warp reduce"
            elif i in barriers:
                kind = "CTA exchange"
            elif ins.op.startswith("FMUL") and "scale" in tags[i]:
                kind = "normalize" if not tags[i].intersection(weights) else "apply other weight"
            elif ins.op == "PRMT" and "input" in tags[i]:
                kind = "unpack input"
            else:
                continue
            work.setdefault(kind, str(ins))
        assert work and code[unpack].op.startswith(("PRMT", "SHF", "IMAD"))
        first_reads.append(unpack)
        print(f"  weight={code[weight]} -> unpack={code[unpack]} -> multiply={code[use]}"
              f" scheduled_window={len(window)} instructions"
              f" independent={work} elapsed_overlap=unresolved")

    if rows == 1:
        shared_stores = select(lambda _, ins: ins.op.startswith("STS"))
        shared_loads = select(lambda _, ins: ins.op.startswith("LDS"))
        partials, row_sum = barriers
        assert (first_square < weights[0] < shuffles[-1] < first_reads[0])
        assert (shared_stores[0] < partials < shared_loads[0] < shared_stores[1]
                < row_sum < shared_loads[1] < first_reads[0])
        print(f"  CTA exchange partials={code[partials]} row_sum={code[row_sum]}")
    elif rows == 4:
        early, late = weights
        assert early < first_square < first_scale < first_reads[0] < late < first_reads[1]
        assert any(early in tags[i] and "scale" in tags[i] and code[i].op.startswith("FMUL")
                   for i in range(late + 1, first_reads[1]))
        assert any("output_ptr" in tags[i] and code[i].op.startswith("IMAD")
                   for i in range(late + 1, first_reads[1]))
    else:
        early, late = weights
        assert early < first_square < late < squares[-1] < shuffles[0]
        assert shuffles[-1] < min(first_reads)
    if rows > 1:
        assert not barriers
        assert all(code[i].text.startswith("@") for i in inputs)
        assert any(code[i].text.startswith("@") for i in stores)
        assert any(code[i].op == "EXIT" and code[i].text.startswith("@")
                   for i in range(packs[0], stores[-1]))

    for pack in packs:
        assert "scale" in tags[pack] and tags[pack].intersection(weights)
        assert len(sources[pack]) == 2
        for source in sources[pack]:
            for later_use in readers[source]:
                if later_use > pack:
                    assert uses_discarded_half(code, readers, later_use, source[1]), (
                        code[pack], code[later_use]
                    )
                    print(f"  after {code[pack].pc:04x}, {code[later_use]}"
                          " preserves high bytes discarded by its left shift")
    paired_packs = set()
    for store in stores:
        packed = sorted(i for i, _ in sources[store] if i in packs)
        assert "output_ptr" in tags[store] and len(packed) == (2 if rows == 1 else 4)
        paired_packs.update(packed)
        print(f"  packed={[str(code[i]) for i in packed]} -> store={code[store]}")
    assert paired_packs == set(packs)
    windows = [
        f"{code[load].pc:x}->{code[unpack].pc:x}({unpack - load - 1})"
        for load, unpack in zip(weights, first_reads)
    ]
    return f"peaks(GPR/PRED/UGPR)={peaks} LDG->unpack(insns)={','.join(windows)}"


def main():
    import torch

    launched = []
    launch = _rmsnorm.run

    def capture(*args, **kwargs):
        compiled = launch(*args, **kwargs)
        launched.append((compiled, kwargs["ROWS"], kwargs["HAS_TAIL"], kwargs["grid"]))
        return compiled

    summaries = {}
    mapping, failures = [], []
    with TemporaryDirectory(dir=ROOT) as temp, patch.object(_rmsnorm, "run", capture):
        image = Path(temp) / "launched.cubin"
        for workload, batch in enumerate(WORKLOADS):
            x = torch.ones((batch, 512), device="cuda", dtype=torch.bfloat16)
            weight = torch.ones((512,), device="cuda", dtype=torch.bfloat16)
            output = torch.empty_like(x)
            launched.clear()
            run(x, weight, output)
            torch.cuda.synchronize()
            (compiled, rows, tail, grid), = launched
            metadata = compiled.metadata
            cubin = compiled.asm["cubin"]
            digest = sha256(cubin).hexdigest()
            print(f"wl{workload} batch={batch} rows={rows} grid={grid} masked_tail={tail} cubin={digest}"
                  f" arch={metadata.target.arch} warps={metadata.num_warps}"
                  f" stages={metadata.num_stages} registers={compiled.n_regs}"
                  f" spills={compiled.n_spills} shared_bytes={metadata.shared}"
                  f" tmem_columns={getattr(metadata, 'tmem_size', 0) or 0}")
            try:
                expected_rows = 1 if batch <= 64 else 4 if batch <= 1024 else 8
                assert rows == expected_rows and tail == (batch % rows != 0)
                assert grid == ((batch + rows - 1) // rows,)
                assert (metadata.num_warps, metadata.num_stages, metadata.num_ctas) == (4, 1, 1)
                assert compiled.n_spills == 0 and 0 < compiled.n_regs <= 255
                assert metadata.shared <= 16 and not getattr(metadata, "tmem_size", 0)
                if digest not in summaries:
                    image.write_bytes(cubin)
                    sass = subprocess.check_output(
                        ["nvdisasm", "-c", "-lrm", "narrow", str(image)], text=True
                    )
                    summary = check_schedule(sass, rows)
                    summaries[digest] = (f"{digest[:12]} rows={rows} regs={compiled.n_regs}"
                                         f" smem={metadata.shared} spills={compiled.n_spills} {summary}")
                mapping.append(f"wl{workload}={digest[:12]}")
            except (AssertionError, IndexError, StopIteration, ValueError, OSError,
                    subprocess.CalledProcessError) as error:
                failures.append(f"wl{workload} {type(error).__name__} {error}")
    for summary in summaries.values():
        print(summary)
    print("synchronized launches", " ".join(mapping), "elapsed_overlap=unresolved")
    for failure in failures:
        print(f"schedule audit failed: {failure}")
    print("PROBE FAIL max_diff=n/a" if failures else "PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
