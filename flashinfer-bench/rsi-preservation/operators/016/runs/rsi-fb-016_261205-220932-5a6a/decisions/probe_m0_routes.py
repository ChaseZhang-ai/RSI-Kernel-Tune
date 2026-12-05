"""Launch the D0.1 control and correlate its MMA operands with native SASS."""
import hashlib
import inspect
import os
from collections import defaultdict
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
os.environ["TRITON_DISABLE_LINE_INFO"] = "0"

import torch
import triton

import kernel
from leaderboard import allocate_outputs, gen_inputs, load_problem, workload_views
from sass_tools import parse_sass


class LaunchRecorder:
    def __init__(self, jit_function, launches):
        self.jit_function = jit_function
        self.launches = launches

    def __getitem__(self, grid):
        launch = self.jit_function[grid]

        def record(*args, **kwargs):
            compiled = launch(*args, **kwargs)
            self.launches.append((compiled, grid))
            return compiled

        return record


def ssa_values(text):
    return re.findall(r"%[\w.$-]+", text)


def trace_operands(ir):
    definitions = {}
    operations = []
    captures = []
    aliases = {}
    for line in ir.splitlines():
        line = line.strip()
        specialize = re.match(r"ttg\.warp_specialize\(([^)]*)\)", line)
        if specialize:
            captures = ssa_values(specialize[1])
        partition = re.match(r"partition\d+\((.*)\) num_warps", line)
        if partition:
            arguments = re.findall(r"(%[\w.$-]+):", partition[1])
            aliases.update(zip(arguments, captures, strict=True))
        match = re.match(r"(%[\w.$-]+)(?:#\d+|:\d+)? = (.*)", line)
        if match:
            definitions[match[1]] = match[2]
        operations.append(match[2] if match else line)

    def chain(value, active=()):
        if value in aliases:
            return f"{value} <- {chain(aliases[value], active)}"
        if value in active or value not in definitions:
            return value
        operation = definitions[value].split(" : ", 1)[0]
        inputs = ssa_values(operation)
        name = operation.split()[0]
        if name in ("tt.dot", "arith.truncf", "ttng.tmem_alloc", "ttg.local_alloc"):
            return f"{value}={operation}"
        if name == "ttg.local_load":
            return f"{value}={name} <- {chain(inputs[0], (*active, value))}"
        if name == "tt.load":
            return f"{value}={name} <- {chain(inputs[0], (*active, value))}"
        if inputs:
            return f"{value}={name} <- {chain(inputs[0], (*active, value))}"
        return f"{value}={operation}"

    dots = [op for op in operations if op.startswith("tt.dot ")]
    mma = [op for op in operations if op.startswith(("ttng.tc_gen5_mma ", "ttng.tc_gen5_mma_scaled "))]
    assert not (dots and mma), "mixed MMA lowerings need separate tracing"
    if dots:
        for op in dots:
            a, b, c = ssa_values(op)[:3]
            print(f"  register MMA {op}")
            print(f"    A {chain(a)}\n    B {chain(b)}\n    C {chain(c)}")
            assert "ttg.local_load" in definitions[a] or "ttg.convert_layout" in definitions[a]
        assert len(dots) >= 2
        return "HMMA"

    if mma:
        stores = [op for op in operations if op.startswith("ttng.tmem_store ")]
        loads = [op for op in operations if op.startswith("ttng.tmem_load ")]
        score_buffers = set()
        accumulator_buffers = set()
        for op in mma:
            a, b, c = ssa_values(op)[:3]
            operands = op.split(" : ", 1)[1].split(">, ")[:3]
            assert len(operands) == 3 and "tensor_memory" in operands[2], op
            assert "#smem" in operands[1], op
            a_buffer, c_buffer = aliases.get(a, a), aliases.get(c, c)
            if "tensor_memory" in operands[0]:
                assert a_buffer != c_buffer and "xbf16" in operands[0], op
                assert any(ssa_values(store)[1] == a_buffer for store in stores), op
                accumulator_buffers.add(c_buffer)
            else:
                assert "#smem" in operands[0], op
                score_buffers.add(c_buffer)
            print(f"  tensor MMA {op}")
            print(f"    A {chain(a)}\n    B {chain(b)}\n    C {chain(c)}")
        assert score_buffers and accumulator_buffers and score_buffers.isdisjoint(accumulator_buffers)
        for value in score_buffers | accumulator_buffers:
            assert any(ssa_values(load)[0] == value for load in loads), value
        for value in accumulator_buffers:
            assert any(ssa_values(store)[1] == value for store in stores), value
        return "UTCHMMA"

    return "none"


def disassemble(compiled, scratch):
    path = scratch / (compiled.name + ".cubin")
    path.write_bytes(compiled.asm["cubin"])
    nvdisasm = shutil.which("nvdisasm")
    if nvdisasm:
        return subprocess.check_output([nvdisasm, "-gi", str(path)], text=True)
    return subprocess.check_output(["cuobjdump", "-sass", str(path)], text=True)


def inspect_compiled(compiled, scratch):
    ir = compiled.asm["ttgir"]
    print("  Lowered layouts and exchange IR:")
    for line in ir.splitlines():
        if line.startswith(("#mma", "#shared", "#tmem", "#linear")) or re.search(
            r"ttg\.(?:local_|async_copy_global_to_local|convert_layout|memdesc_)|"
            r"ttng\.(?:tmem_|async_tma_|(?:init|wait)_barrier)|tt.reduce|"
            r"warp_specialize|partition\d+\(", line
        ):
            print("   ", line.strip())
    family = trace_operands(ir)
    sass = disassemble(compiled, scratch)
    exchanges = defaultdict(list)
    opcode_families = set()
    source_line = "?"
    for line in sass.splitlines():
        match = re.search(r'kernel\.py", line (\d+)', line)
        if match:
            source_line = match[1]
        if "/*" not in line:
            continue
        for instruction in parse_sass(line).instructions:
            root = instruction.opcode.split(".", 1)[0]
            opcode_families.add(root)
            if root in {
                "HMMA", "UTCHMMA", "LDTM", "STTM", "STS", "LDS", "STSM", "LDSM",
                "LDGSTS", "UTMALDG", "SYNCS", "BAR",
            }:
                exchanges[(source_line, instruction.opcode)].append(instruction)
    assert opcode_families, "no instructions decoded"
    matrix = opcode_families & {"HMMA", "HGMMA", "IMMA", "DMMA", "UTCHMMA"}
    assert matrix == (set() if family == "none" else {family}), (matrix, family)
    if family == "HMMA":
        assert {"STS", "STSM", "LDS", "LDSM"} <= opcode_families, opcode_families
    elif family == "UTCHMMA":
        assert {"LDTM", "STTM"} <= opcode_families, opcode_families
        supply = {"UTMALDG"} if compiled.name == "_gluon_long" else {"LDGSTS", "STS"}
        assert supply <= opcode_families, opcode_families

    compact = defaultdict(list)
    for (line, opcode), instructions in exchanges.items():
        for instruction in instructions:
            print(f"  SASS {instruction.addr} L{line} {opcode} {instruction.operands}")
        key = opcode.split(".", 1)[0]
        compact[key].extend(int(instruction.addr, 16) for instruction in instructions)
    ranges = " ".join(f"{op}={min(pcs):x}-{max(pcs):x}" for op, pcs in compact.items()
                      if op not in {"SYNCS", "BAR"})
    return family, ranges


def main():
    device = torch.device("cuda")
    name = torch.cuda.get_device_name(device)
    print(f"GPU {name}, capability={torch.cuda.get_device_capability(device)}")
    assert "B200" in name, name
    capability = kernel._HAS_TMEM_COL_STRIDE
    try:
        api = str(inspect.signature(kernel.TensorMemoryLayout))
    except (TypeError, ValueError):
        api = "inconclusive"
    print(f"triton={triton.__version__} col_stride={capability} TensorMemoryLayout={api}")

    symbols = ("_one_key", "_tiny", "_single_sequence", "_packed", "_gluon_long")
    launches = []
    for symbol in symbols:
        setattr(kernel, symbol, LaunchRecorder(getattr(kernel, symbol), launches))

    problem = load_problem()
    cases = [(case["_wl_name"], case, False) for case in workload_views(problem)]
    large_case = max(workload_views(problem), key=lambda case: case["workload"]["axes"]["total_q"])
    if capability:
        cases.extend((case["_wl_name"] + "-strided", case, True) for _, case, _ in cases[:]
                     if case["workload"]["axes"]["total_q"] >= 512)
    else:
        cases.append(("large-strided", large_case, True))

    reports = []
    artifacts = {}
    empty_q = torch.empty((0, 32, 128), device=device, dtype=torch.bfloat16)
    empty_kv = torch.empty((0, 4, 128), device=device, dtype=torch.bfloat16)
    empty_offsets = torch.zeros((2,), device=device, dtype=torch.int32)
    empty_lse = torch.empty((0, 32), device=device, dtype=torch.float32)
    kernel.run(empty_q, empty_kv, empty_kv, empty_offsets, empty_offsets, 1.0, empty_q, empty_lse)
    torch.cuda.synchronize()
    assert not launches
    with TemporaryDirectory(prefix=".mma-probe-", dir=ROOT) as directory:
        for label, case, strided in cases:
            print(f"Launching {label}", flush=True)
            inputs = gen_inputs(case, device)
            outputs = allocate_outputs(case, device)
            if strided:
                q = inputs[0]
                q_view = torch.empty((q.shape[0], q.shape[1] + 1, q.shape[2]),
                                     dtype=q.dtype, device=q.device)[:, :q.shape[1], :]
                inputs[0] = q_view.copy_(q)
            q, k, v, qo, ko, _ = inputs
            nq, nk, batch = q.shape[0], k.shape[0], qo.numel() - 1
            descriptor = nq >= 512 and nk > 0 and kernel._descriptor_eligible(q, k, v, qo, ko, *outputs)
            if descriptor:
                expected = "_gluon_long"
            elif nq == nk == batch == 1:
                expected = "_one_key"
            elif batch == 1 and nq <= 64 and 0 < nk <= 8:
                expected = "_tiny"
            elif batch == 1 and nq <= 64 and 0 < nk <= 64:
                expected = "_single_sequence"
            else:
                expected = "_packed"
            if not capability:
                assert not descriptor
            kernel.run(*inputs, *outputs)
            torch.cuda.synchronize()
            assert len(launches) == 1, (label, launches)
            compiled, grid = launches.pop()
            assert compiled.name == expected, (label, compiled.name, expected)
            binary = hashlib.sha256(compiled.asm["cubin"]).hexdigest()[:12]
            if binary not in artifacts:
                artifacts[binary] = inspect_compiled(compiled, Path(directory))
                family, ranges = artifacts[binary]
                assert (family == "none") == (expected in ("_one_key", "_tiny")), expected
                metadata = compiled.metadata
                short = f"{expected}/{family} {binary} s{metadata.num_stages} w{metadata.num_warps}"
                print(f"  {short} grid={grid} shared={metadata.shared}")
                reports.append((label, short, ranges))
            else:
                print(f"  {label} reuses {compiled.name}/{binary} grid={grid}")
    clock = os.environ.get("LB_CLOCK_STATE", "unreported")
    print(f"{name} Triton {triton.__version__} col_stride={capability} empty-query=no-launch clocks={clock}")
    if not capability:
        print("_gluon_long N/A for this compiler")
    for label, specialization, ranges in reports:
        print(f"{label} {specialization} {ranges}")
    print(f"Smoke completed {len(cases)}/{len(cases)} launches")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(f"Route or lowering check failed: {exc}")
        print("PROBE FAIL max_diff=n/a")
