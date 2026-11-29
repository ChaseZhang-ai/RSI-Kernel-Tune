"""Check the D0.2 register contract for the fused RMSNorm specializations."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Each launch uses the public entry point. Four synthetic batches cover tile
# variants that the official workload group does not exercise.
CASES = (
    (4, 4, 2, 16, True), (5, 4, 2, 16, False),
    (1088, 8, 4, 16, True), (513, 8, 4, 16, False),
    (4128, 32, 2, 8, True), (49532, 32, 2, 8, False),
    (396256, 16, 4, 8, True), (131073, 16, 4, 8, False),
)
SEGMENTS = ("load", "reduction", "scaling", "pack/store")
CAPS = {
    (4, True): (31, 30, 31, 29), (4, False): (29, 30, 29, 28),
    (8, True): (31, 30, 31, 29), (8, False): (29, 30, 29, 28),
    (32, True): (53, 54, 54, 48), (32, False): (70, 70, 70, 70),
    (16, True): (26, 28, 26, 25), (16, False): (27, 27, 27, 27),
}
PC_OPCODE = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(?:@\S+\s+)?([\w.]+)")
LOCATION = re.compile(r'//## File "([^"]+)", line (\d+)')
GPRS = re.compile(r"//\s*\|\s*(\d*)\s*\|")
SSA_VALUE = r"%[\w.]+"


def verify_fragment_flow(ir, rows, full):
    """Follow the value dependencies in the compiled distributed IR."""
    definitions = {}
    for match in re.finditer(rf'^\s*({SSA_VALUE}) = "?([\w.]+)"?([^\n]*)', ir, re.M):
        name, opcode, tail = match.groups()
        operands = re.findall(SSA_VALUE, tail.split(":", 1)[0])
        definitions[name] = (opcode, operands, tail)

    def operands_of(name, opcode):
        actual, operands, _ = definitions[name]
        if actual != opcode:
            raise ValueError(f"{name}: expected {opcode}, got {actual}")
        return operands

    def broadcast_source(name):
        expanded, = operands_of(name, "tt.broadcast")
        source, = operands_of(expanded, "tt.expand_dims")
        return source

    store, = re.findall(r"^\s*tt.store\s+([^:\n]+)", ir, re.M)
    _, result, *store_mask = re.findall(SSA_VALUE, store)
    scaled, = operands_of(result, "arith.truncf")
    if f"to tensor<{rows}x128xbf16" not in definitions[result][2]:
        raise ValueError("output conversion does not pack a BF16 row tile")
    normalized, weight = operands_of(scaled, "arith.mulf")
    x, inverse = operands_of(normalized, "arith.mulf")
    w_bf16, = operands_of(broadcast_source(weight), "arith.extf")
    operands_of(w_bf16, "tt.load")
    x_bf16, = operands_of(x, "arith.extf")
    x_load = operands_of(x_bf16, "tt.load")
    if full and (len(x_load) != 1 or store_mask):
        raise ValueError("full tile uses a row predicate")
    if not full and (len(x_load) != 3 or store_mask != x_load[1:2]):
        raise ValueError("tail input and output predicates differ")
    shifted, = operands_of(broadcast_source(inverse), "math.rsqrt")
    mean, _ = operands_of(shifted, "arith.addf")
    reduced, _ = operands_of(mean, "arith.mulf")
    squares, = operands_of(reduced, "tt.reduce")
    if "axis = 1" not in definitions[reduced][2]:
        raise ValueError("reduction is not along the hidden dimension")
    if operands_of(squares, "arith.mulf") != [x, x]:
        raise ValueError("the reduction and normalization use different row fragments")


def segment(filename, line, opcode):
    # ptxas sometimes attributes packing to the multiply or store line.
    if opcode.startswith(("F2FP.BF16", "STG")):
        return "pack/store"
    if opcode.startswith(("SHFL", "MUFU.RSQ")) or filename == "standard.py":
        return "reduction"
    if filename == "kernel.py":
        # These lines refer to the unchanged D0.1 kernel.
        if line in (52, 54):
            return "pack/store"
        if line == 50:
            return "scaling"
        if line == 49:
            return "reduction"
        if 27 <= line <= 48:
            return "load"
    raise ValueError(f"cannot classify {opcode} at {filename}:{line}")


def disassemble(binary_path):
    def run(*args):
        return subprocess.check_output([*args, binary_path], text=True)

    # The disassembler cannot emit line info and liveness together. Join by PC.
    live = {}
    for line in run("nvdisasm", "-c", "-lrm", "count").splitlines():
        insn, count = PC_OPCODE.match(line), GPRS.search(line)
        if insn and count:
            live[insn[1]] = int(count[1] or 0)

    peaks = {}
    opcodes = set()
    file, lineno = "", 0
    for line in run("nvdisasm", "-c", "-g").splitlines():
        loc = LOCATION.search(line)
        if loc:
            file, lineno = Path(loc[1]).name, int(loc[2])
        insn = PC_OPCODE.match(line)
        if not insn or insn[2] in {"NOP", "BRA", "EXIT"}:
            continue
        pc, opcode = insn.groups()
        opcodes.add(opcode)
        name = segment(file, lineno, opcode)
        count = live[pc]
        if name not in peaks or count > peaks[name][0]:
            peaks[name] = (count, pc, opcode)

    usage_text = run("cuobjdump", "-res-usage")
    usage_line, = re.findall(r"^\s*REG:.*$", usage_text, re.M)
    usage = {key: int(value) for key, value in re.findall(r"(\w+):(\d+)", usage_line)}
    return peaks, opcodes, usage


def verify_budget(compiled, rows, warps, full, binary_path, launched):
    verify_fragment_flow(compiled.asm["ttgir"], rows, full)
    binary_path.write_bytes(compiled.kernel)
    peaks, opcodes, usage = disassemble(binary_path)
    caps = dict(zip(SEGMENTS, CAPS[rows, full]))
    failures = [f"{s} peak={peaks[s][0]} cap={cap} at {peaks[s][1]} {peaks[s][2]}"
                for s, cap in caps.items() if peaks[s][0] > cap]

    registers = usage["REG"]
    spill_ops = sorted(op for op in opcodes if op.startswith(("LDL", "STL")))
    if usage["STACK"] or usage["LOCAL"] or spill_ops:
        failures.append(f"stack={usage['STACK']} local={usage['LOCAL']} ops={spill_ops}")
    if launched and (compiled.n_spills or compiled.n_regs != registers):
        failures.append(f"runtime registers={compiled.n_regs} spills={compiled.n_spills}")

    metadata = compiled.metadata
    scratch = sum(getattr(metadata, key, 0) or 0 for key in (
        "global_scratch_size", "profile_scratch_size", "tmem_size",
    ))
    if usage["SHARED"] or metadata.shared or scratch or metadata.num_ctas != 1:
        failures.append(f"nonzero shared memory or scratch, or clustered launch: {usage}")

    # Registers are allocated in 256-word units per warp across four partitions.
    threads = warps * 32
    warp_words = ((registers * 32 + 255) // 256) * 256
    register_warps = 4 * (16384 // warp_words)
    resident = min(32, 2048 // threads, 64 // warps, register_warps // warps)
    if not (0 < registers <= 255 and threads <= 1024 and resident >= 1):
        failures.append("B200 register or thread limit exceeded")
    if metadata.num_warps != warps:
        failures.append(f"compiled {metadata.num_warps} warps, expected {warps}")

    cc = compiled.metadata.target.arch
    peak_text = "/".join(str(peaks[name][0]) for name in SEGMENTS)
    print(f"cc={cc} rows={rows} full={int(full)} GPR(load/reduction/scaling/pack/store)="
          f"{peak_text} allocated={registers} B200_resident_ctas_upper_bound={resident} "
          f"stack={usage['STACK']} local={usage['LOCAL']} "
          f"runtime_spills={compiled.n_spills if launched else 'n/a'}")
    for issue in failures:
        print(f"cc={cc} rows={rows} full={int(full)} {issue}")
    return not failures


def main(scratch_dir):
    os.environ["TRITON_CACHE_DIR"] = str(scratch_dir / "cache")
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    import kernel

    entry = kernel._rmsnorm
    launch = entry.run
    local_cc = torch.cuda.get_device_capability()
    target = GPUTarget("cuda", 100, 32)
    weight = torch.empty(128, device="cuda", dtype=torch.bfloat16)
    ok = True
    for batch, rows, warps, vector, full in CASES:
        hidden = torch.empty((batch, 128), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(hidden)
        launches = []

        def capture(*args, **kwargs):
            launches.append(launch(*args, **kwargs))

        with patch.object(entry, "run", capture):
            kernel.run(hidden, weight, output)
        torch.cuda.synchronize()
        local, = launches
        constants = local.src.constants
        if tuple(constants[(entry.arg_names.index(name),)] for name in
                 ("ROWS", "WARPS", "VECTOR", "FULL")) != (rows, warps, vector, full):
            raise ValueError(f"unexpected launch specialization for batch {batch}")
        if local.metadata.target.arch != local_cc[0] * 10 + local_cc[1]:
            raise ValueError(f"unexpected launch target for batch {batch}")

        opts = {name: getattr(local.metadata, name) for name in (
            "num_warps", "num_stages", "num_ctas", "enable_fp_fusion",
        )}
        board = triton.compile(local.src, target=target, options=opts)
        path = scratch_dir / "rmsnorm.bin"
        ok &= verify_budget(local, rows, warps, full, path, launched=True)
        ok &= verify_budget(board, rows, warps, full, path, launched=False)
    print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="d02-", dir=ROOT / "notes") as temp:
        main(Path(temp))
