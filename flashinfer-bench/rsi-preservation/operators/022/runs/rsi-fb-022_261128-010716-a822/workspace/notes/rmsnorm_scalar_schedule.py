"""Audit the source-matched B200 control's scalar instruction schedule."""

from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CONTROL_SHA = "8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61"
WORKLOAD_ROWS = (7, 1, 32, 18, 539, 14521, 11949, 64)
CAPS = {1: (11, 12, 13, 7), 4: (27, 27, 30, 26), 8: (47, 48, 53, 50)}
# Hash the audited instruction and GPR liveness tables independently of cubin debug paths.
SCHEDULE_SHA = {
    1: "eda5afbc9f4300f72414f4856ef3dac5ca4fb2d09e265f2d95fdbbd4bc2bec68",
    4: "b40db9cb970f9ad922763a4c23c0e7add529504e10ce60ff056677f0daf36847",
    8: "b3e3bd3f49b1d9da82c18dfa4834e89b7bb67700c28340b9698c31eadd9e7269",
}
INSTRUCTION = re.compile(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*//\s*\|(.*?)\|")


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def compile_control(fn, rows, tail, scalar, warps, stages):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    signature = dict(x_ptr="*bf16", weight_ptr="*bf16", output_ptr="*bf16", batch_size="i32",
                     ROWS="constexpr", FEATURES="constexpr", HAS_TAIL="constexpr")
    constants = dict(ROWS=rows, FEATURES=512, HAS_TAIL=tail)
    attrs = {(index,): [["tt.divisibility", 16]] for index in range(3)}
    if scalar == "divisible16":
        attrs[(3,)] = [["tt.divisibility", 16]]
    elif scalar == "one":
        signature["batch_size"] = "constexpr"
        constants["batch_size"] = 1
    return triton.compile(ASTSource(fn, signature, constants, attrs),
                          target=GPUTarget("cuda", 100, 32),
                          options=dict(num_warps=warps, num_stages=stages))


def disassemble(path):
    output = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", path], text=True)
    instructions = []
    for line in output.splitlines():
        match = INSTRUCTION.match(line)
        if match:
            pc, code, live = match.groups()
            instructions.append((pc, " ".join(code.split()), live.strip()))
    return instructions


def audit_schedule(rows, instructions):
    codes = [code for _, code, _ in instructions]
    opcodes = [code.split()[int(code.startswith("@"))] for code in codes]
    loads = [i for i, code in enumerate(codes) if code.startswith("LDG.")]
    stores = [i for i, op in enumerate(opcodes) if op.startswith("STG.")]
    shuffles = [i for i, op in enumerate(opcodes) if op == "SHFL.BFLY"]
    barriers = [i for i, op in enumerate(opcodes) if op.startswith("BAR.SYNC")]
    inverse = opcodes.index("MUFU.RSQ")
    pack = opcodes.index("F2FP.BF16.F32.PACK_AB")
    square = opcodes.index("FMUL2")
    scale = opcodes.index("FMUL2", inverse + 1)
    check(square < shuffles[0] < inverse < scale < pack < stores[0], "scalar segment order")
    if rows == 1:
        _, weight = loads
        publish, combine = [i for i, op in enumerate(opcodes) if op == "STS"]
        read_warps, read_row = [i for i, op in enumerate(opcodes) if op == "LDS"]
        first_sync, second_sync = barriers
        first_weight_unpack = opcodes.index("PRMT", read_row + 1)
        check(square < weight < shuffles[0] < publish < first_sync < read_warps < combine
              < second_sync < read_row < first_weight_unpack < inverse, "single-row issue order")
        loads = [weight]
    else:
        first_weight, second_weight = loads
        check(not barriers and not any(op in ("STS", "LDS") for op in opcodes), "warp-local collective")
        check(first_weight < square, "early first weight load")
        if rows == 4:
            check(scale < second_weight < pack and len(shuffles) == 5, "four-row issue order")
        else:
            check(second_weight < shuffles[0] and len(shuffles) == 10, "eight-row issue order")
            offsets = [codes[i].split(", ")[-2] for i in shuffles]
            check(offsets == [f"0x{delta:x}" for delta in (16, 8, 4, 2, 1) for _ in range(2)],
                  "interleaved eight-row shuffle chains")
        check(len(stores) == rows // 2 and all(codes[i].startswith("@!") for i in stores[:-1])
              and codes[stores[-1] - 1].startswith("@P") and opcodes[stores[-1] - 1] == "EXIT",
              "tail predicates and destination stores")

    bounds = (0, shuffles[0], inverse, pack, stores[-1] + 1)
    # For these audited schedules, the pre-RSQ results of these opcodes
    # feed only the reduction. Activation operands still count toward the budget.
    pure_defs = {"FMUL2", "FFMA2", "FADD2", "FADD", "SHFL.BFLY", "LDS", "FFMA"}
    reduction_registers = set()
    peaks = []
    for begin, end in zip(bounds, bounds[1:]):
        peak = (-1, "")
        for i in range(begin, end):
            pc, _, live = instructions[i]
            total, _, flags = live.partition(" ")
            check(int(total) == sum(flag != " " for flag in flags), f"{pc} invalid GPR liveness")
            defines_reduction = i < inverse and opcodes[i] in pure_defs
            defs = {reg for reg, flag in enumerate(flags) if flag in "^x"}
            excluded = sum(
                (flag in ":v" and reg in reduction_registers)
                or (defines_reduction and (flag == "^" or (flag == "x" and reg in reduction_registers)))
                for reg, flag in enumerate(flags)
            )
            peak = max(peak, (int(total) - excluded, pc))
            reduction_registers.difference_update(defs)
            if defines_reduction:
                reduction_registers.update(defs)
        peaks.append(peak)
    def positions(indices):
        return ",".join(instructions[i][0] for i in indices) or "none"

    print(f"  A/B/C/D start={positions(bounds[:-1])} final-store={positions(stores[-1:])} "
          f"squares={positions([square])} weights={positions(loads)} "
          f"barriers={positions(barriers)} first-scale={positions([scale])}")
    for segment, (peak, pc), cap in zip("ABCD", peaks, CAPS[rows]):
        print(f"  {segment} non-reduction GPR peak={peak} at 0x{pc} cap={cap}")
        check(peak <= cap, f"segment {segment} GPR peak {peak} exceeds {cap}")


def main(tmp):
    check(sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == CONTROL_SHA,
          "kernel does not match official control 106855")
    sys.path.insert(0, str(ROOT))
    import kernel
    import triton

    tool_version = subprocess.check_output(["nvdisasm", "-V"], text=True).splitlines()[-2]
    print(f"Control 106855, B200 SOL 0.495198 (8/8), Triton {triton.__version__}, {tool_version}")
    specializations = defaultdict(list)
    for index, batch in enumerate(WORKLOAD_ROWS):
        rows, warps, stages = next(config[1:] for config in kernel._ROW_CONFIGS if batch <= config[0])
        scalar = "one" if batch == 1 else "divisible16" if batch % 16 == 0 else "ordinary"
        specializations[rows, batch % rows != 0, scalar, warps, stages].append(f"wl{index}")

    binaries = {}
    path = Path(tmp) / "audit.cubin"
    for (rows, tail, scalar, warps, stages), workloads in specializations.items():
        compiled = compile_control(kernel._rmsnorm, rows, tail, scalar, warps, stages)
        cubin = compiled.asm["cubin"]
        binaries.setdefault((rows, warps, stages, compiled.metadata.shared, cubin), []).extend(workloads)
        check(compiled.metadata.num_ctas == 1 and not getattr(compiled.metadata, "tmem_size", 0),
              "unexpected cluster or tensor memory")

    for (rows, warps, stages, dynamic_shared, cubin), workloads in binaries.items():
        path.write_bytes(cubin)
        resource_report = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
        resources = {key: int(value) for key, value in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)",
                                                                 resource_report)}
        instructions = disassemble(path)
        regs = resources["REG"]
        shared = resources["SHARED"] + dynamic_shared
        check(0 < regs <= 255 and warps * 32 <= 1024 and shared <= 48 * 1024, "B200 CTA limits")
        allocated_regs = ((regs * 32 + 255) // 256) * 256 * warps
        allocated_shared = max(((shared + 255) // 256) * 256, 1)
        resident = min(32, 64 // warps, 65536 // allocated_regs, (228 * 1024) // allocated_shared)
        spill_ops = re.search(r"\b(?:LDL|STL)(?:\.| )", "\n".join(code for _, code, _ in instructions))
        print(f"{','.join(sorted(workloads))} CUBIN={sha256(cubin).hexdigest()[:12]} rows/warps/stages="
              f"{rows}/{warps}/{stages} regs/thread={regs} shared/CTA={shared} ctas/SM<={resident} "
              f"stack/local bytes={resources['STACK']}/{resources['LOCAL']} local instructions={bool(spill_ops)}")
        check(resident > 0 and resources["STACK"] == resources["LOCAL"] == 0 and not spill_ops,
              "nonresident or spill footprint")
        canonical = "\n".join(f"{pc} {code} {live}" for pc, code, live in instructions)
        check(sha256(canonical.encode()).hexdigest() == SCHEDULE_SHA[rows], "unaudited B200 instruction schedule")
        audit_schedule(rows, instructions)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix=".rmsnorm-schedule-", dir=ROOT / "notes") as tmp:
        os.environ.update(TMPDIR=tmp, TRITON_CACHE_DIR=tmp, TRITON_ALWAYS_COMPILE="1")
        try:
            main(tmp)
        except Exception as error:
            print(f"{type(error).__name__}: {error}")
            print("PROBE FAIL max_diff=n/a")
            sys.exit(1)
