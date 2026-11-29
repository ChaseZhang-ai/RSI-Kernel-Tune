"""Check the inherited long attention pipeline on the three card scopes."""

import csv
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple


# The executable section fingerprints bind the wait audit and the SASS rules
# below to the audited code, independently of paths in the cubin's debug data.
class Scope(NamedTuple):
    cubin_prefix: str
    text_prefix: str
    resources: tuple
    boundaries: tuple
    barrier_pcs: tuple
    limits: tuple | None


SCOPES = {
    "wl14": Scope("ecf9ae760d03", "cbc3a69430c274f34bdb474f",
                  (296, 256, 98620, 256, 255, 0),
                  (0x2a90, 0x4e00, 0x5790, 0x5ad0, 0x83d0),
                  (0x0890, 0x13f0, 0x1670, 0x1680, 0x1920), (5.96875, 4.048)),
    "wl4": Scope("7e694d875aca", "798eef8d9a2430ea6df7d814",
                 (4196, 256, 164156, 512, 255, 16),
                 (0x3610, 0x78e0, 0x8290, 0x8850, 0xb190),
                 (0x08b0, 0x11c0, 0x1650, 0x1660, 0x1a50), (2.5125, 19.58)),
    "wl5": Scope("0c373c6d0dbc", "d7ba6ffc66ef62bb55d9a587",
                 (3164, 256, 164156, 512, 255, 16),
                 (0x31e0, 0x74c0, 0x7e70, 0x8430, 0xad70),
                 (0x08b0, 0x11c0, 0x1650, 0x1660, 0x1a50), None),
}
CAPS = {
    256: ((95, 95), (207, 207), (79, 79), (137, 137)),
    512: ((154, 159), (252, 267), (135, 139), (133, 134)),
}
METRICS = (
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)
CALLS = 8
SASS = re.compile(r"/\*([\da-f]+)\*/\s+(?:(@\S+)\s+)?([\w.]+)\s*([^;]*);")
REGISTER = re.compile(r"\bR(\d+)(?:\.(64|128))?\b")
LOCAL = re.compile(r"\[R1(?:\+0x([\da-f]+))?\]")
BRANCH = re.compile(r"`\(([\w.]+)\)")
GPR_MASK = (1 << 256) - 1


def register_words(operand, width=1):
    words = 0
    for reg, explicit_width in REGISTER.findall(operand):
        size = max(width, int(explicit_width) // 32) if explicit_width else width
        words |= ((1 << size) - 1) << int(reg)
    return words


def operand_words(operands):
    words = 0
    for operand in operands:
        words |= register_words(operand)
    return words


def local_word(operand):
    match = LOCAL.fullmatch(operand)
    if match is None:
        raise ValueError(f"Unrecognized local address {operand}")
    return 1 << (256 + int(match[1] or "0", 16) // 4)


def def_use(pred, opcode, operands):
    base = opcode.split(".")[0]
    if base in {"BRA", "BSSY", "BSYNC", "RET", "CALL", "EXIT", "NOP", "MEMBAR",
                "WARPSYNC", "BAR", "DEPBAR", "FENCE", "BPT", "YIELD"}:
        return 0, 0
    if base == "STTM":
        return 0, register_words(operands[1], int(opcode.split(".x")[1]))
    if base in {"STG", "STS"}:
        width = 4 if opcode.endswith(".128") else 2 if opcode.endswith(".64") else 1
        return 0, register_words(operands[0]) | register_words(operands[1], width)
    if base == "STL":
        definitions, uses = local_word(operands[0]), operand_words(operands)
    elif base == "LDL":
        definitions = register_words(operands[0])
        uses = register_words(operands[1]) | local_word(operands[1])
    elif base == "LDTM":
        definitions = register_words(operands[0], int(opcode.split(".x")[1]))
        uses = 0
    else:
        destination = 1 if base == "SHFL" else 0
        wide = opcode.startswith("IMAD.WIDE") or opcode in {"LDC.64", "LDS.64", "LDG.E.64"}
        definitions = register_words(operands[destination], 2 if wide else 1)
        uses = operand_words(operands[destination + 1:])
    return (0 if pred else definitions), uses


def live_peaks(sass, boundaries):
    instructions, labels, pending = [], {}, []
    for line in sass.splitlines():
        if re.fullmatch(r"[\w.]+:", line.strip()):
            pending.append(line.strip()[:-1])
        if match := SASS.search(line):
            pc, pred, opcode, operands = match.groups()
            labels.update((name, len(instructions)) for name in pending)
            pending.clear()
            instructions.append((int(pc, 16), pred, opcode, operands.strip().split(", ")))

    successors, words = [], []
    for index, (_, pred, opcode, operands) in enumerate(instructions):
        base = opcode.split(".")[0]
        edges = [index + 1] if index + 1 < len(instructions) else []
        if base == "BRA":
            target = labels[BRANCH.search(operands[-1])[1]]
            edges = edges + [target] if pred or len(operands) > 1 else [target]
        elif base in {"EXIT", "RET"} and not pred:
            edges = []
        successors.append(edges)
        words.append(def_use(pred, opcode, operands))

    # Iterate through the loop back edges. A predicated write preserves the
    # incoming value on lanes where it does not execute.
    live = [0] * len(instructions)
    changed = True
    while changed:
        changed = False
        for index in range(len(live) - 1, -1, -1):
            outgoing = 0
            for successor in successors[index]:
                outgoing |= live[successor]
            definitions, uses = words[index]
            incoming = uses | (outgoing & ~definitions)
            if incoming != live[index]:
                live[index] = incoming
                changed = True

    peaks = []
    for begin, end in zip(boundaries, boundaries[1:]):
        segment = [(bits & GPR_MASK, bits, pc)
                   for (pc, *_), bits in zip(instructions, live) if begin <= pc < end]
        registers = max(bits.bit_count() for bits, _, _ in segment)
        _, combined, pc = max(segment, key=lambda row: row[1].bit_count())
        local = max((bits >> 256).bit_count() for _, bits, _ in segment)
        peaks.append((registers, combined.bit_count(), pc, local))
    return peaks, {pc: opcode for pc, _, opcode, _ in instructions}


def inspect_binary(cubin, scope, directory):
    with TemporaryDirectory(dir=directory) as scratch:
        path = Path(scratch) / "long.cubin"
        path.write_bytes(cubin)
        digest = sha256(cubin).hexdigest()
        section = subprocess.check_output(
            ["readelf", "-x", ".text._gluon_long", str(path)], text=True)
        text_bytes = bytes.fromhex(" ".join(
            " ".join(row.split()[1:5]) for row in section.splitlines()
            if row.lstrip().startswith("0x")))
        text_digest = sha256(text_bytes).hexdigest()
        matches = digest.startswith(scope.cubin_prefix) or text_digest.startswith(scope.text_prefix)
        evidence = {"cubin": digest[:12], "text": text_digest[:24], "matches": matches}
        if not matches:
            return evidence
        sass = subprocess.check_output(["nvdisasm", "-c", str(path)], text=True)

    peaks, instructions = live_peaks(sass, scope.boundaries)
    # The first PC is the supply slot-free wait. The four commit PCs hand
    # off QK(t), PV(t-1), its ring slot, and the final PV, respectively.
    commit_ops = tuple(instructions[pc] for pc in scope.barrier_pcs)
    wait_ops = tuple(instructions[scope.boundaries[i]] for i in (0, 1, 3))
    evidence["waits"] = (commit_ops == ("SYNCS.PHASECHK.TRANS64.TRYWAIT",) + ("UTCBAR",) * 4
                         and wait_ops == ("SYNCS.PHASECHK.TRANS64.TRYWAIT",) * 3)
    evidence["peaks"] = peaks
    return evidence


def launch_scope(name):
    from whole_card_smoke import card, kernel, observe_launch, random, torch

    scope = SCOPES[name]
    problem = card.load_problem()
    if card.apply_workload_scope(problem)["rep"] != name:
        raise ValueError(f"Wrong profile scope for {name}")
    card._apply_b200_memory_cap()
    torch.manual_seed(card.SOL_SEED)
    random.seed(card.SOL_SEED)
    device = torch.device("cuda")
    inputs = card.gen_inputs(problem, device)
    outputs = card.allocate_outputs(problem, device)
    launches = []
    with observe_launch("_gluon_long", launches):
        kernel.run(*inputs, *outputs)
    for _ in range(2):
        kernel.run(*inputs, *outputs)
    torch.cuda.synchronize(device)
    torch.cuda.profiler.start()
    for _ in range(CALLS):
        kernel.run(*inputs, *outputs)
    torch.cuda.synchronize(device)
    torch.cuda.profiler.stop()

    _, grid, compiled = launches.pop()
    if launches:
        raise RuntimeError(f"{name} dispatched multiple long kernels")
    meta = compiled.metadata
    props = torch.cuda.get_device_properties(device)
    resources = (math.prod(grid), meta.num_warps * props.warp_size,
                 meta.shared, meta.tmem_size, compiled.n_regs, compiled.n_spills)
    evidence = inspect_binary(compiled.asm["cubin"], scope, Path(__file__).resolve().parent)
    evidence["resources"] = resources
    print("BINARY " + json.dumps(evidence), flush=True)


def profile(name):
    env = {**os.environ, "FK_LB_WORKLOAD_SCOPE": name}
    result = subprocess.run(
        ["ncu", "--csv", "--target-processes", "all", "--profile-from-start", "off",
         "--launch-count", "24", "--metrics", ",".join(METRICS),
         sys.executable, "-B", str(Path(__file__).resolve()), "--scope", name],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = result.stdout.splitlines()
    evidence = next((json.loads(line[7:]) for line in lines if line.startswith("BINARY ")), None)
    if result.returncode or evidence is None:
        raise RuntimeError(f"{name} failed to complete:\n" + "\n".join(lines[-14:]))

    header = next(index for index, line in enumerate(lines)
                  if '"Metric Name"' in line and '"Metric Value"' in line)
    readings = {metric: [] for metric in METRICS}
    for row in csv.DictReader(lines[header:]):
        metric = row.get("Metric Name")
        if metric in readings and "_gluon_long" in row.get("Kernel Name", ""):
            readings[metric].append(float(row["Metric Value"].replace(",", "")))
    if any(len(values) != CALLS or not all(map(math.isfinite, values))
           for values in readings.values()):
        raise RuntimeError(f"{name} missing NCU metrics: {readings}")
    return evidence, tuple(median(readings[metric]) for metric in METRICS)


def main():
    passed = True
    for name, scope in SCOPES.items():
        evidence, (barrier, tensor, local_ld, local_st) = profile(name)
        observed = tuple(evidence["resources"])
        caps = CAPS[scope.resources[3]]
        peaks = evidence.get("peaks", [])
        live_ok = len(peaks) == len(caps) and all(
            regs <= reg_cap and combined <= combined_cap
            for (regs, combined, _, _), (reg_cap, combined_cap) in zip(peaks, caps))
        profile_ok = scope.limits is None or (barrier <= scope.limits[0] and tensor >= scope.limits[1])
        profile_ok = profile_ok and (scope.resources[-1] > 0 or local_ld == local_st == 0)
        passed &= (evidence.get("waits", False) and live_ok and profile_ok
                   and observed[:-1] == scope.resources[:-1] and observed[-1] <= scope.resources[-1])
        print(f"{name} cubin={evidence['cubin']} text={evidence['text']} match={evidence['matches']} "
              f"cta/threads/smem/tmem/regs/spill={observed} "
              f"stall_barrier={barrier:g} tensor_pct={tensor:g} local_ld/st={local_ld:g}/{local_st:g}")
        if evidence.get("waits"):
            wait_pcs = [hex(scope.boundaries[i]) for i in (0, 1, 3)]
            print(f"  SASS waits QK(t)/PV(t-1)/final PV={','.join(wait_pcs)}; "
                  f"slot wait and QK/PV/slot/final commits="
                  f"{','.join(hex(pc) for pc in scope.barrier_pcs)}")
        print("  normalize/rescale/pack/drain (register/combined peaks in words): "
              + " ".join(f"{gpr}/{total}@{pc:#x}[max_local={local}]"
                         for gpr, total, pc, local in peaks), flush=True)
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--scope":
        launch_scope(sys.argv[2])
    else:
        main()
