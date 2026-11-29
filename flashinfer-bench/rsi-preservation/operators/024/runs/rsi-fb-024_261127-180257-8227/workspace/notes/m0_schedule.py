"""Measure the accepted RMSNorm seed's CUDA launch and SASS schedule contracts."""

import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORKLOADS = (
    (6, "_rms_rows", (6, 4, 1), 8, (14, 9, 9, 5), (14, 9, 9, 5)),
    (1, "_rms_rows", (1, 4, 1), 8, (14, 9, 9, 5), (14, 9, 9, 5)),
    (34, "_rms_rows", (34, 4, 1), 4, (17, 12, 12, 8), (16, 12, 13, 7)),
    (79, "_rms_rows", (79, 2, 1), 4, (17, 19, 19, 12), (17, 19, 19, 12)),
    (16254, "_rms_stream", (8127, 1, 1), 8, (22, 25, 29, 25), (22, 25, 29, 25)),
    (12383, "_rms_stream", (6192, 1, 1), 8, (24, 26, 30, 21), (24, 26, 30, 21)),
    (64, "_rms_rows", (64, 2, 1), 4, (17, 19, 19, 12), (17, 19, 19, 12)),
)
SASS_LINE = re.compile(
    r"/\*([\da-f]+)\*/\s+(?:@!?\w+\s+)?([A-Z][\w.]*)([^;]*);\s*//\s*\|([^|]*)\|"
)


def sass_schedule(sass, family):
    instructions = []
    for line in sass.splitlines():
        match = SASS_LINE.search(line)
        if not match:
            continue
        pc, op, operands, gpr = match.groups()
        # The narrow GPR column starts with a four-character count field.
        # A pure assignment starts a new lifetime after this instruction.
        marks = gpr[4:]
        entry = {i for i, mark in enumerate(marks) if mark in ":vx"}
        uses = {i for i, mark in enumerate(marks) if mark in "vx"}
        writes = {i for i, mark in enumerate(marks) if mark in "^x"}
        instructions.append((pc, op, operands, entry, uses, writes))

    ops = [op for _, op, *_ in instructions]
    shuffle = next(i for i, op in enumerate(ops) if op.startswith("SHFL."))
    rsqrt = ops.index("MUFU.RSQ")
    packs = [i for i, op in enumerate(ops) if op.startswith("F2FP.BF16")]
    pack = packs[0]
    barriers = [i for i, op in enumerate(ops) if op.startswith("BAR.SYNC")]
    loads = [i for i, op in enumerate(ops) if op.startswith("LDG.")]
    stores = [i for i, op in enumerate(ops) if op.startswith("STG.")]
    reload = max(i for i, op in enumerate(ops[:rsqrt]) if op.startswith("LDS"))
    weight = loads[-1]
    weight_words = instructions[weight][5]
    weight_use = next(i for i in range(weight + 1, len(ops)) if instructions[i][4] & weight_words)
    scale_words = instructions[rsqrt][5]
    scale_use = next(i for i in range(rsqrt + 1, len(ops)) if instructions[i][4] & scale_words)
    spill = [op for op in ops if op.split(".")[0] in {"LDL", "STL"}]
    retires_pairs = all(not ((instructions[i][4] - instructions[i][5]) & instructions[i + 1][3])
                        for i in packs)

    peaks = [0] * 4
    peak_live = [None] * 4
    partials = set()
    for i, (pc, op, operands, entry, uses, writes) in enumerate(instructions[:stores[-1] + 1]):
        segment = sum(i >= boundary for boundary in (shuffle, rsqrt + 1, pack))
        live = entry - partials
        if len(live) > peaks[segment]:
            peaks[segment] = len(live)
            peak_live[segment] = (pc, sorted(live))
        if i >= rsqrt:
            partials.clear()
            continue
        operands = [operand.strip().replace(".reuse", "") for operand in operands.split(",")]
        square = op in {"FMUL", "FMUL2", "FFMA", "FFMA2"} and operands[1] == operands[2]
        propagated = op.split(".")[0] in {"FADD", "FADD2", "FMUL", "FMUL2", "SHFL"} and uses & partials
        partials.difference_update(writes)
        if square or propagated or op.startswith("LDS"):
            partials.update(writes)

    schedule = (len(barriers) == 2 and loads[-2] < shuffle < barriers[0]
                and barriers[1] < reload < rsqrt < scale_use < pack < stores[-1]
                and weight < weight_use and retires_pairs and not spill)
    if family == "_rms_rows":
        schedule &= shuffle < weight < barriers[0] and reload < weight_use < pack
    else:
        schedule &= scale_use < weight < weight_use < pack
    offsets = lambda indices: "/".join(instructions[i][0] for i in indices)
    order = (f"x={offsets(loads[:-1])} shfl={offsets([shuffle])} bar={offsets(barriers)} "
             f"lds={offsets([reload])} rsq={offsets([rsqrt])} scale={offsets([scale_use])} "
             f"weight={offsets([weight, weight_use])} pack={offsets([pack])} "
             f"store={offsets(stores)} retired_pairs={retires_pairs} spill={spill} "
             f"live_gprs_at_peaks={peak_live}")
    return tuple(peaks), bool(schedule), order


def inspect_binary(binary, scratch):
    cubin = binary.asm["cubin"]
    digest = hashlib.sha256(cubin).hexdigest()
    path = scratch / f"{digest}.cubin"
    path.write_bytes(cubin)
    sass = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", str(path)], text=True)
    target = f"sm_{binary.metadata.target.arch}a"
    peaks, schedule, order = sass_schedule(sass, binary.src.name)
    schedule &= bool(re.search(rf"\.target\s+{target}\b", sass))
    scratch_bytes = binary.metadata.shared
    schedule &= 0 < scratch_bytes <= 48 * 1024 and binary.metadata.num_ctas == 1
    schedule &= not getattr(binary.metadata, "tmem_size", 0)
    resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(path)], text=True)
    regs = int(re.search(r"\bREG:(\d+)", resources)[1])
    threads = binary.metadata.num_warps * binary.metadata.target.warp_size
    ctas_per_sm = min(65536 // (threads * (8 * math.ceil(regs / 8))),
                      (228 * 1024) // (256 * math.ceil(scratch_bytes / 256)),
                      2048 // threads, 32)
    schedule &= 0 < regs <= 255 and threads <= 1024 and ctas_per_sm >= 1
    print(f"FACT {target} cubin={digest} {order} shared={scratch_bytes} regs={regs} "
          f"cta_limit={ctas_per_sm} peak={peaks}", flush=True)
    return digest, peaks, schedule


def measure(scratch):
    import torch
    import triton
    from cupti import cupti
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas
    from triton.runtime import driver
    from kernel import _rms_rows, _rms_stream, run

    torch.cuda.init()
    device = driver.active.get_current_device()
    target = driver.active.get_current_target()
    offline_target = GPUTarget("cuda", 100, 32)
    assert target.backend == "cuda" and target.arch == 103, f"Expected B300, got {target}"
    seed = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    print(f"FACT seed={seed} Triton={triton.__version__}", flush=True)
    for tool in (get_ptxas(target.arch).path, "nvdisasm"):
        print(subprocess.check_output([tool, "--version"], text=True).strip(), flush=True)

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    launches = []
    functions = []

    def record_launch(metadata):
        functions.append(metadata.get()["function"])

    def complete(activities):
        for activity in activities:
            if activity.kind == kind:
                launches.append((activity.name, (activity.grid_x, activity.grid_y, activity.grid_z),
                                 (activity.block_x, activity.block_y, activity.block_z)))

    verified = {}
    verdicts = []
    cases = []
    columns = torch.arange(2048, device="cuda", dtype=torch.int32)[None, :]
    weights = ((columns[0] % 127 + 1).float() / 64).to(torch.bfloat16)
    hook = knobs.runtime.launch_enter_hook
    hook.add(record_launch)
    try:
        for wl, (batch, family, grid, warps, b200_cap, b300_cap) in enumerate(WORKLOADS):
            rows = torch.arange(batch, device="cuda", dtype=torch.int32)[:, None]
            sign = torch.where((columns + rows * 7) % 13 < 6, -1, 1)
            x = (sign * ((rows % 7 + 1).float() / 2)).to(torch.bfloat16)
            y = torch.full_like(x, float("nan"))
            torch.cuda.synchronize()
            launches.clear()
            functions.clear()

            cupti.activity_enable(kind)
            try:
                if wl == 0:
                    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
                run(x, weights, y)
                torch.cuda.synchronize()
                cupti.activity_flush_all(0)
            finally:
                cupti.activity_disable(kind)
            expected_block = (32 * warps, 1, 1)
            launch_ok = len(launches) == len(functions) == 1 and any(
                family in name and got_grid == grid and block == expected_block
                for name, got_grid, block in launches
            )
            print(f"FACT wl{wl} synchronized batch={batch} launches={launches}", flush=True)

            # Every row has constant absolute activation >= 0.5. Epsilon changes
            # the scale by at most 2e-6, so BF16 rounding gives exactly signed W.
            expected = (sign * weights[None, :]).to(torch.bfloat16)
            max_diff = (y.float() - expected.float()).abs().amax().item()
            verdicts.append((math.isfinite(max_diff) and max_diff == 0, max_diff))
            if not launch_ok:
                verdicts.append((False, "n/a"))
                continue

            jit = _rms_rows if family == "_rms_rows" else _rms_stream
            live = next(binary for binary in jit.device_caches[device][0].values()
                        if binary.function == functions[0])
            if live.hash not in verified:
                options = {name: getattr(live.metadata, name) for name in (
                    "num_warps", "num_ctas", "num_stages", "enable_fp_fusion",
                )}
                cross = triton.compile(live.src, target=offline_target, options=options)
                verified[live.hash] = (inspect_binary(cross, scratch), inspect_binary(live, scratch))
            (b200_hash, b200, b200_ok), (b300_hash, b300, b300_ok) = verified[live.hash]
            # Record compiler differences against the seed readings. Their caps
            # constrain future candidates in a priced reopen.
            delta = tuple(tuple(actual - cap for actual, cap in zip(peaks, caps))
                          for peaks, caps in ((b200, b200_cap), (b300, b300_cap)))
            verdicts.append((b200_ok and b300_ok, "n/a"))
            cases.append(f"wl{wl} B200 {b200_hash[:12]} {b200} B300 {b300_hash[:12]} {b300} delta={delta}")
    finally:
        hook.remove(record_launch)
        cupti.finalize()

    print(f"FACT seed={seed}")
    for case in cases:
        print(f"FACT {case}")
    for ok, diff in verdicts:
        print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff={diff}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        temporary = Path(directory)
        tempfile.tempdir = directory
        os.environ["TRITON_CACHE_DIR"] = str(temporary / "cache")
        os.environ["CUDA_CACHE_PATH"] = str(temporary / "cuda-cache")
        if ptxas := shutil.which("ptxas"):
            os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = ptxas
        measure(temporary)
