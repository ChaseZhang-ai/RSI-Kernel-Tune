"""Price D1.1 on the aligned wl3 descriptor route with cold paired CUPTI spans."""

import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from m0_segment_probe import METRICS, NCU_TIMEOUT_SECONDS, cuda_tool, digest, read_ncu
from m0_smoke import CARD_ROWS, K, N, ROOT, SEED_SHA256, capture_kernels


BASELINE = 4
DEPTHS = (BASELINE, 2, 3, 5)
M = CARD_ROWS[3]
TM, TN, TK, WARPS = 32, 64, 128, 4
WORKERS = ((M + TM - 1) // TM) * (N // TN)
REPEATS, PAIRS_PER_REPEAT, WARMUP = 5, 10, 10
SSA = r"%[\w.]+(?:#\d+)?"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stage_schedule(ttgir):
    """Trace each steady-state TMA destination and MMA operand to its ring."""
    lines = ttgir.splitlines()
    loops = []
    for start, header in enumerate(lines):
        if "scf.for " not in header or not header.rstrip().endswith("{"):
            continue
        indent = len(header) - len(header.lstrip())
        end = next(i for i in range(start + 1, len(lines))
                   if lines[i].startswith(" " * indent + "}"))
        body = lines[start + 1:end]
        if any("ttng.tc_gen5_mma " in line for line in body):
            loops.append((start, header, body))
    require(loops, "no tcgen05 loop")
    start, header, body = loops[-1]
    definitions = {
        match[1]: line.strip()
        for line in lines
        if (match := re.match(rf"\s*({SSA})\s*=", line))
    }

    def ring(value, shape, element):
        line = definitions[value]
        match = re.search(rf"ttg.memdesc_(?:index|subview) ({SSA})\[({SSA})", line)
        require(match is not None, f"cannot trace shared-memory slot: {line}")
        base, slot = match.groups()
        allocation = definitions[base]
        depth = re.search(rf"local_alloc.*!ttg.memdesc<(\d+)x{shape}x{element}\b", allocation)
        require(depth is not None, f"unexpected ring allocation: {allocation}")
        return base, slot, int(depth[1])

    copy_re = (
        rf"async_tma_copy_global_to_local ({SSA})\[[^,]+,\s*({SSA})\]\s+"
        rf"({SSA}),\s*({SSA}),"
    )
    copies = [m.groups() for line in body if (m := re.search(copy_re, line))]
    require(len(copies) == 2, "steady state does not issue exactly one descriptor pair")
    (_, ka, a_dst, a_ready), (_, kb, b_dst, b_ready) = copies
    require(ka == kb and a_ready == b_ready, "descriptor pair disagrees on K or barrier")
    require(re.search(r"arith\.(?:muli .*%c128|shli .*%c7)_i32\b", definitions[ka]) is not None,
            "pipeline does not advance in 128-wide K tiles")
    supply_a = ring(a_dst, f"{TM}x{TK}", "f16")
    supply_b = ring(b_dst, f"{TN}x{TK}", "f16")
    supply_barrier = ring(a_ready, "1", "i64")
    require(len({r[1:] for r in (supply_a, supply_b, supply_barrier)}) == 1,
            "TMA operands and completion barrier use different ring slots")
    depth = supply_a[2]

    mma_re = rf"ttng.tc_gen5_mma ({SSA}),\s*({SSA}),\s*({SSA}),"
    mmas = [(i, m.groups()) for i, line in enumerate(body) if (m := re.search(mma_re, line))]
    require(len(mmas) == 1, "steady state does not consume exactly one descriptor pair")
    mma_index, (b_operand, a_transposed, _) = mmas[0]
    transpose = re.search(rf"ttg.memdesc_trans ({SSA})\b", definitions[a_transposed])
    require(transpose is not None, "MMA did not consume the transposed activation tile")
    consume_a = ring(transpose[1], f"{TM}x{TK}", "f16")
    consume_b = ring(b_operand, f"{TN}x{TK}", "f16")
    require(consume_a[::2] == supply_a[::2] and consume_b[::2] == supply_b[::2],
            "TMA and MMA access different operand rings")
    require(consume_a[1] == consume_b[1], "MMA reads different slots for A and B")
    wait_values = [
        match[1] for line in body[:mma_index]
        if (match := re.search(rf"ttng.wait_barrier ({SSA}),", line))
    ]
    require(any(ring(value, "1", "i64") == (supply_barrier[0], consume_a[1], depth)
                for value in wait_values
                if supply_barrier[0] + "[" in definitions.get(value, "")),
            "MMA does not wait for the TMA completion of its own slot")

    # Verify every slot is primed by one pair for the same K slice before
    # cyclic reuse. This distinguishes occupied stage slots from capacity.
    primed = {}
    for line in lines[:start]:
        match = re.search(copy_re, line)
        if match:
            _, k, destination, ready = match.groups()
            for base, shape in ((supply_a[0], f"{TM}x{TK}"), (supply_b[0], f"{TN}x{TK}")):
                if base + "[" in definitions[destination]:
                    _, slot, _ = ring(destination, shape, "f16")
                    primed.setdefault(slot, []).append((base, k, ready))
    slots = {f"%c{i}_i32" for i in range(depth)}
    require(primed.keys() == slots, f"only these operand slots were primed: {primed}")
    for i in range(depth):
        entries = primed[f"%c{i}_i32"]
        require({base for base, _, _ in entries} == {supply_a[0], supply_b[0]}
                and len(entries) == 2
                and {k for _, k, _ in entries} == {f"%c{i * TK}_i32"}
                and len({ready for _, _, ready in entries}) == 1,
                f"unexpected prologue pair for slot {i}: {entries}")

    evidence = [header.strip(), *(definitions[r[0]] for r in (supply_a, supply_b, supply_barrier))]
    evidence += [line.strip() for line in body if any(
        item in line for item in ("arith.muli", "memdesc_index", "memdesc_subview",
                                  "wait_barrier", "barrier_expect",
                                  "tc_gen5_mma", "async_tma_copy_global_to_local")
    )]
    return depth, evidence


def report_instructions(directory, depth, binary):
    image = directory / f"stage{depth}.cubin"
    image.write_bytes(binary.asm["cubin"])
    sass = subprocess.check_output([cuda_tool("nvdisasm"), "-c", "-hex", str(image)], text=True)
    for opcode in ("UTMALDG", "SYNCS.PHASECHK", "UTCHMMA", "UTMASTG"):
        sites = [line.strip() for line in sass.splitlines() if opcode in line]
        if sites:
            print(f"  sass_opcode={opcode} static_sites={len(sites)} "
                  f"first={sites[0]} last={sites[-1]}")


def launch(depth, tensors):
    from kernel import TmaDescriptor, _tma_gemm

    a, b, c = tensors
    return _tma_gemm[(WORKERS,)](
        TmaDescriptor.from_tensor(a, [TM, TK]),
        TmaDescriptor.from_tensor(b, [TN, TK]),
        TmaDescriptor.from_tensor(c, [TM, TN]),
        c, M, TM, TN, TK, WORKERS, True, True, num_warps=WARPS, num_stages=depth,
    )


def operands(torch):
    torch.manual_seed(701)
    options = dict(device="cuda", dtype=torch.float16)
    return torch.randn((M, K), **options), torch.randn((N, K), **options), torch.empty((M, N), **options)


def profile_child(directory, depths):
    import torch

    tensors = operands(torch)
    binaries = {}
    for depth in depths:
        compiled = launch(depth, tensors)
        torch.cuda.synchronize()
        binaries[depth] = digest(compiled.asm["cubin"])
    (directory / "ncu_binaries.json").write_text(json.dumps(binaries))
    torch.cuda.profiler.start()
    try:
        for depth in depths:
            launch(depth, tensors)
            torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


def measure(torch, compiled, tensors):
    from cupti import cupti
    from eval.leaderboard import _Shifted, _flush_buffer, _reset_persisting_l2

    candidates = [depth for depth in DEPTHS[1:] if depth in compiled]
    total = WARMUP * len(compiled) + 2 * REPEATS * PAIRS_PER_REPEAT * len(candidates)
    shifted = _Shifted(list(tensors[:2]), total, seed=701)
    flush = _flush_buffer("cuda")
    _reset_persisting_l2()

    def prepare():
        a, b = shifted.next()
        flush.zero_()
        return a, b, tensors[2]

    for _ in range(WARMUP):
        for depth in compiled:
            launch(depth, prepare())
    torch.cuda.synchronize()

    windows = []
    with capture_kernels(cupti) as activities:
        for repeat in range(REPEATS):
            order = candidates if repeat % 2 == 0 else candidates[::-1]
            for pair in range(PAIRS_PER_REPEAT):
                for trial in order:
                    sides = (BASELINE, trial) if (repeat + pair) % 2 == 0 else (trial, BASELINE)
                    for depth in sides:
                        args = prepare()
                        start = cupti.get_timestamp()
                        launch(depth, args)
                        torch.cuda.synchronize()
                        windows.append((repeat, pair, trial, depth, start, cupti.get_timestamp()))

    timing = {}
    symbol = compiled[BASELINE].name
    kernel_acts = sorted((s, e) for s, e, name in activities if symbol in name)
    require(len(kernel_acts) == len(windows), f"CUPTI saw {len(kernel_acts)} launches for "
            f"{len(windows)} calls; kernel names={sorted({name for _, _, name in activities})}")
    for (rep, pair, trial, depth, start, end), (first, last) in zip(windows, kernel_acts, strict=True):
        require(start <= first < last <= end, "CUPTI launch fell outside its paired window")
        timing[rep, pair, trial, depth] = (last - first) / 1000.0
    return timing


def spills(directory, compiled):
    report = directory / "ncu.csv"
    command = [
        cuda_tool("ncu"), "--profile-from-start", "off", "--clock-control", "none",
        "--metrics", ",".join(METRICS), "--csv", "--page", "raw",
        "--print-kernel-base", "mangled", "--log-file", str(report),
        sys.executable, str(Path(__file__).resolve()), "--ncu-child", str(directory),
        *(str(depth) for depth in compiled),
    ]
    result = subprocess.run(command, cwd=ROOT, timeout=NCU_TIMEOUT_SECONDS)
    if result.returncode and report.exists():
        print(report.read_text()[-4000:], flush=True)
    result.check_returncode()
    images = json.loads((directory / "ncu_binaries.json").read_text())
    readings = read_ncu(report)
    require(len(readings) == len(compiled), "NCU launch count differs from compiled candidate count")
    counters = {}
    for (depth, binary), (symbol, metrics) in zip(compiled.items(), readings, strict=True):
        require(symbol == binary.name and images[str(depth)] == digest(binary.asm["cubin"]),
                f"NCU and CUPTI compiled different depth-{depth} binaries")
        counters[depth] = metrics
    return counters


def rank(timing, stages, counters, compiled):
    baseline_loads, baseline_stores = counters[BASELINE][1:]
    print(f"baseline_requested={BASELINE} realized={stages[BASELINE]} "
          f"ncu_spill_load_sectors={baseline_loads} ncu_spill_store_sectors={baseline_stores}")
    gains = {}
    for depth in DEPTHS[1:]:
        if depth not in compiled:
            continue
        paired = [
            [(timing[rep, pair, depth, BASELINE], timing[rep, pair, depth, depth])
             for pair in range(PAIRS_PER_REPEAT)]
            for rep in range(REPEATS)
        ]
        baseline = [median(a for a, _ in row) for row in paired]
        candidate = [median(b for _, b in row) for row in paired]
        delta = [median(a - b for a, b in row) for row in paired]
        gain = median(delta)
        noise = max(max(abs(x - gain) for x in delta), 0.01 * median(baseline))
        regs, loads, stores = counters[depth]
        slots_delta = stages.get(depth, stages[BASELINE]) - stages[BASELINE]
        eligible = (slots_delta * (depth - BASELINE) > 0
                    and loads <= baseline_loads and stores <= baseline_stores)
        if eligible and gain > noise:
            gains[depth] = gain
        print(f"candidate_requested={depth} realized={stages.get(depth)} slot_delta={slots_delta} "
              f"registers={regs} ncu_spill_load_sectors={loads} ncu_spill_store_sectors={stores} "
              f"baseline_us={baseline} candidate_us={candidate} paired_gain_us={delta} "
              f"median_gain_us={gain:.3f} noise_us={noise:.3f} mechanism_and_spill_eligible={eligible}")
    selected = max(gains, key=gains.get) if gains else BASELINE
    print(f"recommend_depth={selected}", flush=True)


def main():
    source = digest((ROOT / "kernel.py").read_bytes())
    require(source == SEED_SHA256, f"unexpected M0 kernel source {source}")
    clock = os.environ.get("LB_CLOCK_STATE", "")
    require(clock.startswith("locked sm=1500 mem=3996 "), f"board clock lock missing: {clock!r}")
    with TemporaryDirectory(prefix=".d1-stage-", dir=ROOT) as scratch:
        directory = Path(scratch)
        os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
        import torch
        from triton.compiler.errors import CompilationError
        from triton.runtime.errors import OutOfResources

        device = torch.cuda.get_device_name()
        require("B200" in device, f"paired pricing requires B200, received {device}")
        print(f"workload=wl3 M={M} N={N} K={K} device={device} clocks={clock!r} "
              f"job={os.environ.get('SLURM_JOB_ID', os.environ.get('JOB_ID', 'see-driver-log'))}",
              flush=True)
        tensors = operands(torch)
        compiled, stages = {}, {}
        for depth in DEPTHS:
            print(f"warm_compile_launch requested_depth={depth}", flush=True)
            try:
                binary = launch(depth, tensors)
                torch.cuda.synchronize()
            except (CompilationError, OutOfResources) as error:
                print(f"candidate_build_error requested_depth={depth}: {error}", flush=True)
                if depth == BASELINE:
                    raise
                continue
            compiled[depth] = binary
            print(f"requested_depth={depth} cubin_sha256={digest(binary.asm['cubin'])} "
                  f"smem_bytes={binary.metadata.shared}", flush=True)
            try:
                realized, evidence = stage_schedule(binary.asm["ttgir"])
            except (KeyError, StopIteration, ValueError) as error:
                print(f"stage_granularity_unverified requested_depth={depth}: {error}", flush=True)
                if depth == BASELINE:
                    print("PROBE FAIL max_diff=n/a", flush=True)
                    return
                continue
            stages[depth] = realized
            print(f"requested_depth={depth} realized_depth={realized} "
                  f"reduction_k_per_slot={TK} slots={list(range(realized))}")
            for line in evidence:
                print("  " + line)
            report_instructions(directory, depth, binary)

        require(len(compiled) > 1, "no alternative depth ran")
        timing = measure(torch, compiled, tensors)
        counters = spills(directory, compiled)
        print(f"paired_summary workload=wl3 M={M} source_sha256={source} device={device} clocks={clock}")
        for depth, binary in compiled.items():
            print(f"requested_depth={depth} realized_depth={stages.get(depth)} "
                  f"cubin_sha256={digest(binary.asm['cubin'])} smem_bytes={binary.metadata.shared}")
        rank(timing, stages, counters, compiled)
        verdict = "PASS" if any(depth != BASELINE and stages[depth] != stages[BASELINE]
                                for depth in stages) else "FAIL"
        print(f"PROBE {verdict} max_diff=n/a", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    if len(sys.argv) > 1 and sys.argv[1] == "--ncu-child":
        profile_child(Path(sys.argv[2]), [int(arg) for arg in sys.argv[3:]])
    else:
        main()
