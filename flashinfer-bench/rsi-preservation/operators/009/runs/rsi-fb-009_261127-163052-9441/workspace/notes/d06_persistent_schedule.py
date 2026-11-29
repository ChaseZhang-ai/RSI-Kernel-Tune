"""Qualify the exact D0.6 schedule on the three persistent card configurations."""

import csv
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASH = "ec3b9268e2affbdd9b09eb7d937ba636e2ed7a2af15849d2d1218c5af426b964"
TARGET_SMS = 148
# M, tile N, ring stages, store width, grid, compiled dynamic shared bytes, tensor floor.
CASES = {
    "wl14": (289, 128, 5, 64, 120, 180356, 20.09),
    "wl18": (492, 256, 4, 128, 80, 229476, 20.97),
    "wl7": (16294, 256, 4, 32, TARGET_SMS, 204900, 74.29),
}
SEGMENTS = ("supply", "mma", "slot_wait", "convert", "stage_issue", "final_wait")
BOUNDS = {
    "wl14": ((5, 23), (4, 39), (21, 9), (42, 13), (41, 13), (1, 1)),
    "wl18": ((5, 23), (4, 40), (11, 15), (72, 19), (70, 19), (1, 1)),
    "wl7": ((5, 23), (4, 40), (20, 10), (30, 16), (28, 16), (1, 1)),
}
METRICS = {
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed": "tensor",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum": "spill_ld",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum": "spill_st",
    "launch__shared_mem_per_block_static": "static",
    "launch__shared_mem_per_block_dynamic": "dynamic",
}
SASS = re.compile(r"\s*/\*([0-9a-f]+)\*/\s+(.*?);")
SSA = r"%[\w]+"
SENTINEL = -4096


def run_tool(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=120)


def get_elf_sections(binary):
    assert binary[:6] == b"\x7fELF\x02\x01"
    offset = struct.unpack_from("<Q", binary, 40)[0]
    size, count, strings_idx = struct.unpack_from("<HHH", binary, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", binary, offset + i * size) for i in range(count)]
    _, _, _, _, str_offset, str_size, *_ = headers[strings_idx]
    strings = binary[str_offset:str_offset + str_size]
    return {
        strings[name:].split(b"\0", 1)[0].decode(): (start, length)
        for name, _, _, _, start, length, *_ in headers
    }


def sass_records(disassembly):
    lineno = 0
    for line in disassembly.splitlines():
        if match := re.search(r'//## File ".*kernel.py", line (\d+)', line):
            lineno = int(match[1])
        if match := SASS.match(line):
            yield int(match[1], 16), match[2].strip(), lineno, line


def live_records(cubin, binary, disassembly):
    commands = list(sass_records(disassembly))
    try:
        live = run_tool("nvdisasm", "-c", "-lrm", "narrow", str(cubin))
    except subprocess.CalledProcessError as exc:
        if "Invalid register count : '255'" not in exc.output:
            raise
        # nvdisasm 13.1 rejects the warp-specialized kernel's 255 in liveness mode.
        # Use an analysis-only metadata copy and confirm every decoded instruction.
        patched = bytearray(binary)
        sections = get_elf_sections(binary)
        for name in (".nv.info", ".nv.merc.nv.info"):
            if name not in sections:
                continue
            start, length = sections[name]
            records = re.finditer(rb"\x04\x2f\x08\x00....\xff\x00\x00\x00", binary[start:start + length], re.S)
            for match in records:
                struct.pack_into("<I", patched, start + match.start() + 8, 254)
        analysis = cubin.with_suffix(".analysis.cubin")
        analysis.write_bytes(patched)
        original = [(pc, op) for pc, op, _, _ in sass_records(run_tool("nvdisasm", "-c", str(cubin)))]
        decoded = [(pc, op) for pc, op, _, _ in sass_records(run_tool("nvdisasm", "-c", str(analysis)))]
        assert decoded == original
        live = run_tool("nvdisasm", "-c", "-lrm", "narrow", str(analysis))
    counts = {pc: (op, line) for pc, op, _, line in sass_records(live) if "// |" in line}
    for pc, op, lineno, _ in commands:
        if pc not in counts:
            continue
        matching_op, line = counts[pc]
        assert matching_op == op, (pc, op, matching_op)
        gp, _, uniform, _ = line.split("// |", 1)[1].split("|")[:4]
        regs = {index for index, marker in enumerate(gp[5:]) if marker in ":^vx"}
        assert len(regs) == int(gp[:4].strip() or 0), (pc, gp)
        yield pc, op, lineno, regs, int(uniform[:4].strip() or 0)


def ir_contract(ir, bn, stages, part):
    default_at = ir.index("    default {")
    supply_at = ir.index("    partition0(")
    mma_at = ir.index("    partition1(")
    setup, store = ir[:default_at], ir[default_at:supply_at]
    supply, mma = ir[supply_at:mma_at], ir[mma_at:]
    captures = re.search(r"ttg\.warp_specialize\(([^)]*)\)", setup)[1].split(", ")
    assert len(captures) == 11
    _, _, _, _, _, ready, freed, _, acc, done, released = captures
    assert f"{stages}x128x64xf16" in setup and f"{stages}x{bn}x64xf16" in setup
    assert f"2x128x{bn}xf32" in setup
    for barrier, depth in ((ready, stages), (freed, stages), (done, 2), (released, 2)):
        indices = re.findall(rf"({SSA}) = ttg.memdesc_index {re.escape(barrier)}\[%c(\d+)_i32\]", setup)
        assert [int(i) for _, i in indices] == list(range(depth)), indices
        assert all(f"ttng.init_barrier {addr}, 1 :" in setup for addr, _ in indices), barrier

    def desc_index(block, base, label):
        addr = re.search(rf"({SSA}) = ttg.memdesc_index {re.escape(base)}\[({SSA})\]", block)
        assert addr is not None, (base, label)
        return addr.groups()

    def check_phase(block, wait, ordinal, period, invert):
        parity = rf"%c{period}_i32\w*"
        divide = re.search(rf"({SSA}) = arith.divsi {re.escape(ordinal)}, {parity}", block)
        assert divide is not None
        phase = re.search(rf"({SSA}) = arith.andi {divide[1]}, %c1_i32\w*", block)[1]
        if invert:
            phase = re.search(rf"({SSA}) = arith.xori {phase}, %c1_i32\w*", block)[1]
        assert f"ttng.wait_barrier {wait}, {phase}," in block, (wait, phase)

    def loop_ordinal(block, induction):
        return re.search(rf"\biter_args\([^\n]*?({induction}\w*) = %c0_i32\w*", block)[1]

    def check_slot(block, wait, slot, invert):
        ordinal = loop_ordinal(block, "%ordinal")
        assert re.search(rf"{slot} = arith.andi {ordinal}, %c1_i32\w*", block)
        check_phase(block, wait, ordinal, 2, invert)

    def check_ring(block, wait_array, invert):
        wait, stage = desc_index(block, wait_array, "stage wait")
        linear = re.search(rf"{stage} = arith.remsi ({SSA}), %c{stages}_i32\w*", block)[1]
        outer = loop_ordinal(block, "%sequence")
        loop = re.search(
            rf"({SSA}) = scf.for %step = %c0_i32\w* to %c32_i32\w* step %c1_i32\w* "
            rf"iter_args\({linear} = {outer}\)",
            block,
        )
        assert loop is not None
        next_slice = re.search(rf"({SSA}) = arith.addi {linear}, %c1_i32\w*", block)[1]
        assert re.search(rf"scf.yield {next_slice} :[\s\S]*?scf.yield {loop[1]}\b", block)
        check_phase(block, wait, linear, stages, invert)
        return wait, stage

    def ordered(block, patterns):
        pos = 0
        for pattern in patterns:
            match = re.search(pattern, block[pos:])
            assert match is not None, pattern
            pos += match.end()

    for part_ir in (supply, mma):
        assert "num_warps(1)" in part_ir.splitlines()[0]
    supply_args = re.findall(r"(%arg\d+):", supply.splitlines()[0])
    assert re.findall(r"(%arg\d+):", mma.splitlines()[0]) == supply_args
    a_arg, b_arg, _, sa, sb, rdy, free, _, accum, complete, release = supply_args
    free_wait, supply_stage = check_ring(supply, free, invert=True)
    armed, armed_stage = desc_index(supply, rdy, "producer ready")
    assert desc_index(supply, sa, "A ring")[1] == desc_index(supply, sb, "B ring")[1] == armed_stage == supply_stage
    assert supply.count(f", {armed},") == 2
    ordered(supply, (rf"ttng.wait_barrier {free_wait},", rf"ttng.barrier_expect {armed}, {(128 + bn) * 128},",
                     rf"ttng.async_tma_copy_global_to_local {a_arg}\[", rf"ttng.async_tma_copy_global_to_local {b_arg}\["))

    slot_wait, slot_mma = desc_index(mma, release, "slot release")
    check_slot(mma, slot_wait, slot_mma, invert=True)
    stage_wait, mma_stage = check_ring(mma, rdy, invert=False)
    freed_stage, released_stage = desc_index(mma, free, "consumer release")
    done_slot, finished_slot = desc_index(mma, complete, "MMA done")
    dst, dst_slot = desc_index(mma, accum, "MMA accumulator")
    assert desc_index(mma, sa, "A ring")[1] == desc_index(mma, sb, "B ring")[1] == released_stage == mma_stage
    assert finished_slot == dst_slot == slot_mma
    ordered(mma, (rf"ttng.wait_barrier {slot_wait},", rf"ttng.wait_barrier {stage_wait},",
                  rf"ttng.tc_gen5_mma [^\n]*{dst}\[", rf"ttng.tc_gen5_commit {freed_stage} :",
                  r"scf.yield [^\n]*\n\s*\} loc", rf"ttng.tc_gen5_commit {done_slot} :"))

    slot_done, slot_store = desc_index(store, done, "store wait")
    check_slot(store, slot_done, slot_store, invert=False)
    src, src_slot = desc_index(store, acc, "store accumulator")
    slot_release, released_slot = desc_index(store, released, "store release")
    assert slot_store == src_slot == released_slot
    strips = bn // part
    strip_ops = (r"ttng.tmem_subslice {src} {{N = {column} :", r"ttng.tmem_load ",
                 r"arith.truncf ", r"ttng.async_tma_store_wait {{pendings = 0",
                 r"ttg.local_store .*?, %smem :", r"ttng.fence_async_shared ",
                 r"ttng.async_tma_copy_local_to_global [^\n]* %smem :")
    patterns = [rf"ttng.wait_barrier {slot_done},"]
    for strip in range(strips):
        patterns.extend(expr.format(src=src, column=strip * part) for expr in strip_ops)
    patterns += [rf"ttng.arrive_barrier {slot_release}, 1,", r"ttng.async_tma_store_wait \{pendings = 0"]
    ordered(store, patterns)
    assert store.count("ttng.async_tma_store_wait") == strips + 1


def sass_contract(cubin, binary, disassembly, name, part, strips):
    source = (ROOT / "kernel.py").read_text().splitlines()

    def source_line(fragment):
        return next(i for i, line in enumerate(source, 1) if fragment in line)

    supply_start = source_line("    sequence = 0")
    mma_start = source_line("def _accumulate_tiles")
    mma_end = source_line("def _store_tiles")
    supply_wait = source_line("mbarrier.wait(freed.index")
    mma_wait = source_line("mbarrier.wait(released.index")
    mma_ready = source_line("mbarrier.wait(ready.index")
    slot_wait = source_line("mbarrier.wait(done.index")
    store_release = source_line("mbarrier.arrive(released.index")
    stage_store = source_line("smem.store(fp16)")
    store_wait = source_line("tma.store_wait(pendings")
    final_wait = max(i for i, line in enumerate(source, 1) if "tma.store_wait(pendings" in line)
    bounds = dict(zip(SEGMENTS, BOUNDS[name]))
    maxima = {}

    def sample(segment, lane, uniform):
        old_lane, old_uniform = maxima.get(segment, (0, 0))
        maxima[segment] = max(old_lane, lane), max(old_uniform, uniform)

    loads, waits, stage_writes, fences, stores = [], [], [], [], []
    release_pc = final_pc = None
    raw_fp32 = set()
    for pc, op, line, regs, uniform in live_records(cubin, binary, disassembly):
        if supply_start <= line < mma_start:
            sample("supply", len(regs), uniform)
        if mma_start <= line < mma_end:
            sample("mma", len(regs), uniform)
        if line == slot_wait and op.startswith("SYNCS.PHASECHK"):
            sample("slot_wait", len(regs), uniform)
        if load := re.search(r"\bLDTM\.x(\d+) R(\d+),", op):
            width, base = map(int, load.groups())
            assert width == part and not raw_fp32, (pc, width, raw_fp32)
            loads.append(pc)
            raw_fp32 = set(range(base, base + width))
        if line == store_wait and op == "DEPBAR.LE SB0, 0x0":
            waits.append(pc)
        if line == stage_store and re.search(r"\bSTS(?:\.| )", op):
            stage_writes.append(pc)
        if loads and not release_pc and op == "FENCE.VIEW.ASYNC.S":
            fences.append(pc)
        if "UTMASTG.2D" in op:
            stores.append(pc)
        if line == store_release and "SYNCS.ARRIVE" in op:
            release_pc = pc
        if line == final_wait and op == "DEPBAR.LE SB0, 0x0":
            final_pc = pc
            sample("final_wait", len(regs), uniform)
        if not loads or release_pc:
            continue
        lane = len(regs - raw_fp32)
        convert = "F2FP.F16.F32.PACK_AB" in op
        if raw_fp32:
            # At in-place conversion charge both the dying FP32 input and packed result.
            result, lo, hi = map(int, re.findall(r"\bR(\d+)\b", op)) if convert else (-1, -2, -3)
            sample("convert", lane + int(result in (lo, hi)), uniform)
            if convert:
                assert {lo, hi} <= raw_fp32, (pc, op, raw_fp32)
                raw_fp32.difference_update((lo, hi))
        if len(waits) > len(stores) or "UTMASTG.2D" in op:
            sample("stage_issue", lane, uniform)

    assert not raw_fp32 and len(loads) == len(waits) == len(fences) == len(stores) == strips
    assert all(load < wait < fence < store for load, wait, fence, store in zip(loads, waits, fences, stores))
    assert all(any(wait < write < fence for write in stage_writes) for wait, fence in zip(waits, fences))
    assert all(any(wait < write < fence for wait, fence in zip(waits, fences)) for write in stage_writes)
    assert stores[-1] < release_pc < final_pc
    events = list(sass_records(disassembly))
    wait_pcs = [
        next(pc for pc, op, line, _ in events if line == source and op.startswith("SYNCS.PHASECHK"))
        for source in (supply_wait, mma_wait, mma_ready, slot_wait)
    ]
    tma_loads = [pc for pc, op, _, _ in events if op.startswith("UTMALDG.2D")]
    mma_ops = [pc for pc, op, _, _ in events if op.startswith("UTCHMMA")]
    commits = [pc for pc, op, _, _ in events if op.startswith("UTCBAR")]
    assert len(tma_loads) == 2 and len(mma_ops) == 4 and len(commits) == 2
    assert wait_pcs[0] < tma_loads[0]
    assert wait_pcs[1] < wait_pcs[2] < mma_ops[0] < mma_ops[-1] < commits[0] < commits[1]
    assert wait_pcs[3] < loads[0]
    assert maxima.keys() == bounds.keys(), maxima
    for segment, (lane, uniform) in maxima.items():
        bound_lane, bound_uniform = bounds[segment]
        assert lane <= bound_lane and uniform <= bound_uniform, (name, segment, (lane, uniform), bounds[segment])
    return " ".join(f"{k}={maxima[k][0]}/{maxima[k][1]}" for k in SEGMENTS)


def inspect_binary(compiled, name, scratch, bn, stages, part, shared):
    binary = compiled.asm["cubin"]
    cubin = scratch / f"{name}.cubin"
    cubin.write_bytes(binary)
    meta = compiled.metadata
    usage = run_tool("cuobjdump", "--dump-resource-usage", str(cubin))
    regs = int(re.search(r"\bREG:\s*(\d+)", usage)[1])
    static = int(re.search(r"\bSHARED:\s*(\d+)", usage)[1])
    warps = meta.num_warps
    regs_per_cta = ((regs * 32 + 255) // 256) * 256 * warps
    assert regs <= 255 and regs_per_cta <= 65536
    assert static <= 48 * 1024 and meta.shared == shared and static + shared <= 227 * 1024
    assert warps == 8 and meta.num_ctas == 1 and meta.tmem_size == 2 * bn <= 512
    assert (228 * 1024) // (static + shared) == 1
    ir_contract(compiled.asm["ttgir"], bn, stages, part)
    sass = run_tool("nvdisasm", "-c", "-gi", str(cubin))
    live = sass_contract(cubin, binary, sass, name, part, bn // part)
    return [(pc, op) for pc, op, _, _ in sass_records(sass)], live


def case_inputs(torch, m):
    device = "cuda"
    rows = torch.arange(m, dtype=torch.int32, device=device)
    cols = torch.arange(5120, dtype=torch.int32, device=device)
    slices = torch.arange(32, dtype=torch.int32, device=device)
    selected = cols % 32
    emitted_k = 64 * slices + (9 * slices + 5) % 64
    group = cols // 32
    sign = 1 - 2 * ((group >> (selected % 8)) & 1)
    gains = (group % 7 + 1) * sign
    codes = 1 + (rows[:, None] + 7 * slices[None, :]) % 251
    a = torch.zeros((m, 2048), dtype=torch.float16, device=device)
    b = torch.zeros((5120, 2048), dtype=torch.float16, device=device)
    a[:, emitted_k] = codes.to(torch.float16)
    b[cols, emitted_k[selected]] = gains.to(torch.float16)
    backing = torch.full((m + 128, 5120), SENTINEL, dtype=torch.float16, device=device)
    return a, b, backing, codes, selected, gains


def verify_handoffs(torch, backing, m, codes, selected, gains):
    maximum = 0.0
    for start in range(0, m, 256):
        stop = min(start + 256, m)
        # Each column observes one distinct K slice. Both operands encode coordinates,
        # so stale stages, mixed tiles, and reused accumulator slots change the output.
        expected = codes[start:stop, selected] * gains[None, :]
        diff = (backing[start:stop].float() - expected).abs().nan_to_num(nan=float("inf"))
        maximum = max(maximum, diff.max().item())
    assert (backing[m:] == SENTINEL).all().item(), "TMA wrote beyond the final M row"
    return maximum


def parse_ncu(output, expected_grid, shared, floor):
    lines = output.splitlines()
    start = next(i for i, line in enumerate(lines) if '"Metric Name"' in line and '"Kernel Name"' in line)
    samples = {}
    for row in csv.DictReader(lines[start:]):
        metric = row.get("Metric Name")
        if metric not in METRICS:
            continue
        assert "_persistent_tcgen" in row["Kernel Name"]
        for key, expected in (("Grid Size", expected_grid), ("Block Size", 256)):
            assert tuple(map(int, re.findall(r"\d+", row[key]))) == (expected, 1, 1), row
        sample = samples.setdefault(row["ID"], {})
        sample[METRICS[metric]] = float(row["Metric Value"].replace(",", ""))
    assert len(samples) == 3, output
    tensor = []
    for sample in samples.values():
        assert sample["static"] == 0 and sample["dynamic"] == shared, sample
        assert sample["spill_ld"] == sample["spill_st"] == 0, sample
        assert sample["tensor"] >= floor, (sample, floor)
        tensor.append(sample["tensor"])
    return ",".join(f"{value:.2f}" for value in tensor)


def profile(name):
    import torch
    import kernel

    m = CASES[name][0]
    a, b, backing, *_ = case_inputs(torch, m)
    c = backing[:m]
    for _ in range(3):
        kernel.run(a, b, c)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(3):
        kernel.run(a, b, c)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def main(scratch):
    import torch
    import triton
    from triton.backends.compiler import GPUTarget
    import kernel

    source_hash = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    assert source_hash == SOURCE_HASH, source_hash
    assert os.environ["LB_CLOCK_STATE"].startswith("locked "), os.environ["LB_CLOCK_STATE"]
    assert torch.cuda.get_device_properties(0).multi_processor_count >= TARGET_SMS
    print(f"kernel.py SHA-256={source_hash} triton={triton.__version__}", flush=True)
    results = []
    for name, (m, bn, stages, part, grid, shared, floor) in CASES.items():
        a, b, backing, codes, selected, gains = case_inputs(torch, m)
        c = backing[:m]
        torch.cuda.synchronize()
        persistent = kernel._persistent_tcgen
        native_run = persistent.run
        compiled = []

        def capture(*args, **kwargs):
            assert kwargs["grid"] == (grid,) and kwargs["num_warps"] == 4
            assert args[3:] == (4, bn, stages)
            assert [tuple(desc.block_shape) for desc in args[:3]] == [(128, 64), (bn, 64), (128, part)]
            assert tuple(args[2].shape) == (m, 5120) and args[2].base is c
            result = native_run(*args, **kwargs)
            compiled.append(result)
            return result

        with patch.object(persistent, "run", capture):
            kernel.run(a, b, c)
            torch.cuda.synchronize()
        assert len(compiled) == 1
        error = verify_handoffs(torch, backing, m, codes, selected, gains)
        tail = m % 128
        max_tiles = triton.cdiv(triton.cdiv(m, 128) * (5120 // bn), grid)
        local, = compiled
        b200 = triton.compile(local.src, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})
        original, live = inspect_binary(b200, name, scratch, bn, stages, part, shared)
        b300_cubin = scratch / f"{name}-development.cubin"
        b300_cubin.write_bytes(local.asm["cubin"])
        b300_sass = run_tool("nvdisasm", "-c", "-gi", str(b300_cubin))
        assert original == [(pc, op) for pc, op, _, _ in sass_records(b300_sass)], name
        print(f"{name} {live} grid={grid} tail={tail} strip_fp32={part} packed_fp16_max={part // 2}",
              flush=True)
        output = run_tool(
            "ncu", "--csv", "--profile-from-start", "off",
            "--clock-control", "none", "--cache-control", "all", "--kernel-name", "regex:_persistent_tcgen",
            "--print-units", "base",
            "--launch-count", "3", "--metrics", ",".join(METRICS),
            sys.executable, str(Path(__file__).resolve()), "--profile", name,
        )
        tensor = parse_ncu(output, grid, shared, floor)
        results.append((name, live, grid, max_tiles, tail, part, shared, 2 * bn, tensor, error))

    print(f"source_sha256={source_hash} SM100/SM103 decoded schedules match", flush=True)
    print("Compiled handoffs: stage release -> TMA A/B -> ready wait -> MMA -> stage/slot commits")
    print("Epilogue: done wait -> TMEM read -> prior-store drain -> shared write/fence -> TMA store -> slot release -> final drain")
    print("PROBE PASS max_diff=n/a")
    for name, live, grid, max_tiles, tail, part, shared, tmem, tensor, error in results:
        status = "PASS" if error == 0 else "FAIL"
        print(f"{name} grid={grid} max_tiles_per_cta={max_tiles} tail={tail} smem={shared} tmem={tmem} fp32_strip={part} "
              f"spill_ld/st=0/0 tensor_pct={tensor}\n{name} {live}")
        print(f"PROBE {status} max_diff={error}")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if len(sys.argv) == 3 and sys.argv[1] == "--profile":
        profile(sys.argv[2])
    else:
        os.environ["FK_TARGET_SMS"] = str(TARGET_SMS)
        os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
        with TemporaryDirectory(prefix="d06-triton-", dir=ROOT / "notes") as cache:
            os.environ["TRITON_CACHE_DIR"] = cache
            os.environ["TMPDIR"] = cache
            try:
                main(Path(cache))
            except AssertionError:
                print("PROBE FAIL max_diff=n/a", flush=True)
                raise
            except subprocess.CalledProcessError as exc:
                print(exc.output[-1500:], flush=True)
                raise
