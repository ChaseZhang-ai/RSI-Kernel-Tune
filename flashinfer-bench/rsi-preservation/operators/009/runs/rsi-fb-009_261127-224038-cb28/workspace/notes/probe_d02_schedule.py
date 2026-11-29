"""Check the exported persistent GEMM's barrier schedule and live register sets."""

from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    (4, 128, 5, 64, (25, 20, 41, 29, 31, 27, 41, 53, 2)),
    (18, 256, 4, 128, (27, 20, 42, 26, 29, 30, 50, 84, 2)),
    (23, 256, 4, 32, (27, 20, 42, 28, 24, 26, 36, 42, 2)),
)
SEGMENTS = (
    "refill", "slot_acquire", "mma", "tile_acquire", "first_read", "later_read",
    "first_pack", "later_pack", "final_drain",
)
SASS_LINE = re.compile(r"\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;")
LOAD = re.compile(r"LDTM\.x(\d+) R(\d+), tmem\[UR\d+(?:\+(0x[\da-f]+))?\]")
PACK = re.compile(r"F2FP\.F16\.F32\.PACK_AB R\d+, R(\d+), R(\d+)")


def tool(name, *args):
    cuda_131 = Path("/usr/local/cuda-13.1/bin") / name
    binary = str(cuda_131) if cuda_131.is_file() else shutil.which(name)
    assert binary, f"missing CUDA tool {name}"
    return subprocess.check_output([binary, *map(str, args)], text=True, timeout=30)


def check_ptx(ptx, columns, stages, strip):
    ready = (128 + columns) * 64 * 2 * stages + 128 * strip * 2
    freed = ready + (stages * 8 + 15) // 16 * 16
    done = freed + (stages * 8 + 15) // 16 * 16
    released = done + 16
    offsets = (done, freed, released, ready)
    ops = [line.strip().split("//", 1)[0].strip() for line in ptx.splitlines()]

    def find(op):
        return [i for i, line in enumerate(ops) if op in line]

    def definition(register, before):
        pattern = re.compile(r"([\w.]+)\s+" + re.escape(register) + r",\s*(.*);$")
        return next(match.groups() for line in reversed(ops[:before]) if (match := pattern.match(line)))

    def address_offset(register, before):
        opcode, args = definition(register, before)
        if opcode == "cvt.u64.u32":
            opcode, args = definition(args, before)
        assert opcode == "add.s32", (register, opcode, args)
        return int(args.rsplit(",", 1)[1])

    def descriptor_parameter(register, before):
        opcode, args = definition(register, before)
        if opcode == "cvta.param.u64":
            opcode, args = definition(args, before)
        assert opcode == "mov.b64" and args.startswith("_persistent_tcgen_param_")
        return int(args.rsplit("_", 1)[1])

    waits = find("mbarrier.try_wait.parity.shared.b64")
    assert len(waits) == 4, waits
    for slot, (i, expected) in enumerate(zip(waits, offsets)):
        address, phase = re.search(r"\[(%r\d+)\], (%r\d+);", ops[i]).groups()
        assert address_offset(address, i) == expected
        opcode, args = definition(phase, i)
        source, *bits = args.split(", ")
        expected_bits = ("1", "1") if slot in (0, 2) else ("2", "1")
        assert (opcode == "and.b32" and slot in (1, 3) and tuple(bits) == ("1",)) or (
            opcode == "bfe.u32" and tuple(bits) == expected_bits
        ), (slot, opcode, args)
        assert (definition(source, i)[0] == "not.b32") == (slot in (1, 2))

    arm, = find("mbarrier.arrive.expect_tx")
    copy_a, copy_b = find("cp.async.bulk.tensor.2d.shared::cluster.global")
    arm_address, bytes_expected = re.search(r"\[(%r\d+)\], (\d+);", ops[arm]).groups()
    assert address_offset(arm_address, arm) == ready
    assert int(bytes_expected) == (128 + columns) * 64 * 2
    assert waits[1] < arm < copy_a < copy_b < waits[2]
    source_a, source_b = [
        re.search(r"\[(%rd\d+),.*\], \[(%r\d+)\];", ops[i]).groups()
        for i in (copy_a, copy_b)
    ]
    assert descriptor_parameter(source_a[0], copy_a) == 0
    assert descriptor_parameter(source_b[0], copy_b) == 5
    assert source_a[1] == source_b[1] == arm_address

    mmas = find("tcgen05.mma.cta_group::1.kind::f16")
    stage_free, tile_done = find("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64")
    assert len(mmas) == 4 and waits[2] < waits[3] < mmas[0] < mmas[-1] < stage_free < tile_done
    release, = find("mbarrier.arrive.shared::cta.b64")
    for i, expected in ((stage_free, freed), (tile_done, done), (release, released)):
        register = re.search(r"\[(%r[d]?\d+)\];", ops[i])[1]
        assert address_offset(register, i) == expected

    loads = find("tcgen05.ld.sync")
    load_waits = find("tcgen05.wait::ld")
    store_waits = find("cp.async.bulk.wait_group.read")
    fences = find("fence.proxy.async.shared::cta")
    stores = find("cp.async.bulk.tensor.2d.global.shared")
    assert len(loads) == len(load_waits) == len(fences) == len(stores) == columns // strip
    assert len(store_waits) == len(stores) + 1
    assert waits[0] < loads[0] and stores[-1] < release < store_waits[-1] < waits[1]
    for load, read, reuse, fence, store in zip(loads, load_waits, store_waits, fences, stores):
        assert re.search(r"\s0;", ops[reuse])
        assert load < read < reuse < fence < store
        shared_writes = [i for i in range(read + 1, store) if ops[i].startswith("st.shared")]
        assert shared_writes and reuse < shared_writes[0] <= shared_writes[-1] < fence
        address = re.search(r"\[(%r\d+)\];", ops[store])[1]
        assert address_offset(address, store) == ready - 128 * strip * 2
    assert re.search(r"\s0;", ops[store_waits[-1]])
    return offsets


def disassemble(cubin, output_dir):
    from elftools.elf.elffile import ELFFile

    original = output_dir / "persistent.cubin"
    original.write_bytes(cubin)
    elf = ELFFile(BytesIO(cubin))
    machine_code = elf.get_section_by_name(".text._persistent_tcgen").data()
    resources = tool("cuobjdump", "--dump-resource-usage", original)
    registers, stack, static_shared, local = map(
        int, re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", resources).groups()
    )
    assert stack == local == 0, resources

    analysis = original
    if registers == 255:
        # CUDA 13.1's liveness reader rejects the warp-specialized 255 sentinel.
        # Alter only the EIATTR_REGCOUNT metadata in a copy that is never loaded.
        info = elf.get_section_by_name(".nv.info")
        marker = bytes.fromhex("04 2f 08 00")
        assert info.data().count(marker) == 1
        offset = info["sh_offset"] + info.data().index(marker) + 8
        adjusted = bytearray(cubin)
        assert struct.unpack_from("<I", adjusted, offset)[0] == 255
        struct.pack_into("<I", adjusted, offset, 254)
        analysis = output_dir / "persistent-analysis.cubin"
        analysis.write_bytes(adjusted)

    plain = tool("nvdisasm", "-c", original)
    annotated = tool("nvdisasm", "-c", "-lrm", "narrow", analysis)
    original_ops = [match.groups() for line in plain.splitlines() if (match := SASS_LINE.match(line))]
    annotated_ops = [match.groups() for line in annotated.splitlines() if (match := SASS_LINE.match(line))]
    assert original_ops[:len(annotated_ops)] == annotated_ops and all(
        op == "NOP" for _, op in original_ops[len(annotated_ops):]
    ), "analysis copy changed the decoded instructions"
    entries = []
    for line in annotated.splitlines():
        match = SASS_LINE.match(line)
        if match:
            address, op = match.groups()
            fields = line[match.end():].split("|")
            entries.append((int(address, 16), op, fields[1][5:], fields[3][5:]))
    return entries, machine_code, registers, static_shared


def check_sass(entries, code, offsets, columns, strip, caps):
    def find(op):
        return [i for i, (_, asm, _, _) in enumerate(entries) if op in asm]

    polls = find("SYNCS.PHASECHK")
    refill, slot, ready, tile = polls[:4]
    expected_offsets = (offsets[1], offsets[2], offsets[3], offsets[0])
    assert len(polls) == 8
    for i, address in zip(polls, expected_offsets * 2):
        assert re.search(rf"\+{address:#x}\]", entries[i][1]), entries[i]
    copy_a, copy_b = find("UTMALDG")
    mmas = find("UTCHMMA")
    stage_free, tile_done = find("UTCBAR")
    assert refill < copy_a < copy_b < slot < ready < mmas[0] < mmas[-1] < stage_free < tile_done < tile
    assert any("ADD" in entries[i][1] for i in range(copy_b + 1, copy_b + 5))
    assert any("ADD" in entries[i][1] for i in range(stage_free + 1, tile_done))

    loads = find("LDTM.")
    stores = find("UTMASTG")
    packs = find("F2FP.F16.F32.PACK_AB")
    shared_writes = find("STS.128")
    flushes = find("UTMACMDFLUSH")
    release, = find("SYNCS.ARRIVE.TRANS64.A1T0")
    assert re.search(rf"\+{offsets[2]:#x}\]", entries[release][1])
    assert len(loads) == len(stores) == len(flushes) == columns // strip
    assert tile < loads[0] and stores[-1] < flushes[-1] < release
    final_wait = next(i for i in find("DEPBAR.LE SB0") if i > release)
    assert final_wait < polls[4]

    def control(i):
        return struct.unpack_from("<Q", code, entries[i][0] + 8)[0] >> 41

    peaks = []
    pending = set()
    for _, op, general, uniform in entries:
        previous = pending.copy()
        if match := LOAD.fullmatch(op):
            assert not pending, "new TMEM strip arrived before the prior pack finished"
            width, dest, _ = match.groups()
            end = int(dest) + int(width)
            pending.update(range(int(dest), end))
            # The decoder can mark a widened set as newly assigned by LDTM.
            general = general[:end] + general[end:].replace("^", " ")
        if match := PACK.fullmatch(op):
            consumed = {int(reg) for reg in match.groups()}
            assert len(consumed) == 2 and consumed <= pending, (op, pending)
            pending.difference_update(consumed)

        def words(glyphs, excluded):
            return sum(ch in glyphs and r not in excluded for r, ch in enumerate(general)) + sum(
                ch in glyphs for ch in uniform
            )

        # Count either side of an instruction independently. A pack can reuse
        # a source register for its output in the same instruction.
        peaks.append(max(words(":vx", previous), words(":^x", pending)))
    assert not pending

    read_peaks, pack_peaks = [], []
    for strip_index, (load, store) in enumerate(zip(loads, stores)):
        next_load = loads[strip_index + 1] if strip_index + 1 < len(loads) else release + 1
        strip_packs = [i for i in packs if load < i < next_load]
        first_pack = strip_packs[0]
        assert len(strip_packs) == strip // 2
        width, _, displacement = LOAD.fullmatch(entries[load][1]).groups()
        assert int(width) == strip and int(displacement or "0", 0) == strip_index * strip
        write_barrier = (control(load) >> 5) & 7
        assert write_barrier < 6 and any(
            (control(i) >> 11) & (1 << write_barrier) for i in range(load + 1, first_pack + 1)
        ), f"missing TMEM scoreboard wait at strip {strip_index}"
        writes = [i for i in shared_writes if load < i < store]
        assert writes and first_pack < writes[0]
        if strip_index:
            prior_store = stores[strip_index - 1]
            prior_flush = flushes[strip_index - 1]
            reuse = next(i for i in find("DEPBAR.LE SB0") if i > prior_flush)
            assert load < prior_store < prior_flush < reuse < writes[0]
            assert any(prior_store < i < reuse for i in strip_packs), "no packing during store drain"
        read_peaks.append(max(peaks[load:first_pack]))
        pack_peaks.append(max(peaks[first_pack:next_load]))

    # The first-poll instructions branch to out-of-line retries of the same
    # barriers. Charge those instructions to their corresponding segments.
    retry_refill, retry_slot, retry_ready, retry_tile = polls[4:]

    def peak(start, end, retry):
        return max(*peaks[start:end], *peaks[retry:retry + 2])

    measured = (
        peak(refill - 5, copy_b + 7, retry_refill),
        peak(slot - 4, slot + 3, retry_slot),
        peak(slot + 3, tile_done + 2, retry_ready),
        peak(tile, loads[0], retry_tile),
        read_peaks[0], max(read_peaks[1:]), pack_peaks[0], max(pack_peaks[1:]),
        max(peaks[final_wait:final_wait + 3]),
    )
    for name, observed, cap in zip(SEGMENTS, measured, caps):
        assert observed <= cap, (name, observed, cap)
    print("live_words=" + ",".join(f"{n}={m}/{c}" for n, m, c in zip(SEGMENTS, measured, caps)), flush=True)
    print("sass_polls=" + ",".join(f"{entries[i][0]:#x}" for i in polls[:4]), flush=True)
    print("sass_loads=" + ",".join(f"{entries[i][0]:#x}" for i in loads)
          + " sass_stores=" + ",".join(f"{entries[i][0]:#x}" for i in stores), flush=True)


def check_binary(compiled, columns, stages, strip, caps):
    offsets = check_ptx(compiled.asm["ptx"], columns, stages, strip)
    with TemporaryDirectory(dir=ROOT / "notes") as path:
        entries, code, registers, static_shared = disassemble(compiled.asm["cubin"], Path(path))
    meta = compiled.metadata
    dynamic_shared = meta.shared
    threads = 32 * meta.num_warps
    regs_per_cta = math.ceil(32 * registers / 256) * 256 * meta.num_warps
    assert meta.num_ctas == 1 and threads <= 1024 and registers <= 255
    assert dynamic_shared + static_shared <= 227 * 1024 and meta.tmem_size == 2 * columns <= 512
    residency_bound = min(
        32, 64 // meta.num_warps, 2048 // threads, 65536 // regs_per_cta,
        228 * 1024 // (math.ceil((dynamic_shared + static_shared) / 128) * 128),
        512 // meta.tmem_size,
    )
    assert residency_bound >= 1
    print(f"threads={threads} registers={registers} static_shared={static_shared} "
          f"dynamic_shared={dynamic_shared} tmem_columns={meta.tmem_size} "
          f"residency_bound={residency_bound} spill_stack_bytes=0 "
          f"sass_code_sha256={sha256(code).hexdigest()}", flush=True)
    check_sass(entries, code, offsets, columns, strip, caps)


def check_workload(case):
    import torch
    import triton
    from triton.backends.compiler import GPUTarget

    sys.path.insert(0, str(ROOT))
    import kernel

    index, columns, stages, strip, caps = case
    workload = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())["group"][index]["workload"]
    rows = workload["axes"]["M"]
    print(f"wl{index} M={rows} uuid={workload['uuid']} strip={strip} stages={stages}", flush=True)
    launches = []

    def capture(original):
        def run(*args, **kwargs):
            compiled = original(*args, **kwargs)
            if not kwargs["warmup"]:
                launches.append((kwargs["grid"], kwargs["num_warps"], compiled))
            return compiled
        return run

    def shifted(height, width, offset):
        return torch.empty(height * width + offset, dtype=torch.float16, device="cuda")[offset:].view(height, width)

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = shifted(rows, kernel.K, 128).zero_()
        b = shifted(kernel.N, kernel.K, 256).zero_()
        c = shifted(rows, kernel.N, 384).fill_(float("nan"))
        m = torch.arange(rows, device="cuda")
        n = torch.arange(kernel.N, device="cuda")
        samples = []
        for band, k in enumerate((0, 7 * 64 + 13, 16 * 64 + 31, 2047), start=1):
            av = ((m * (band + 1) + m // 128) % (2 * band + 3) + 1).to(torch.float16)
            bv = ((n * (band + 2) + n // strip) % (2 * band + 5) + 1).to(torch.float16)
            a[:, k] = av
            b[:, k] = bv
            samples.append((av, bv))
        with patch.object(kernel._persistent_tcgen, "run", capture(kernel._persistent_tcgen.run)), patch.object(
            kernel._pointer_gemm, "run", side_effect=AssertionError("unexpected pointer route")
        ):
            kernel.run(a, b, c)
        stream.synchronize()
        (grid, warps, built), = launches
        assert built.n_spills == 0
        tiles = triton.cdiv(rows, 128) * (kernel.N // columns)
        props = torch.cuda.get_device_properties(a.device)
        assert grid == (min(tiles, int(os.environ["FK_TARGET_SMS"]), props.multi_processor_count),)
        if index != 18:
            assert tiles > 2 * grid[0], (tiles, grid)
        expected = sum(av[:, None] * bv[None, :] for av, bv in samples)
        diff = (c - expected).abs().amax().item()
        print(f"grid={grid[0]} tiles={tiles} max_tiles_per_cta={triton.cdiv(tiles, grid[0])} "
              f"synchronized=ok local_spills={built.n_spills} max_diff={diff}", flush=True)

    graded = triton.compile(built.src, target=GPUTarget("cuda", 100, 32), options={"num_warps": warps})
    check_binary(graded, columns, stages, strip, caps)
    print(f"case_diff={diff}", flush=True)


def main():
    if len(sys.argv) > 1:
        try:
            check_workload(CASES[int(sys.argv[1])])
        except AssertionError:
            print("PROBE FAIL max_diff=n/a", flush=True)
            raise
        return
    os.environ["FK_TARGET_SMS"] = "148"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    print(f"candidate_sha256={sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()}", flush=True)
    diffs = []
    with TemporaryDirectory(dir=ROOT / "notes") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        for i in range(len(CASES)):
            result = subprocess.run(
                [sys.executable, __file__, str(i)], cwd=ROOT, timeout=90,
                stdout=subprocess.PIPE, text=True,
            )
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            diffs.append(float(re.search(r"^case_diff=(\S+)$", result.stdout, re.M)[1]))
    diff = max(diffs) if all(math.isfinite(value) for value in diffs) else float("nan")
    print(f"PROBE {'PASS' if diff == 0.0 else 'FAIL'} max_diff={diff}", flush=True)


if __name__ == "__main__":
    main()
