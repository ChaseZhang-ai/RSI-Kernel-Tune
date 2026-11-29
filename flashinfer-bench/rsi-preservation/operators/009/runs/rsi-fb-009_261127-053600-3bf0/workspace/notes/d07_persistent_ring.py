"""Check the persistent operand handoff on all three tile configurations."""

import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import traceback
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


CASES = (
    (952, 128, 5, (22, 25, 19, 41)),
    (492, 256, 4, (22, 27, 20, 42)),
    (16294, 256, 4, (22, 27, 20, 42)),
)


def match(pattern, text):
    result = re.search(pattern, text, re.MULTILINE)
    assert result, pattern
    return result


def verify_handoff(ir, ptx, width, depth):
    # Follow the lowered ring induction variable through both nested loops.
    value = r"(%\w+)"
    for role in (0, 1):
        header, body = ir.split(f"partition{role}(", 1)[1].split("\n", 1)
        body = body.split("ttg.warp_return", 1)[0]
        a, b, _, sa, sb, ready, freed, _, acc, done, released = re.findall(r"%arg\d+(?=: )", header)
        outer = match(r"scf.for %tile .*iter_args\(" + value + r" = %c0_\w+", body)[1]
        inner = match(
            value + r" = scf.for %step = %c0_\w+ to %c32_\w+ .*iter_args\("
            + value + r" = " + outer, body,
        )
        result, beat = inner.groups()
        stage = match(value + rf" = arith.remsi {beat}, %c{depth}_\w+", body)[1]
        cycle = match(value + rf" = arith.divsi {beat}, %c{depth}_\w+", body)[1]
        phase = match(value + rf" = arith.andi {cycle}, %c1_\w+", body)[1]
        updated = match(value + rf" = arith.addi {beat}, %c1_\w+", body)[1]
        assert re.findall(r"scf.yield (%\w+)", body) == [updated, result]

        def descriptor(base, index):
            return match(value + rf" = ttg.memdesc_index {base}\[{index}\]", body)[1]

        ready_beat = descriptor(ready, stage)
        free_beat = descriptor(freed, stage)
        a_face = descriptor(sa, stage)
        b_face = descriptor(sb, stage)
        if role == 0:
            free_phase = match(value + rf" = arith.xori {phase}, %c1_\w+", body)[1]
            wait = match(rf"ttng.wait_barrier {free_beat}, {free_phase},", body)
            arm = match(rf"ttng.barrier_expect {ready_beat}, {(128 + width) * 128},", body)
            load_a = match(rf"ttng.async_tma_copy_global_to_local {a}\[[^]]+\] {a_face}, {ready_beat},", body)
            load_b = match(rf"ttng.async_tma_copy_global_to_local {b}\[[^]]+\] {b_face}, {ready_beat},", body)
            assert wait.start() < arm.start() < load_a.start() < load_b.start()
        else:
            tile = match(r"iter_args\([^,]+, " + value + r" = %c0_\w+", body)[1]
            slot = match(value + rf" = arith.andi {tile}, %c1_\w+", body)[1]
            slot_cycle = match(value + rf" = arith.divsi {tile}, %c2_\w+", body)[1]
            slot_phase = match(value + rf" = arith.andi {slot_cycle}, %c1_\w+", body)[1]
            free_phase = match(value + rf" = arith.xori {slot_phase}, %c1_\w+", body)[1]
            acquire = match(rf"ttng.wait_barrier {descriptor(released, slot)}, {free_phase},", body)
            wait = match(rf"ttng.wait_barrier {ready_beat}, {phase},", body)
            b_transposed = match(value + rf" = ttg.memdesc_trans {b_face} ", body)[1]
            mma = match(rf"ttng.tc_gen5_mma {a_face}, {b_transposed}, {descriptor(acc, slot)}\[\]", body)
            free = match(rf"ttng.tc_gen5_commit {free_beat} ", body)
            publish = match(rf"ttng.tc_gen5_commit {descriptor(done, slot)} ", body)
            assert acquire.start() < wait.start() < mma.start() < free.start() < publish.start()

    # Both hardware copies complete against the same barrier as expect_tx.
    copies = re.findall(
        r"cp\.async\.bulk\.tensor\.2d\.shared::cluster\.global\.mbarrier::complete_tx::bytes .*\[(%r\d+)\];",
        ptx,
    )
    armed = match(r"mbarrier\.arrive\.expect_tx\.shared\.b64 _, \[(%r\d+)\], "
                  + str((128 + width) * 128) + ";", ptx)[1]
    assert copies == [armed, armed]
    assert ptx.count("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64") == 2


def live_range_input(cubin):
    # nvdisasm rejects REG=255 in liveness mode. Edit only the register-count
    # attribute in a disassembly copy. Compare its decoded text to the original.
    data = bytearray(cubin)
    assert data[:6] == b"\x7fELF\x02\x01"
    table = struct.unpack_from("<Q", data, 40)[0]
    entry_size, count, str_index = struct.unpack_from("<HHH", data, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", data, table + i * entry_size) for i in range(count)]
    str_offset = headers[str_index][4]
    for name, _, _, _, offset, size, *_ in headers:
        if data[str_offset + name:str_offset + name + 9] == b".nv.info\0":
            end = offset + size
            for record in range(offset, end - 11, 12):
                kind, _, registers = struct.unpack_from("<III", data, record)
                if kind == 0x00082F04:
                    if registers == 255:
                        struct.pack_into("<I", data, record + 8, 254)
                    return data
    raise AssertionError("missing register metadata")


def disassembly_peaks(cubin, folder):
    original = folder / "kernel.cubin"
    annotated = folder / "liveness.cubin"
    original.write_bytes(cubin)
    annotated.write_bytes(live_range_input(cubin))
    sass = subprocess.check_output(["nvdisasm", "-c", original], text=True)
    live = subprocess.check_output(["nvdisasm", "-c", "-lrm", "count", annotated], text=True)
    (folder / "kernel.sass").write_text(sass)
    (folder / "liveness.sass").write_text(live)
    instruction = r"^\s*/\*([0-9a-f]+)\*/\s*(.*?);"
    counts = r"\s*// \|([^|]+)\|[^|]+\|([^|]+)\|"
    rows = re.findall(instruction + counts, live, re.MULTILINE)
    decoded = dict(re.findall(instruction, sass, re.MULTILINE))
    for address, operation, *_ in rows:
        assert decoded.pop(address) == operation
    assert all(operation == "NOP" for operation in decoded.values())

    labels = {}
    words = []
    for line in live.splitlines():
        if label := re.match(r"(\.L_\w+):", line):
            labels[label[1]] = len(words)
        elif record := re.match(instruction + counts, line):
            words.append(int(record[3].strip() or "0") + int(record[4].strip() or "0"))
    operations = [row[1] for row in rows]

    def loop_edges(anchor):
        first = next(i for i, op in enumerate(operations) if op.startswith(anchor))
        edges = []
        for i in range(first, len(operations)):
            branch = re.match(r"BRA\.U .*?\((\.L_\w+)\)", operations[i])
            if branch and labels[branch[1]] < first:
                edges.append((labels[branch[1]], i + 1))
                if len(edges) == 2:
                    return edges
        raise AssertionError(f"missing nested loop branches after {anchor}")

    def peak(*regions):
        registers = []
        for start, stop in regions:
            registers.extend(words[start:stop])
            for i in range(start, stop):
                if "PHASECHK.TRANS64.TRYWAIT" in operations[i]:
                    target = match(r"BRA .*?\((\.L_\w+)\)", operations[i + 1])[1]
                    poll = labels[target]
                    assert "PHASECHK.TRANS64.TRYWAIT" in operations[poll]
                    registers.extend(words[poll:poll + 3])
        return max(registers)

    (supply_beat, supply_end), (supply_tile, _) = loop_edges("UTMALDG.2D")
    (issue_beat, issue_end), (issue_tile, tile_end) = loop_edges("UTCBAR")
    return (
        peak((supply_tile, supply_beat)), peak((supply_beat, supply_end)),
        peak((issue_tile, issue_beat), (issue_end, tile_end)), peak((issue_beat, issue_end)),
    )


def run_case(m, width, depth, caps, folder, limit, weight, beat, amplitude, lanes):
    folder.mkdir(parents=True, exist_ok=True)
    row = np.arange(m, dtype=np.int32)
    values = (17 * row[:, None] + 37 * np.arange(32)[None, :]) % 2003 - 1001
    left = np.zeros((m, kernel.K), dtype=np.float16)
    left[:, lanes] = values
    a = torch.from_numpy(left).cuda()
    c = torch.full((m, kernel.N), float("nan"), device="cuda", dtype=torch.float16)
    launches = []
    launch = kernel._persistent_tcgen.run

    def capture(*args, **kwargs):
        compiled = launch(*args, **kwargs)
        launches.append((kwargs["grid"], compiled))
        return compiled

    with patch.dict(os.environ, FK_TARGET_SMS=str(limit)), patch.object(kernel._persistent_tcgen, "run", capture):
        kernel.run(a, weight, c)
        torch.cuda.synchronize()
    grid, compiled = launches.pop()
    tiles = math.ceil(m / 128) * (kernel.N // width)
    physical_sms = torch.cuda.get_device_properties(a.device).multi_processor_count
    assert not launches and grid == (min(tiles, max(1, limit), physical_sms),)

    verify_handoff(compiled.asm["ttgir"], compiled.asm["ptx"], width, depth)
    peaks = disassembly_peaks(compiled.asm["cubin"], folder)
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", folder / "kernel.cubin"], text=True)
    static = int(match(r"SHARED:(\d+)", usage)[1])
    shared = compiled.metadata.shared + static
    tmem = compiled.metadata.tmem_size
    warps = compiled.metadata.num_warps
    threads = warps * 32
    registers = math.ceil(compiled.n_regs / 8) * 8 * threads
    resident = min(228 * 1024 // shared, 512 // tmem, 65_536 // registers, 64 // warps, 2048 // threads, 32)
    (folder / "resources.txt").write_text(
        f"grid={grid} peaks={peaks} resident_ctas={resident}\n{compiled.metadata}\n{usage}"
    )
    assert all(measured <= cap for measured, cap in zip(peaks, caps))
    assert compiled.n_spills == 0
    assert shared <= 227 * 1024
    assert tmem == 2 * width <= 512
    assert threads <= 1024 and compiled.n_regs <= 255
    assert resident == 1

    # A weight column selects one K beat exactly. Sample both ends of each
    # output row tile across all columns, including its final partial tile.
    sampled = np.unique(np.r_[row[::128], row[127::128], row[-1]])
    observed = c[torch.as_tensor(sampled, device="cuda")].cpu().numpy().astype(np.float32)
    expected = (values[sampled[:, None], beat] * amplitude).astype(np.float16).astype(np.float32)
    return float(np.max(np.abs(observed - expected)))


def main():
    cache = Path(__file__).resolve().parent / ".d07-artifacts"
    os.environ["TRITON_CACHE_DIR"] = str(cache / "triton")
    column = np.arange(kernel.N)
    beat = column % 32
    amplitude = (column // 32 + 1) / 128
    lanes = np.arange(32) * 64 + np.arange(32) * 7 % 64
    right = np.zeros((kernel.N, kernel.K), dtype=np.float16)
    right[column, lanes[beat]] = amplitude
    weight = torch.from_numpy(right).cuda()
    errors = []
    limit = int(os.environ.get("FK_TARGET_SMS", "148"))
    try:
        for m, width, depth, caps in CASES:
            errors.append(run_case(m, width, depth, caps, cache / str(m), limit, weight, beat, amplitude, lanes))
        # The 128-column-store specialization normally has one tile per CTA.
        # Limit its grid to force a third tile and hence reuse of the first slot.
        errors.append(run_case(*CASES[1], cache / "492-reuse", 26, weight, beat, amplitude, lanes))
    except AssertionError:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a")
        return
    maximum = max(errors) if all(math.isfinite(error) for error in errors) else float("inf")
    print("PROBE PASS max_diff=n/a")
    print(f"PROBE {'PASS' if maximum == 0 else 'FAIL'} max_diff={maximum}")


if __name__ == "__main__":
    main()
