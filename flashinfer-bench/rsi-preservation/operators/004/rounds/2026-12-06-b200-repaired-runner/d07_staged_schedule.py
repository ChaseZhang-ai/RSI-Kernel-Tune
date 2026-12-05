"""Audit the two shipped Gluon pipelines without changing the submission."""

from collections import defaultdict
import inspect
import linecache
from pathlib import Path
import re
import sys
import textwrap

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import kernel


@gluon.jit
def _stamp(trace, stream, index, extent, value):
    ticks = gl.inline_asm_elementwise(
        "mov.u64 $0, %clock64;", "=l", [], dtype=gl.int64, is_pure=False, pack=1,
    )
    gl.store(trace + stream * extent + index, ticks)
    gl.store(trace + (stream + 1) * extent + index, value.to(gl.int64))


def add_trace():
    """Clone the installed JIT bodies and add role-local observation stores."""
    sources = {fn.__name__: textwrap.dedent(inspect.getsource(fn.fn))
               for fn in (kernel._load, kernel._multiply, kernel._store, kernel._staged)}

    def replace(name, original, replacement):
        source = sources[name]
        if source.count(original) != 1:
            raise ValueError(f"{name}: missing or ambiguous probe site {original!r}")
        sources[name] = source.replace(original, replacement, 1)

    for name in ("_load", "_multiply", "_store"):
        replace(name, "done, released, M = state", "done, released, M, trace = state")
        replace(name, "    BM: gl.constexpr = a.block_type.shape[0]",
                "    BM: gl.constexpr = a.block_type.shape[0]\n"
                "    span = gl.cdiv(M, BM) * (2048 // a.block_type.shape[1])")

    replace("_load", "            tma.async_copy_global_to_shared(a, [tile * BM, k_step * BK], bar, sa.index(slot))\n"
            "            tma.async_copy_global_to_shared(b, [0, k_step * BK], bar, sb.index(slot))",
            "            a_k = k_step * BK\n"
            "            b_k = k_step * BK\n"
            "            tma.async_copy_global_to_shared(a, [tile * BM, a_k], bar, sa.index(slot))\n"
            "            tma.async_copy_global_to_shared(b, [0, b_k], bar, sb.index(slot))")
    replace("_load", "            sequence += 1",
            "            index = tile * (2048 // BK) + step\n"
            "            _stamp(trace, 0, index, span, a_k * 2048 + b_k)\n"
            "            sequence += 1")
    replace("_multiply", "        for step in range(2048 // BK):",
            "        _stamp(trace, 4, tile, span, output_slot)\n"
            "        for step in range(2048 // BK):")
    replace("_multiply", "            bw.tcgen05_mma(",
            "            index = tile * (2048 // BK) + step\n"
            "            _stamp(trace, 2, index, span, slot)\n"
            "            bw.tcgen05_mma(")
    replace("_store", "        mbarrier.arrive(released.index(slot), count=1)",
            "        _stamp(trace, 6, tile, span, slot)\n"
            "        mbarrier.arrive(released.index(slot), count=1)")
    replace("_staged", "def _staged(a, b, c, M,", "def _staged(a, b, c, M, trace,")
    replace("_staged", "_barriers(2), _barriers(2), M),)",
            "_barriers(2), _barriers(2), M, trace),)")
    source = "\n\n".join(sources.values())
    filename = str(Path(__file__).resolve().with_suffix(".instrumented"))
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    scope = vars(kernel).copy()
    scope["_stamp"] = _stamp
    exec(compile(source, filename, "exec"), scope)
    return scope["_staged"]


_REGISTER = re.compile(r"%((?:rd|rs|r|p|f|fd|h|hh)\d+)\b")
_LOCATION = re.compile(r"\.loc\s+(\d+)\s+(\d+)")
_FILE = re.compile(r'^\s*\.file\s+(\d+)\s+"([^"]+)"', re.MULTILINE)
# Labels occupy the entire stripped line. Opcodes such as tcgen05.wait::ld also contain colons.
_LABEL = re.compile(r"^([\w.$]+):$")
_NO_DESTINATION = {"bar", "bra", "brx", "cp", "fence", "membar", "red", "ret", "st", "trap"}


def role_liveness(ptx):
    """Count PTX register words by role with branch-aware backward liveness."""
    lines_by_role = {}
    for role in ("_load", "_multiply", "_store"):
        source, first = inspect.getsourcelines(getattr(kernel, role).fn)
        lines_by_role[role] = range(first, first + len(source))
    source_ids = {int(number) for number, path in _FILE.findall(ptx)
                  if Path(path).name == "kernel.py"}
    instructions = []
    labels = {}
    source_line = -1
    for line in ptx.splitlines():
        line = line.split("//", 1)[0].strip()
        match = _LOCATION.match(line)
        if match:
            file_id, number = map(int, match.groups())
            source_line = number if file_id in source_ids else -1
            continue
        match = _LABEL.match(line)
        if match:
            labels[match[1]] = len(instructions)
            continue
        if not line.endswith(";") or line.startswith("."):
            continue

        predicate = ""
        if line.startswith("@"):
            predicate, line = line.split(None, 1)
        fields = line[:-1].split(None, 1)
        opcode = fields[0]
        operands = fields[1] if len(fields) == 2 else ""
        family = opcode.split(".", 1)[0]
        first_argument = operands.partition("}")[0] if operands.startswith("{") else operands.partition(",")[0]
        definitions = set(_REGISTER.findall(first_argument))
        no_result = (
            family in _NO_DESTINATION
            or opcode.startswith(("mbarrier.", "tcgen05.", "setmaxnreg.", "barrier."))
            and not opcode.startswith(("mbarrier.try_wait", "mbarrier.test_wait", "tcgen05.ld."))
        )
        if no_result or first_argument.startswith("["):
            definitions.clear()
        uses = set(_REGISTER.findall(operands)) - definitions
        uses.update(_REGISTER.findall(predicate))
        if predicate:
            uses.update(definitions)
        target = operands.split(",", 1)[0].strip() if family == "bra" else None
        fallthrough = family != "ret" and (target is None or bool(predicate))
        role = next((name for name, span in lines_by_role.items() if source_line in span), None)
        instructions.append((role, opcode, target, fallthrough, definitions, uses))

    before = [set() for _ in instructions]
    after = [set() for _ in instructions]
    while True:
        changed = False
        for index in reversed(range(len(instructions))):
            _, _, target, fallthrough, definitions, uses = instructions[index]
            successor = index + 1
            live = before[successor].copy() if fallthrough and successor < len(before) else set()
            if target in labels and labels[target] < len(before):
                live.update(before[labels[target]])
            entry = uses | (live - definitions)
            changed |= entry != before[index]
            before[index] = entry
            after[index] = live
        if not changed:
            break

    fp32 = set()
    fp16 = set()
    for role, opcode, _, _, definitions, uses in instructions:
        if role != "_store":
            continue
        if opcode.startswith("tcgen05.ld."):
            fp32.update(definitions)
        elif opcode.startswith("cvt.rn.f16") and uses & fp32:
            fp16.update(definitions)
        elif opcode.startswith("mov."):
            if uses & fp32:
                fp32.update(definitions)
            if uses & fp16:
                fp16.update(definitions)

    peaks = defaultdict(lambda: [0, 0, 0])
    operations = defaultdict(list)
    for index, (role, opcode, _, _, definitions, uses) in enumerate(instructions):
        if role is None:
            continue
        operations[role].append(opcode)
        if opcode.startswith("st.global") and uses & fp16 and before[index] & fp32:
            raise AssertionError("FP32 TMEM payload remains live at the global store")
        for live in (before[index], after[index], before[index] | definitions if opcode.startswith("cvt.") else set()):
            control = live - fp32 - fp16
            words = sum(2 if reg.startswith(("rd", "fd")) else 1 for reg in control)
            packed_bytes = sum(2 if reg.startswith(("rs", "h")) else 4 for reg in live & fp16)
            payload_bytes = 4 * len(live & fp32) + packed_bytes
            peaks[role][0] = max(peaks[role][0], words)
            peaks[role][1] = max(peaks[role][1], payload_bytes)
            if not live & fp32:
                peaks[role][2] = max(peaks[role][2], packed_bytes)
    assert fp32 and fp16, "PTX did not expose the drain load/convert def-use chain"
    for role, prefixes in (
        ("_load", ("mbarrier.try_wait", "mbarrier.arrive.expect_tx", "cp.async.bulk.tensor", "cp.async.bulk.tensor")),
        ("_multiply", ("mbarrier.try_wait", "mbarrier.try_wait", "tcgen05.mma", "tcgen05.commit", "tcgen05.commit")),
        ("_store", ("mbarrier.try_wait", "tcgen05.ld.", "tcgen05.wait::ld.",
                    "cvt.rn.f16", "mbarrier.arrive", "st.global")),
    ):
        ops = iter(operations[role])
        for prefix in prefixes:
            if not any(op.startswith(prefix) for op in ops):
                raise AssertionError(f"{role}: missing ordered PTX operation {prefix}")
    return peaks


def check_schedule(trace, tiles, beats, stages, grid):
    issued, sector, consumed, stage, acquired, acc_slot, drained, drain_slot = trace.cpu().tolist()
    assert stage[:tiles * beats].count(-1) == 0
    max_lead = 0
    for cta in range(grid):
        owned = list(range(cta, tiles, grid))
        work = [tile * beats + beat for tile in owned for beat in range(beats)]
        issued_times = [issued[index] for index in work]
        consumed_times = [consumed[index] for index in work]
        assert all(time > 0 for time in issued_times + consumed_times)
        assert issued_times == sorted(issued_times)
        assert consumed_times == sorted(consumed_times)
        for sequence, index in enumerate(work):
            tile, beat = divmod(index, beats)
            k_offset = ((beat + tile * 5) % beats) * (2048 // beats)
            assert divmod(sector[index], 2048) == (k_offset, k_offset)
            assert stage[index] == sequence % stages
            if sequence >= stages:
                assert consumed_times[sequence - stages] <= issued[index]
            lead = sum(time < consumed[index] for time in issued_times[sequence + 1:sequence + stages])
            max_lead = max(max_lead, lead)
        for ordinal, tile in enumerate(owned):
            assert acc_slot[tile] == drain_slot[tile] == ordinal % 2
            assert 0 < acquired[tile] <= consumed[tile * beats]
            assert consumed[(tile + 1) * beats - 1] <= drained[tile]
            if ordinal >= 2:
                assert drained[owned[ordinal - 2]] <= acquired[tile]
    return max_lead


def launch_case(instrumented, m, preset, caps):
    bm, bk, stages, warps = preset
    tiles = triton.cdiv(m, bm)
    beats = 2048 // bk
    options = {"device": "cuda", "dtype": torch.float16}
    a = torch.ones((m, 2048), **options)
    b = torch.ones((128, 2048), **options)
    c = torch.empty((m, 128), **options)
    a_desc = kernel.GluonDescriptor.from_tensor(
        a, [bm, bk], gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float16),
    )
    b_desc = kernel.GluonDescriptor.from_tensor(
        b, [128, bk], gl.NVMMASharedLayout.get_default_for([128, bk], gl.float16),
    )
    trace = torch.empty((8, tiles * beats), device=a.device, dtype=torch.int64)
    device_grid = min(tiles, torch.cuda.get_device_properties(a.device).multi_processor_count)
    for grid in (device_grid, 4):
        c.fill_(float("nan"))
        original = kernel._staged[(grid,)](a_desc, b_desc, c, m, stages, num_warps=warps)
        torch.cuda.synchronize()
        diff = (c.float() - 2048).abs().max().item()
        if diff != 0:
            print(f"M={m} grid={grid} ragged destination error", flush=True)
            print(f"PROBE FAIL max_diff={diff}", flush=True)
            raise AssertionError("destination coverage check failed")
        trace.fill_(-1)
        instrumented[(grid,)](a_desc, b_desc, c, m, trace, stages, num_warps=warps)
        torch.cuda.synchronize()
        lead = check_schedule(trace, tiles, beats, stages, grid)
        print(f"M={m} grid={grid} K_stride=5 beats={beats} stages={stages} lead={lead}", flush=True)
        if grid == 4:
            assert lead >= 1, "reduced grid observed no future issue"
    shared_payload = 2 * stages * bk * (bm + 128)
    print(f"M={m} shared={original.metadata.shared} operand_payload={shared_payload} "
          f"TMEM_payload={2 * 4 * 128 * bm} spills={original.n_spills}", flush=True)
    assert shared_payload <= original.metadata.shared <= shared_payload + 1024
    assert original.n_spills == 0
    peaks = role_liveness(original.asm["ptx"])
    for role, cap in zip(("_load", "_multiply", "_store"), caps, strict=True):
        words, conversion_bytes, fp16_bytes = peaks[role]
        print(f"M={m} role={role} control_words={words}/{cap} "
              f"max_payload_bytes_per_thread={conversion_bytes} "
              f"max_fp16_only_bytes_per_thread={fp16_bytes}", flush=True)
        assert 0 < words <= cap
    _, conversion_bytes, fp16_bytes = peaks["_store"]
    assert 0 < conversion_bytes * 32 * warps <= 6 * 128 * bm
    assert 0 < fp16_bytes * 32 * warps <= 2 * 128 * bm


if __name__ == "__main__":
    try:
        instrumented = add_trace()
        launch_case(instrumented, 8828, kernel._LARGE_PRESETS[9216], (56, 44, 244))
        launch_case(instrumented, 16294, kernel._LARGE_PRESETS["default"], (53, 42, 430))
    except AssertionError as error:
        print(f"probe contract failed: {error}", flush=True)
        print("PROBE FAIL max_diff=n/a")
    else:
        print("PROBE PASS max_diff=n/a")
        print("PROBE PASS max_diff=0.0")
