"""Trace the operand and accumulator ring handoffs for each persistent dispatch.

A diagnostic copy inserts markers. The untouched kernel supplies the SASS and
resource readings. The GPU trace measures issue-to-wait marker order on one CTA,
including software overlap windows, and does not measure hardware utilization.
"""

import argparse
from contextlib import nullcontext
import faulthandler
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from probe_d01_smoke import audit


ROOT = Path(__file__).resolve().parents[1]
CASES = {"wl17": 64, "wl38": 64, "wl39": 256, "wl29": 0, "wl0": 0, "wl37": 0, "wl40": 0}
EVENTS = (
    "load_free_enter", "load_issue", "operand_enter", "mma_issue", "load_release",
    "acc_free_enter", "acc_free_exit", "acc_ready_issue",
    "output_enter", "output_exit", "acc_release",
    "segment_read", "store_wait_enter", "store_wait_exit", "store_issue",
    "output_done", "exit_wait_enter", "exit_wait_exit",
)
TRACE_FIELDS = 32
TRACE_BEATS = 1024
CLOCK_BITS = 42
TAG_TILE_SHIFT = 6

MARKER = """
@gluon.jit
def _mark(trace, TRACE_PID: gl.constexpr, kind: gl.constexpr, beat, tile, slot, phase):
    if gl.program_id(0) == TRACE_PID:
        clock = gl.inline_asm_elementwise(
            "mov.u64 $0, %clock64;", "=l", [], dtype=gl.uint64, is_pure=False, pack=1,
        )
        tag = (tile << 6) | (slot << 1) | phase
        value = ((clock & ((1 << 42) - 1)) | (tag.to(gl.uint64) << 42))
        gl.store(trace + kind * 1024 + beat, value)
"""


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def diagnostic_source(source):
    def replace_once(before, after):
        nonlocal source
        if source.count(before) != 1:
            raise RuntimeError(f"Marker insertion expected one occurrence of {before!r}")
        source = source.replace(before, after)

    def marker(name, beat, tile, slot, phase):
        return f"_mark(trace, TRACE_PID, {EVENTS.index(name)}, {beat}, {tile}, {slot}, {phase})"

    def mark_before(statement, name, beat, tile, slot, phase):
        indent = statement[:len(statement) - len(statement.lstrip())]
        replace_once(statement, f"{indent}{marker(name, beat, tile, slot, phase)}\n{statement}")

    def mark_after(statement, name, beat, tile, slot, phase):
        indent = statement[:len(statement) - len(statement.lstrip())]
        replace_once(statement, f"{statement}\n{indent}{marker(name, beat, tile, slot, phase)}")

    replace_once("@gluon.jit\ndef _tile_origin", MARKER + "\n\n@gluon.jit\ndef _tile_origin")
    for name, initial_arg in (("_read_tiles", "a"), ("_multiply_tiles", "m"), ("_write_tiles", "c"),
                              ("_matmul", "a")):
        replace_once(f"def {name}({initial_arg},", f"def {name}(trace, TRACE_PID: gl.constexpr, {initial_arg},")
        if name != "_matmul":
            replace_once(f"({name}, (", f"({name}, (trace, TRACE_PID, ")

    mark_before("            mbarrier.wait(load_free.index(index), phase ^ 1)",
                "load_free_enter", "step", "tile", "index", "phase ^ 1")
    mark_before("            tma.async_copy_global_to_shared(a, [row, k * TK], ready, a_ring.index(index))",
                "load_issue", "step", "tile", "index", "phase")
    mark_before("        mbarrier.wait(acc_free.index(acc_index), acc_phase ^ 1)",
                "acc_free_enter", "wave", "tile", "acc_index", "acc_phase ^ 1")
    mark_after("        out = acc.index(acc_index)",
               "acc_free_exit", "wave", "tile", "acc_index", "acc_phase ^ 1")
    mark_before("            mbarrier.wait(load_ready.index(index), phase)",
                "operand_enter", "step", "tile", "index", "phase")
    mark_after("            operand_b = b_ring.index(index)",
               "mma_issue", "step", "tile", "index", "phase")
    mark_before("            tcgen05_commit(load_free.index(index))",
                "load_release", "step", "tile", "index", "phase")
    mark_before("        tcgen05_commit(acc_ready.index(acc_index))",
                "acc_ready_issue", "wave", "tile", "acc_index", "acc_phase")
    mark_before("        mbarrier.wait(acc_ready.index(acc_index), acc_phase)",
                "output_enter", "wave", "tile", "acc_index", "acc_phase")
    mark_after("        slot = acc.index(acc_index)",
               "output_exit", "wave", "tile", "acc_index", "acc_phase")
    direct_release = "\n            mbarrier.arrive(acc_free.index(acc_index), count=1)"
    replace_once(direct_release,
                 f"\n            {marker('acc_release', 'wave', 'tile', 'acc_index', 'acc_phase')}"
                 + direct_release)
    mark_before("                    mbarrier.arrive(acc_free.index(acc_index), count=1)",
                "acc_release", "wave", "tile", "acc_index", "acc_phase")
    replace_once("            for segment in gl.static_range(TN // EPI):",
                 "            for segment in gl.static_range(TN // EPI):\n"
                 "                segment_beat = wave * (TN // EPI) + segment")
    mark_before("                values = _load_output(slot.slice(segment * EPI, EPI))",
                "segment_read", "segment_beat", "tile", "segment", "0")
    mark_before("                tma.store_wait(pendings=0)",
                "store_wait_enter", "segment_beat", "tile", "segment", "0")
    mark_after("                temp.store(values)",
               "store_wait_exit", "segment_beat", "tile", "segment", "0")
    mark_before("                tma.async_copy_shared_to_global(c, [row, col + segment * EPI], temp)",
                "store_issue", "segment_beat", "tile", "segment", "0")
    replace_once("        wave += 1\n    if EPI != 0:\n        tma.store_wait(pendings=0)",
                 f"        {marker('output_done', 'wave', 'tile', 'acc_index', 'acc_phase')}\n"
                 "        wave += 1\n"
                 "    if EPI != 0:\n"
                 f"        {marker('exit_wait_enter', 'wave', '0', '0', '0')}\n"
                 "        tma.store_wait(pendings=0)\n"
                 f"        {marker('exit_wait_exit', 'wave', '0', '0', '0')}")
    return source


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_trace(trace, m, tm, tn, tk, stages, workers, slots, epi, pid):
    tiles = list(range(pid, triton.cdiv(m, tm) * (4096 // tn), workers))
    slices = 4096 // tk
    segments = tn // epi if epi else 0
    require(len(tiles) * max(slices, segments) < TRACE_BEATS, "Trace buffer too small")

    def stamp(event, beat, tile, slot, phase):
        stored = trace[EVENTS.index(event)][beat]
        tag = (tile << TAG_TILE_SHIFT) | (slot << 1) | phase
        require(stored > 0 and stored >> CLOCK_BITS == tag,
                f"{event} beat={beat} expected tile={tile} slot={slot} phase={phase} got={stored}")
        return stored & ((1 << CLOCK_BITS) - 1)

    def ordered(message, *clocks):
        require(all(left <= right for left, right in zip(clocks, clocks[1:])), f"{message}: {clocks}")

    load_issues, operand_waits, mma_issues, load_releases = [], [], [], []
    releases, acc_drains, store_drains = [], [], []
    pending_store = None
    store_overlaps = 0
    for wave, tile in enumerate(tiles):
        slot, phase = wave % slots, wave // slots & 1
        acc_enter = stamp("acc_free_enter", wave, tile, slot, phase ^ 1)
        acc_exit = stamp("acc_free_exit", wave, tile, slot, phase ^ 1)
        ordered("free accumulator wait", acc_enter, acc_exit)
        if wave >= slots:
            ordered("accumulator slot recycling", releases[wave - slots], acc_exit)
        for k in range(slices):
            step = wave * slices + k
            ring_slot, ring_phase = step % stages, step // stages & 1
            free_enter = stamp("load_free_enter", step, tile, ring_slot, ring_phase ^ 1)
            operand_wait = stamp("operand_enter", step, tile, ring_slot, ring_phase)
            copy_issue = stamp("load_issue", step, tile, ring_slot, ring_phase)
            mma_issue = stamp("mma_issue", step, tile, ring_slot, ring_phase)
            load_release = stamp("load_release", step, tile, ring_slot, ring_phase)
            ordered("TMA issue and operand acquire", free_enter, copy_issue, mma_issue)
            ordered("MMA waits on its tile and slice", acc_exit, operand_wait, mma_issue, load_release)
            if step >= stages:
                ordered("operand slot recycling", load_releases[step - stages], copy_issue)
            load_issues.append(copy_issue)
            operand_waits.append(operand_wait)
            mma_issues.append(mma_issue)
            load_releases.append(load_release)
        committed = stamp("acc_ready_issue", wave, tile, slot, phase)
        out_enter = stamp("output_enter", wave, tile, slot, phase)
        out_exit = stamp("output_exit", wave, tile, slot, phase)
        release = stamp("acc_release", wave, tile, slot, phase)
        done = stamp("output_done", wave, tile, slot, phase)
        releases.append(release)
        ordered("epilogue acquires its own accumulator", load_releases[-1], committed, out_exit, release, done)
        ordered("epilogue wait", out_enter, out_exit)
        acc_drains.append((tile, slot, phase, committed - out_enter, out_exit - committed))
        last = out_exit
        for segment in range(segments):
            beat = wave * segments + segment
            read = stamp("segment_read", beat, tile, segment, 0)
            wait = stamp("store_wait_enter", beat, tile, segment, 0)
            wait_exit = stamp("store_wait_exit", beat, tile, segment, 0)
            issue = stamp("store_issue", beat, tile, segment, 0)
            ordered("segment read and staging reuse", last, read, wait, wait_exit, issue, done)
            if pending_store is not None:
                ordered("prior store and next segment", pending_store, read, wait, wait_exit)
                store_overlaps += int(pending_store < read < wait)
            if segment == segments - 1:
                ordered("last segment releases TMEM before store issue", read, release, issue)
            pending_store = issue
            last = issue
        if epi:
            ordered("epilogue completes its tile", last, done)

    if epi:
        drain_enter = stamp("exit_wait_enter", len(tiles), 0, 0, 0)
        drain_exit = stamp("exit_wait_exit", len(tiles), 0, 0, 0)
        ordered("final TMA drain", pending_store, drain_enter, drain_exit)
        store_drains = [final - pending_store for final in (drain_enter, drain_exit)]
        require(store_overlaps, "No store/reload overlap window in the trace")

    prewarm = sum(t < mma_issues[0] for t in load_issues[:stages])
    require(prewarm > 0, "No operand issue before first MMA")
    copy_overlaps = [
        (i, j, load_issues[j] - start)
        for i, start in enumerate(mma_issues[:-1])
        for j in range(i + 1, min(i + stages + 1, len(load_issues)))
        if start < load_issues[j] < mma_issues[i + 1]
    ]
    require(copy_overlaps, "No MMA/copy overlap window in the trace")
    anchors = sorted({0, stages, slices - 1, len(load_issues) - 1} |
                     {i * slices for i in range(1, len(tiles))})
    checks = [(i, tiles[i // slices], i % slices, i % stages, i // stages & 1,
               operand_waits[i] - load_issues[i], mma_issues[i] - load_issues[i]) for i in anchors]
    print(f"  operand: prewarm_issue_beats={prewarm} startup/reuse/exit "
          f"(step,tile,k,slot,phase,wait-enter-minus-issue,wait-exit-minus-issue)={checks}", flush=True)
    print(f"  mma/copy: windows={len(copy_overlaps)} "
          f"(mma_step,copy_step,issue_clock_delta)={copy_overlaps[:3] + copy_overlaps[-3:]}", flush=True)
    print(f"  accumulator: (tile,slot,phase,issue-minus-wait-enter,wait-exit-minus-issue)="
          f"{acc_drains} recycle_count={max(0, len(tiles) - slots)}", flush=True)
    print(f"  store: segments_per_tile={segments} reload_windows={store_overlaps} "
          f"final_drain_enter/exit_minus_issue={store_drains}", flush=True)
    return len(tiles), prewarm, len(copy_overlaps), max(0, len(tiles) - slots), store_overlaps


def capture(module, a, b, c):
    calls = []

    def record(*args, grid, warmup, **kwargs):
        calls.append((args, grid, kwargs))

    with patch.object(module._matmul, "run", record):
        module.run(a, b, c)
    require(len(calls) == 1, "Expected one persistent dispatch")
    return calls[0]


def cross_compile(jit, args, kwargs, cc):
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    from triton.experimental.gluon._runtime import GluonASTSource
    from triton.runtime.jit import create_function_from_signature

    target = GPUTarget("cuda", cc, 32)
    backend = make_backend(target)
    binder = create_function_from_signature(jit.signature, jit.params, backend)
    bound, specialized, options = binder(*args, **kwargs)
    options, signature, constexprs, attrs = jit._pack_args(backend, kwargs, bound, specialized, options)
    return triton.compile(GluonASTSource(jit, signature, constexprs, attrs), target=target,
                          options=vars(options))


def disassemble(binary, options, check=True):
    bundled = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "nvdisasm"
    executable = shutil.which("nvdisasm") or bundled
    completed = subprocess.run([executable, *options, str(binary)], text=True, check=check,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return completed if not check else completed.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", type=int, metavar="CC")
    options = parser.parse_args()
    worker_cap = min(int(os.environ.get("FK_TARGET_SMS") or 148), 148)
    os.environ["FK_TARGET_SMS"] = str(worker_cap)
    os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
    source_file = ROOT / "kernel.py"
    source = source_file.read_text()
    digest = sha256(source_file.read_bytes()).hexdigest()
    original = load_module("d02_candidate", source_file)
    problem = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    group = {entry["name"]: entry["workload"] for entry in problem["group"]}
    compile_only = options.compile_only is not None
    device = "meta" if compile_only else torch.device("cuda", torch.cuda.current_device())
    cc = options.compile_only if compile_only else int("".join(map(str, torch.cuda.get_device_capability(device))))
    props = SimpleNamespace(multi_processor_count=worker_cap, name="Offline compilation")
    if not compile_only:
        props = torch.cuda.get_device_properties(device)
        worker_cap = min(worker_cap, props.multi_processor_count)
    print(f"source_sha256={digest} target_cc={cc} device={props.name} worker_cap={worker_cap} "
          f"triton={triton.__version__}", flush=True)

    summary = []
    with TemporaryDirectory(prefix="d02-", dir=ROOT / "notes") as temp_dir:
        temp = Path(temp_dir)
        os.environ["TRITON_CACHE_DIR"] = str(temp / "cache")
        diagnostic_file = temp / "trace_kernel.py"
        diagnostic_file.write_text(diagnostic_source(source))
        diagnostic = load_module("d02_trace_kernel", diagnostic_file)
        b = torch.empty((4096, 4096), dtype=torch.float16, device=device)
        if not compile_only:
            b.fill_(0.125)
        for name, tile in CASES.items():
            workload = group[name]
            m = workload["axes"]["M"]
            a = torch.empty((m, 4096), dtype=torch.float16, device=device)
            c = torch.empty_like(a)
            device_patch = patch.object(torch.cuda, "get_device_properties", return_value=props)
            with device_patch if compile_only else nullcontext():
                args, grid, kwargs = capture(original, a, b, c)
            _, _, _, _, _, tm, tn, tk, stages, workers, swap, slots, group_size, epi = args
            require(grid == (workers,) and 0 < workers <= worker_cap, "Invalid trace grid")
            require(tile < triton.cdiv(m, tm) * (4096 // tn), "Requested trace tile is outside the grid")
            pid = tile % workers
            print(f"{name} id={workload['uuid']} M={m} tile={tm}x{tn}x{tk} stages={stages} "
                  f"acc_slots={slots} group={group_size} swap={swap} epi={epi} workers={workers} "
                  f"trace_cta={pid}", flush=True)
            trace = torch.zeros((TRACE_FIELDS, TRACE_BEATS), dtype=torch.int64, device=device)
            if compile_only:
                compiled = cross_compile(original._matmul, args, kwargs, cc)
                instrumented = cross_compile(diagnostic._matmul, (trace, pid, *args), kwargs, cc)
            else:
                faulthandler.dump_traceback_later(60, exit=True)
                a.fill_(0.125)
                compiled = original._matmul.warmup(*args, grid=grid, **kwargs)
                instrumented = diagnostic._matmul.warmup(trace, pid, *args, grid=grid, **kwargs)
            peaks, sass_overlap = inspect_binary(
                compiled, temp / f"{name}.cubin", source, tm, tn, tk, stages, slots, epi,
            )
            if not compile_only:
                for variant, cubin in (("candidate", compiled), ("instrumented", instrumented)):
                    cubin._init_handles()
                    print(f"  {variant} {audit(cubin, static_shared(cubin))} spills={cubin.n_spills}", flush=True)
                require(compiled.n_spills == 0, f"{name} candidate has spills")
                print(f"{name} stage=launch", flush=True)
                diagnostic._matmul[grid](trace, pid, *args, **kwargs)
                print(f"{name} stage=synchronize", flush=True)
                torch.cuda.synchronize(device)
                try:
                    metrics = check_trace(trace.cpu().tolist(), m, tm, tn, tk, stages, workers, slots, epi, pid)
                except RuntimeError:
                    print("PROBE FAIL max_diff=n/a", flush=True)
                    raise
                summary.append(f"{name}: grid={workers} cta={pid} trace={metrics} "
                               f"gpr_peaks={peaks} staged_sass={sass_overlap}")
                faulthandler.cancel_dump_traceback_later()
    if not compile_only:
        print(f"[MEASURED] source_sha256={digest} cc={cc} worker_cap={worker_cap}", flush=True)
        print("trace=(tiles,prologue depth,MMA/copy windows,acc slot reuses,store marker windows)")
        print("gpr_peaks=(producer,MMA,output); staged_sass=(reload after/before store,conversion windows)")
        print("\n".join(summary), flush=True)
        print("PROBE PASS max_diff=n/a", flush=True)


def static_shared(compiled):
    from cuda.bindings import driver

    status, size = driver.cuFuncGetAttribute(
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, compiled.function,
    )
    require(status == driver.CUresult.CUDA_SUCCESS, f"Static shared memory query failed: {status}")
    return size


PC = re.compile(r"^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;")
LOCATION = re.compile(r'//## File "([^"]+)", line (\d+)')
COUNTS = re.compile(r"//\s*\|(\s*\d*\s*)\|(\s*\d*\s*)\|(\s*\d*\s*)\|(\s*\d*\s*)\|")
GPR = re.compile(r"\bR(\d+)\b")
SPILL = re.compile(r"(?:^|\s)(?:LDL|STL)(?:\.|\s)")


def regcount_copy(raw, sass):
    # Some nvdisasm versions reject EIATTR_REGCOUNT=255 in live-range mode.
    # The copy is analysis-only, with unchanged instructions and unused R254.
    highest = max(map(int, GPR.findall(sass)))
    require(highest < 253, "Cannot trim the disassembler's unused register namespace")
    altered = re.sub(rb"\x04\x2f\x08\x00(.{4})\xff\x00\x00\x00",
                     lambda match: match[0][:-4] + struct.pack("<I", 254), raw, flags=re.DOTALL)
    require(altered != raw, "Cannot locate EIATTR_REGCOUNT for nvdisasm")
    return altered


def segment_lines(source):
    anchors = (
        ("load_wait", "mbarrier.wait(load_free.", "A/B shared ring slot; slot address, phase and wait predicate"),
        ("load_issue", "tma.async_copy_global_to_shared(", "A/B shared-memory destinations, TMA and barrier addresses, coordinates"),
        ("acc_reuse", "mbarrier.wait(acc_free.", "prior tile TMEM slot; free slot address, phase and wait predicate"),
        ("mma_wait", "mbarrier.wait(load_ready.", "current A/B shared ring slot; ready address, phase and wait predicate"),
        ("mma_chain", "tcgen05_mma(", "A/B shared, FP32 accumulator TMEM; operand descriptors, accumulator address and predicates"),
        ("release_operand", "tcgen05_commit(load_free.", "last MMA of slice; load free barrier address"),
        ("publish_acc", "tcgen05_commit(acc_ready.", "last MMA of tile; accumulator ready barrier address"),
        ("out_wait", "mbarrier.wait(acc_ready.", "FP32 accumulator TMEM; slot address, phase and wait predicate"),
        ("release_acc", "mbarrier.arrive(acc_free.", "accumulator free barrier address, arrival mask"),
        ("direct_address", "gl.arange(", "out tile row/column address arithmetic and mask"),
        ("direct_store", "gl.store(out", "converted FP16 output, transient copies, addresses and row predicates"),
        ("stage_write", "temp.store(values)", "converted FP16 segment and transient copies, shared addresses"),
        ("stage_fence", "fence_async_shared()", "shared FP16 segment, async proxy fence"),
        ("stage_issue", "tma.async_copy_shared_to_global(", "shared FP16 segment, output descriptor and coordinates"),
    )
    by_line = {}
    for i, line in enumerate(source.splitlines(), 1):
        for name, pattern, fragments in anchors:
            if pattern in line:
                by_line[i] = name, fragments
        if "tma.store_wait" in line:
            name = "stage_wait" if line.startswith("                ") else "exit_drain"
            by_line[i] = name, "outstanding bulk group; shared slot held until completion"
    return by_line


def inspect_binary(compiled, binary, source, tm, tn, tk, stages, slots, epi):
    raw = compiled.asm["cubin"]
    binary.write_bytes(raw)
    sass = disassemble(binary, ["-c", "-gi"])
    live = disassemble(binary, ["-c", "-lrm", "count"], check=False)
    if live.returncode and "Invalid register count : '255'" in live.stderr:
        analysis = binary.with_suffix(".analysis.cubin")
        analysis.write_bytes(regcount_copy(raw, sass))
        require(disassemble(analysis, ["-c", "-gi"]) == sass, "Disassembly changed in the analysis copy")
        live = disassemble(analysis, ["-c", "-lrm", "count"], check=False)
        print("  nvdisasm analysis copy: trimmed unused register namespace to 254", flush=True)
    require(live.returncode == 0, live.stderr)
    require(not SPILL.search(sass), "Uninstrumented SASS contains thread-local traffic")
    counts = {}
    for line in live.stdout.splitlines():
        instruction, columns = PC.match(line), COUNTS.search(line)
        if instruction and columns:
            counts[instruction[1]] = tuple(int(n or 0) for n in map(str.strip, columns.groups()))

    sections = segment_lines(source)
    rows = {}
    epilogue_sequence = []
    location = None
    role_caps = [int(cap, 16) for cap in re.findall(r"USETMAXREG.DEALLOC.CTAPOOL (0x[0-9a-f]+)", sass)]
    require(len(role_caps) >= 2, "Could not identify producer and MMA register allocations")
    meta = compiled.metadata
    gpr_cap = min(255, 65536 // (meta.num_warps * 32))
    producer_cap, mma_cap = role_caps[:2]
    worker_rows = {
        "load_wait": producer_cap, "load_issue": producer_cap, "acc_reuse": mma_cap,
        "mma_wait": mma_cap, "mma_chain": mma_cap, "release_operand": mma_cap, "publish_acc": mma_cap,
    }
    require(meta.shared <= 227 * 1024 and 0 < meta.tmem_size <= 512, "Compiled resource bounds exceeded")
    print(f"  [MEASURED, cubin] binary_sha256={sha256(raw).hexdigest()} warps={meta.num_warps} "
          f"dynamic_smem={meta.shared}B tmem_columns={meta.tmem_size} local_memory_ops=0", flush=True)
    print(f"  [ESTIMATE] one CTA per SM from shared-memory occupancy; "
          f"A/B rings={stages * tm * tk * 2}/{stages * tn * tk * 2}B "
          f"barriers={(stages + slots) * 2 * 8}B output_staging={tm * epi * 2}B "
          f"TMEM accumulator_slots={slots}; predicates and uniform GPR reported separately",
          flush=True)
    for line in sass.splitlines():
        if line.startswith("//---------------------") and " .text." in line and " .text._matmul " not in line:
            break
        annotated = LOCATION.search(line)
        if annotated:
            location = int(annotated[2]) if Path(annotated[1]).name == "kernel.py" else None
        instruction = PC.match(line)
        if not instruction or instruction[1] not in counts:
            continue
        pc, op = instruction.groups()
        description = sections.get(location)
        if op.startswith("LDTM."):
            description = "out_read", "FP32 TMEM fragment into GPR, TMEM address and transient load results"
        elif op.startswith("F2FP.") or op.startswith("F2F.F16"):
            description = "convert", "FP32 source fragment through conversion, packed FP16 and temporary copies"
        if description:
            name, fragments = description
            if name in {"load_wait", "acc_reuse", "mma_wait", "out_wait"} and "TRYWAIT" not in op:
                continue
            rows.setdefault((name, fragments), []).append((pc, *counts[pc], op.split()[0]))
            if (name in {"out_read", "convert"} or "UTMASTG." in op
                    or (name == "stage_wait" and "DEPBAR" in op)):
                epilogue_sequence.append((pc, name, op))

    required = {"load_wait", "load_issue", "mma_wait", "mma_chain", "publish_acc", "out_wait", "out_read"}
    required |= {"stage_wait", "stage_write", "stage_issue", "exit_drain"} if epi else {"direct_store"}
    require(required <= {name for name, _ in rows},
            f"Unmapped SASS segments: {sorted(required - {name for name, _ in rows})}")
    peaks = [0, 0, 0]
    for (name, fragments), instructions in rows.items():
        pc, gpr, pred, uniform, upred, op = max(instructions, key=lambda instr: instr[1])
        cap = min(gpr_cap, worker_rows.get(name, gpr_cap))
        role = 0 if name.startswith("load_") else 1 if name in worker_rows else 2
        peaks[role] = max(peaks[role], gpr)
        print(f"    {name}: pc=0x{pc} {op} live_peak={gpr} GPR/thread "
              f"(pred={pred}, UGPR/warp={uniform}, uniform_pred={upred} at peak) "
              f"[ESTIMATE] cap={cap} GPR/thread; {fragments}", flush=True)
        require(gpr <= cap, f"{name}: GPR live set {gpr} exceeds budget {cap}")
    return tuple(peaks), staged_instruction_order(epilogue_sequence) if epi else "-"


def staged_instruction_order(sequence):
    store = None
    load = None
    conversions = []
    windows = []
    for pc, name, op in sequence:
        if name == "out_read":
            load = pc
        elif "UTMASTG." in op:
            store = pc
            conversions = []
        elif name == "convert" and store is not None:
            conversions.append(pc)
        elif name == "stage_wait" and store is not None:
            windows.append((store, load, pc, len(conversions)))
            store = None
    require(windows and all(load is not None for _, load, _, _ in windows),
            "Missing staged-store instruction windows")
    print("  SASS segment windows (preceding UTMASTG PC, next LDTM PC, DEPBAR PC, "
          f"conversions between store and wait)={windows}", flush=True)
    return (sum(store < load < wait for store, load, wait, _ in windows),
            sum(load < store for store, load, _, _ in windows),
            sum(bool(count) for _, _, _, count in windows))


if __name__ == "__main__":
    main()
