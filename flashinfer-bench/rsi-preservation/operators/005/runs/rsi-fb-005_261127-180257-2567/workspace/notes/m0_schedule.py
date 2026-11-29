"""Check seed issue order and register residency on the exact dispatched builds."""

from contextlib import redirect_stdout
import csv
import io
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.dont_write_bytecode = True
import m0_smoke as smoke

kernel = smoke.kernel
torch = smoke.torch
triton = smoke.triton

NATIVE_CAPS = {
    "gemv_direct_2": (32, 10, 15),
    "mma_8_16_7_8_swap": (56, 11, 37, 31),
    "mma_16_8_7_8_normal": (54, 8, 36, 31),
    "mma_16_16_7_8_normal": (75, 15, 37, 31),
    "mma_32_16_7_8_normal": (112, 38, 43, 38),
    "mma_32_32_8_7_normal": (121, 37, 37, 41),
}
TENSOR = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
SPILLS = (
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
)
PROFILE_CASES = (
    ("wl0", 1, 0), ("wl7", 4, 0), ("wl4", 16, 0), ("wl1", 32, 0),
    ("wl16", 53, 0), ("wl13", 56, 0), ("wl10", 63, 0), ("wl2", 80, 0),
    ("wl3", 901, 10), ("wl8", 14104, 31), ("wl9", 11948, 27),
    ("vector", 53, 0), ("unaligned", 901, 0),
)
SAMPLES = 3


def sass_functions(cubin):
    with TemporaryDirectory(dir=smoke.ROOT) as tmp:
        path = Path(tmp) / "kernel.cubin"
        path.write_bytes(cubin)
        disassembly = subprocess.check_output(["nvdisasm", "-c", "-lrm", "narrow", path], text=True)
    functions = {}
    for line in disassembly.splitlines():
        symbol = re.search(r"\.type\s+([^,]+),@function", line)
        if symbol:
            instructions = functions.setdefault(symbol[1], [])
        ins = re.match(r"\s*/\*([0-9a-f]+)\*/\s*(?:(@!?\w+)\s+)?(\S+)([^;]*);\s*//\s*\|\s*(\d+) ([^|]+)", line)
        if ins:
            instructions.append((ins[1], ins[3], ins[4].strip(), int(ins[5]), ins[6], ins[2]))
    return functions


def positions(code, prefix):
    return [index for index, row in enumerate(code) if row[1].startswith(prefix)]


def peak(code):
    return max(row[3] for row in code)


def peaks(code, *cuts):
    ends = (0, *cuts, len(code))
    return tuple(peak(code[a:b]) for a, b in zip(ends, ends[1:]))


def bounded(actual, caps):
    assert len(actual) == len(caps) and all(x <= cap for x, cap in zip(actual, caps)), (actual, caps)


def no_spill(code):
    assert not positions(code, ("LDL", "STL")), "local-memory load or store in cubin"


def native_schedule(name, code):
    no_spill(code)
    cta, = positions(code, "BAR.SYNC")
    pack = positions(code, "F2FP")[0]
    if name.startswith("gemv"):
        first_shuffle, *other_shuffles = positions(code, "SHFL")
        assert len(positions(code[:first_shuffle], "LDG.E")) == 3
        assert first_shuffle < other_shuffles[-1] < cta < pack < positions(code, "STG")[0]
        return peaks(code, first_shuffle, cta)
    arrive, = positions(code, "UCGABAR_ARV")
    wait, = positions(code, "UCGABAR_WAIT")
    peer, = positions(code, "SYNCS.PHASECHK")
    assert positions(code, "HMMA")[-1] < arrive < cta < wait < positions(code, "STAS")[0] < peer < pack
    assert positions(code[arrive:cta], "STS") and positions(code[peer:pack], "LDS")
    assert positions(code, "MAPA") or positions(code, "LEA")
    if name == "mma_32_16_7_8_normal":
        # Each rank's load and four additions share a predicate excluding that rank.
        reduce = code[peer:pack]
        loads = [reduce[i][5] for i in positions(reduce, "LDS.128")]
        adds = [reduce[i][5] for i in positions(reduce, "FADD")]
        assert len(set(loads)) == 7 and None not in loads
        assert adds == [predicate for predicate in loads for _ in range(4)]
        assert code[positions(code, "SYNCS.ARRIVE.TRANS64")[0]][5]
        assert any(row[1] == "EXIT" and row[5] for row in code[wait:peer])
    return peaks(code, arrive, wait, peer)


def wait_operands(line):
    return re.findall(r"%[\w#]+", line.split(" : ")[0])


def mma_operands(line):
    assert "{is_async}" in line
    refs = wait_operands(line)
    return refs[-2], refs[:2]


def tma_schedule(build, code, store, tk):
    no_spill(code)
    assert build.metadata.num_stages == 4
    assert (build.metadata.shared, build.metadata.tmem_size) == (
        (102448, 32) if store else (196656, 256)
    )
    ir = build.asm["ttgir"]
    copy = "ttng.async_tma_copy_global_to_local"
    first = ir.index("iter_args", ir.index(copy))
    fill = ir[:first]
    loop, drain = re.split(r"\n\s*\} loc\(", ir[first:], maxsplit=1)
    loads = [line.strip() for line in fill.splitlines() if copy in line]
    waits = [line.strip() for line in fill.splitlines() if "ttng.wait_barrier" in line]
    initial_mma, = [line for line in fill.splitlines() if "ttng.tc_gen5_mma" in line]
    ready, phase, _ = wait_operands(waits[0])
    assert len(waits) == 1 and phase == "%c0_i32" and len(loads) == 8
    for tile in range(4):
        a, b = loads[tile * 2:tile * 2 + 2]
        assert f", %c{tile * tk}_i32]" in a and f", %c{tile * tk}_i32]" in b
        assert wait_operands(a)[-2] == wait_operands(b)[-2]
    assert ready == wait_operands(loads[0])[-2]
    assert fill.index(loads[5]) < fill.index(waits[0]) < fill.index(initial_mma) < fill.index(loads[6])

    carried = re.findall(r"(%\w+) = (%\w+)", loop.split(") ->", 1)[0])
    result = re.search(r"(%\w+):\d+ = scf.for[^\n]+$", fill.rstrip())[1]
    yield_values = wait_operands(next(line for line in loop.splitlines() if "scf.yield" in line))
    current_mma, = [line for line in loop.splitlines() if "ttng.tc_gen5_mma" in line]
    acquire, retire = [line for line in loop.splitlines() if "ttng.wait_barrier" in line]
    assert loop.index(acquire) < loop.index(current_mma) < loop.index(retire) < loop.index(copy)
    prev_barrier, prev_phase, *prev_pair = wait_operands(retire)
    previous = [prev_barrier, prev_phase, *prev_pair]
    indices = [next(i for i, (arg, _) in enumerate(carried) if arg == value) for value in previous]
    first_barrier, first_pair = mma_operands(initial_mma)
    assert [carried[i][1] for i in indices] == [first_barrier, "%c0_i32", *first_pair]
    current_barrier, current_pair = mma_operands(current_mma)
    assert [yield_values[i] for i in (indices[0], *indices[2:])] == [current_barrier, *current_pair]
    refill = [line for line in loop.splitlines() if copy in line]
    assert len(refill) == 2
    assert wait_operands(refill[0])[-2:] == wait_operands(refill[1])[-2:]
    ready_refs = wait_operands(acquire)

    def definition(value):
        return next(line.strip() for line in loop.splitlines() if f"{value} = " in line)

    def slot(value):
        index = re.search(r"ttg.memdesc_index %\w+\[(%\w+)\]", definition(value))
        return index[1]

    transposed = wait_operands(definition(current_pair[1]))[1]
    assert slot(ready_refs[0]) == slot(current_pair[0]) == slot(transposed)
    refill_slot = slot(wait_operands(refill[0])[-2])
    assert all(slot(wait_operands(item)[-3]) == refill_slot for item in refill)
    previous_slot, = [i for i, arg in enumerate(carried) if arg[1] == "%c3_i32"]
    assert yield_values[previous_slot] == refill_slot
    assert re.search(rf"arith.addi {carried[previous_slot][0]}, %c1_i32", loop)
    final_wait = next(line for line in drain.splitlines() if "ttng.wait_barrier" in line)
    assert wait_operands(final_wait) == [f"{result}#{i}" for i in indices]
    assert drain.index(final_wait) < drain.index("ttng.tmem_load") < drain.index("arith.truncf")
    assert re.search(r"arith.addi %\w+, %c4_i32", loop)
    assert re.search(rf"arith.cmpi slt, %\w+, %c{7168 // tk - 4}_i32", loop)
    assert len(re.findall(r"ttg.local_alloc.+memdesc<4x\d+x\d+xf16", ir)) == 2

    ptx = build.asm["ptx"]
    for op in ("ld", "st"):
        assert f"tcgen05.wait::{op}.sync.aligned" in ptx
    store_wait = "ttng.async_tma_store_wait {pendings = 0 : i32}"
    if store:
        assert drain.count(store_wait) == 2
        assert drain.index(store_wait) < drain.index("ttg.local_store") < drain.index(
            "ttng.async_tma_copy_local_to_global"
        ) < drain.rindex(store_wait)
        assert "cp.async.bulk.commit_group" in ptx
    else:
        assert store_wait not in ir and "tt.store" in drain
    phase_waits = positions(code, "SYNCS.PHASECHK")
    tma = positions(code, "UTMALDG")
    mma = positions(code, "UTCHMMA")
    commit = positions(code, "UTCBAR")
    readback = positions(code, "LDTM")[0]
    assert len(tma) == 10 and tma[5] < phase_waits[0] < mma[0] < commit[0] < tma[6]
    assert tma[7] < phase_waits[1] < mma[8 if store else 4] < commit[-1] < phase_waits[2] < tma[8]
    assert tma[-1] < phase_waits[3] < readback
    assert bool(positions(code, "UTMASTG")) == store
    tail = code[readback:positions(code, "UTMASTG" if store else "STG")[-1] + 1]
    issue = max(peak(code[positions(code, "STTM")[0]:readback]), peak(code[phase_waits[4]:]))
    return (issue, peak(tail)), (issue, readback_live(tail))


def live_registers(marks, wanted):
    return {reg for reg, mark in enumerate(marks) if mark in wanted}


def readback_live(code):
    """Only deduct live words defined by TMEM readback up to the instruction that packs them."""
    pending = set()
    maximum = 0
    for _, op, args, count, marks, _ in code:
        defs = live_registers(marks, "^x")
        if op.startswith("LDTM"):
            assert defs and int(re.match(r"R(\d+)", args)[1]) in defs
            pending.update(defs)
        maximum = max(maximum, count - len(pending & live_registers(marks, ":^vx")))
        if not op.startswith("LDTM"):
            pending.difference_update(defs)
        if op.startswith("F2FP"):
            words = [int(reg) for reg in re.findall(r"\bR(\d+)", args)]
            assert len(words) == 3 and set(words[1:]) <= pending | defs
            pending.difference_update(words[1:])
    assert not pending
    return maximum


def strided_schedule(build, code, vector):
    no_spill(code)
    assert build.metadata.num_stages == 3 and not build.metadata.tmem_size
    before, body = build.asm["ttgir"].split("scf.for", 1)
    body, tail = body.split("scf.yield", 1)
    assert re.search(r"tt\.dot.*tensor<32x32xf32", body)
    prefill = before.count("ttg.async_copy_global_to_local")
    if vector:
        assert prefill == 4 and body.count("ttg.async_copy_global_to_local") == 2
        assert body.index("ttg.async_wait") < body.index("ttg.local_load") < body.index("tt.dot")
        assert "%c2_i32" in body and "async.token" in tail
    else:
        assert prefill == 0 and body.count("tt.load") == 2
        assert body.rindex("tt.load") < body.index("tt.dot")
        assert "ttg.async_copy_global_to_local" not in body
    first_load = positions(code, "LDSM")[0]
    first_mma = positions(code, "HMMA")[0]
    first_pack = positions(code, "F2FP")[0]
    barriers = positions(code, "BAR.SYNC")
    assert any(pos < first_load for pos in barriers) and any(pos > first_pack for pos in barriers)
    vec_load = positions(code, "LDGSTS")
    assert bool(vec_load) == vector
    total = peaks(code, first_load, first_mma, first_pack)
    if vector:
        return total, total

    # The first warp MMA reads a loop-carried FP32 accumulator. Deduct its
    # first word only while it is live and has no intervening non-MMA definition.
    register = int(re.findall(r"\bR(\d+)", code[first_mma][2])[-1])
    compute = 0
    for _, op, _, count, live, _ in code[first_mma:first_pack]:
        if register is not None:
            compute = max(compute, count - (live[register] in ":^vx"))
            if live[register] in "^x" and not op.startswith("HMMA"):
                register = None
        else:
            compute = max(compute, count)
    return total, (*total[:2], compute, total[3])


def tensors(name, m):
    def empty(rows, cols, offset=0):
        return torch.empty(rows * cols + offset, dtype=torch.float16, device="cuda")[offset:].view(rows, cols)

    offset = int(name == "unaligned")
    a, b = empty(m, 7168, offset), empty(256, 7168, offset)
    c = empty(256, m).T if name == "vector" else empty(m, 256)
    return a, b, c


def profile_calls():
    cases = [tensors(name, m) for name, m, _ in PROFILE_CASES]
    for args in cases:
        kernel.run(*args)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for args in cases:
        for _ in range(SAMPLES):
            kernel.run(*args)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def profile():
    run = subprocess.run(
        ["ncu", "--csv", "--profile-from-start", "off", "--clock-control", "none",
         "--metrics", ",".join((TENSOR, *SPILLS)),
         "--launch-count", str(len(PROFILE_CASES) * SAMPLES),
         sys.executable, "-B", str(Path(__file__).resolve()), "--profile"],
        capture_output=True, text=True, timeout=240, check=False,
    )
    if run.returncode:
        print((run.stdout + run.stderr)[-2200:])
        raise RuntimeError(f"ncu exited with status {run.returncode}")
    rows = {}
    csv_lines = [line for line in run.stdout.splitlines() if line.startswith('"')]
    for row in csv.DictReader(io.StringIO("\n".join(csv_lines))):
        metric = row["Metric Name"]
        if metric in (TENSOR, *SPILLS):
            rows.setdefault(int(row["ID"]), {})[metric] = float(row["Metric Value"].replace(",", ""))
    captures = [rows[i] for i in sorted(rows)]
    assert len(captures) == len(PROFILE_CASES) * SAMPLES, (len(captures), run.stdout[-1800:])
    facts = []
    for i, (name, _, floor) in enumerate(PROFILE_CASES):
        launches = captures[i * SAMPLES:(i + 1) * SAMPLES]
        tensor = statistics.median(row[TENSOR] for row in launches)
        spills = [max(row[metric] for row in launches) for metric in SPILLS]
        print(f"NCU {name} tensor_pct={tensor:.2f} floor={floor} spill_ld/st={spills[0]:g}/{spills[1]:g}", flush=True)
        assert spills == [0, 0] and tensor >= floor, (name, tensor, floor, spills)
        if floor:
            facts.append(f"{name}={tensor:.2f}%")
    return " ".join(facts)


def main():
    assert os.environ.get("LB_CLOCK_STATE", "").startswith("locked "), "locked runner required"
    local_cc = torch.cuda.get_device_capability()
    assert local_cc == (10, 3), local_cc
    local, cross = local_cc[0] * 10 + local_cc[1], 100
    compiled = {}

    def capture(jit):
        run = jit.run

        def observed(*args, grid, **kwargs):
            build = run(*args, grid=grid, **kwargs)
            if jit is kernel._tma_gemm:
                name = ("tma-store" if args[10] else f"tma-masked-M{args[4]}")
            elif all(t.data_ptr() % 16 == 0 for t in args[:2]):
                name = "vector"
            elif all(t.data_ptr() % 16 != 0 for t in args[:2]):
                name = "unaligned"
            else:
                return build
            compiled[name] = build, kwargs
            return build

        return observed

    with patch.object(kernel._strided_gemm, "run", capture(kernel._strided_gemm)), \
         patch.object(kernel._tma_gemm, "run", capture(kernel._tma_gemm)):
        log = io.StringIO()
        try:
            with redirect_stdout(log):
                smoke.main()
        finally:
            for line in log.getvalue().splitlines():
                if not line.startswith("PROBE "):
                    print(line, flush=True)
        kernel.run(*tensors("unaligned", 901))
        torch.cuda.synchronize()
    assert set(compiled) == {"vector", "unaligned", "tma-store", "tma-masked-M14104", "tma-masked-M11948"}

    facts = []
    for arch in (local, cross):
        cubin, symbols = kernel._compile_native(*divmod(arch, 10))
        functions = sass_functions(cubin)
        for name, symbol in symbols.items():
            total = native_schedule(name, functions[symbol.decode()])
            if arch == local:
                bounded(total, NATIVE_CAPS[name])
                facts.append(f"{name}={total}")
            print(f"cc={arch} {name} total/live_nonacc_bound={total}", flush=True)
        for name, (original, options) in compiled.items():
            build = original
            if arch == cross:
                build = triton.compile(original.src, target=smoke.GPUTarget("cuda", cross, 32),
                                       options={key: options[key] for key in ("num_warps", "num_stages")})
            code = sass_functions(build.kernel)[build.name]
            regs, static = smoke.cubin_resources(build.kernel)[build.name]
            resources = smoke.resource_summary(32 * build.metadata.num_warps, 1, static,
                                               build.metadata.shared, regs, build.metadata.tmem_size)
            if name.startswith("tma"):
                store = name == "tma-store"
                total, bound = tma_schedule(build, code, store, 128 if store else 64)
                caps = (19, 25) if store else (17, 150)
            else:
                vector = name == "vector"
                total, bound = strided_schedule(build, code, vector)
                caps = (57, 51, 57, 19) if vector else (143, 143, 131, 24)
            if arch == local:
                bounded(bound, caps)
                facts.append(f"{name}={total}/{bound}")
            print(f"cc={arch} {name} total={total} nonacc_bound={bound} {resources}", flush=True)
    print("Issue order confirmed on both builds. TMA fill 0–2, ready q, MMA q, retire q−1,"
          " refill q+3, drain last MMA. Vector B prefill=2, unaligned B prefill=0."
          " Empty route N/A.", flush=True)
    overlap = profile()
    print("TMA fill loads 0,1,2. Beat 0 MMA/refill 3. Beat 1 MMA/retire 0/refill 4."
          " Beat 2 MMA/retire 1/refill 5. Last beat retires the prior MMA, then drains itself.",
          flush=True)
    print("SM103 live GPR words (total/bound where different) " + " ".join(facts), flush=True)
    print(f"Tensor active {overlap}. Zero local load and store sectors on all {len(PROFILE_CASES)} cases.", flush=True)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    if "--profile" in sys.argv:
        profile_calls()
    else:
        try:
            with TemporaryDirectory(dir=smoke.ROOT) as cache:
                os.environ["TRITON_CACHE_DIR"] = cache
                main()
        except AssertionError:
            import traceback
            traceback.print_exc()
            print("PROBE FAIL max_diff=n/a")
