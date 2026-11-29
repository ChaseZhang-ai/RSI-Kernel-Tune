"""Audit the inherited routes on the delivery tree without reading an oracle."""

import csv
from dataclasses import dataclass
import hashlib
import importlib
import math
import statistics
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import torch
import triton
from cuda.bindings import nvrtc
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
sys.dont_write_bytecode = True
import kernel as delivery


@dataclass(frozen=True)
class Route:
    kernel: str
    shared: tuple
    tmem: int
    warps: int
    cluster: int = 1
    tensor_floor: float = 0.0


ROUTES = {
    "wl0": Route("gemv_direct<2>", (112, 0), 0, 14),
    "wl7": Route("gemm_cluster<8, 16, 7, 8, true", (576, 6144), 0, 8, 7),
    "wl4": Route("gemm_cluster<16, 8, 7, 8, false", (576, 8192), 0, 8, 7),
    "wl1": Route("gemm_cluster<16, 16, 7, 8, false", (1136, 12288), 0, 8, 7),
    "wl10": Route("gemm_cluster<32, 16, 7, 8, false, true", (2144, 24576), 0, 8, 7),
    "wl2": Route("gemm_cluster<32, 32, 8, 7, false", (4112, 35840), 0, 7, 8),
    "wl3": Route("_tma_gemm", (0, 102448), 32, 4, tensor_floor=0.8 * 12.67),
    "wl8": Route("_tma_gemm", (0, 196656), 256, 4, tensor_floor=0.8 * 39.19),
    "wl9": Route("_tma_gemm", (0, 196656), 256, 4, tensor_floor=0.8 * 34.31),
    "strided": Route("_strided_gemm", (0, 8192), 0, 4),
    "misaligned": Route("_strided_gemm", (0, 8192), 0, 4),
}
PEERS = dict.fromkeys(("wl11", "wl12", "wl13", "wl14", "wl15", "wl16"), "wl10")
PEERS.update(wl5="wl4", wl6="wl4")
PRIORITY = ("wl7", "wl4", "wl10", "wl3")
REGISTER_CAPS = {
    "wl0": (34, 12, 17, 8),
    "wl7": (68, 20, 45, 33, 10),
    "wl4": (68, 19, 45, 33, 10),
    "wl1": (87, 24, 45, 33, 10),
    "wl10": (116, 41, 48, 41, 9),
    "wl2": (123, 43, 41, 45, 18),
    "wl3": (60, 68, 54, 45, 51),
    "wl8": (143, 74, 245, 242),
    "wl9": (143, 74, 245, 242),
    "strided": (68, 68, 22),
    "misaligned": (148, 141, 27),
}

NCU_METRICS = (
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_static",
    "launch__shared_mem_per_block_dynamic",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
)


def make_cases():
    import leaderboard as card

    problem = card.load_problem()
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    views = {view["_wl_name"]: view for view in card.workload_views(problem)}
    names = (*PRIORITY, *(name for name in views if name not in PRIORITY))
    cases = {}
    for name in names:
        args = (*card.gen_inputs(views[name], device), *card.allocate_outputs(views[name], device))
        cases[name] = args
    # Use the tiled representative's M for both fallback specializations.
    shapes = [x.shape for x in cases["wl3"]]
    cases["strided"] = (
        *(torch.empty((cols, rows), dtype=torch.float16, device=device).t()
          for rows, cols in shapes[:2]),
        torch.empty((shapes[2][0], shapes[2][1] * 2), dtype=torch.float16, device=device)[:, ::2],
    )
    cases["misaligned"] = tuple(
        torch.empty(rows * cols + 1, dtype=torch.float16, device=device)[1:].view(rows, cols)
        for rows, cols in shapes
    )
    for name in ("strided", "misaligned"):
        for tensor in cases[name][:2]:
            tensor.fill_(1)
    return card, device, cases


def native_cubin(module, capability):
    major, minor = capability
    program = module._checked(nvrtc.nvrtcCreateProgram(
        module._CUDA.encode(), b"gemm_small.cu", 0, [], []
    ))
    try:
        for expr in module._VARIANTS.values():
            module._checked(nvrtc.nvrtcAddNameExpression(program, expr.encode()))
        flags = [f"--gpu-architecture=sm_{major}{minor}a".encode(), b"--std=c++17"]
        module._checked(nvrtc.nvrtcCompileProgram(program, len(flags), flags))
        data = bytearray(module._checked(nvrtc.nvrtcGetCUBINSize(program)))
        module._checked(nvrtc.nvrtcGetCUBIN(program, data))
        return bytes(data)
    finally:
        module._checked(nvrtc.nvrtcDestroyProgram(program))


def compile_for_b200(module, name, runtime=None, launch_options=None, arch=100):
    if runtime is not None:
        source = runtime.src
        jit = getattr(module, runtime.src.fn.__name__)
        source = ASTSource(jit, source.signature, source.constants, source.attrs)
        options = launch_options
    elif name in ("strided", "misaligned"):
        strides = (1, 901, 1, 256, 512, 2) if name == "strided" else (7168, 1, 7168, 1, 256, 1)
        sig = dict(zip(module._strided_gemm.arg_names, ["*fp16"] * 3 + ["i32"] * 7))
        values = {**dict(zip(module._strided_gemm.arg_names[4:], strides)), "M": 901}
        attrs = {(i,): [["tt.divisibility", 16]] for i, multiple in enumerate(
            (name == "strided", name == "strided", name == "strided", False,
             *(stride % 16 == 0 for stride in strides))) if multiple}
        # The Triton runtime represents literal-one strides as constexprs.
        ones = {key: val for key, val in values.items() if val == 1}
        sig.update(dict.fromkeys(ones, "constexpr"))
        source = ASTSource(module._strided_gemm, sig, ones, attrs)
        options = dict(num_warps=4, num_stages=3)
    else:
        persistent = name != "wl3"
        tm, tn, tk = (128, 256, 64) if persistent else (32, 64, 128)
        workers = {"wl3": 116, "wl8": 111, "wl9": 94}[name]
        sig = dict(a=f"tensordesc<fp16[{tm},{tk}]>", b=f"tensordesc<fp16[{tn},{tk}]>",
                   c="constexpr" if persistent else f"tensordesc<fp16[{tm},{tn}]>",
                   C="*fp16", M="i32")
        const = dict(TM=tm, TN=tn, TK=tk, WORKERS=workers, SWAP=not persistent,
                     TMA_STORE=not persistent)
        if persistent:
            const["c"] = None
        sig.update(dict.fromkeys(const, "constexpr"))
        attrs = {(3,): [["tt.divisibility", 16]]}
        source = ASTSource(module._tma_gemm, sig, const, attrs)
        options = dict(num_warps=4, num_stages=4)
    return triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options)


def dump_cubin(data, path):
    path.write_bytes(data)
    result = subprocess.run(["nvdisasm", "-lrm", "count", str(path)], text=True, check=True,
                            stdout=subprocess.PIPE)
    path.with_suffix(".sass").write_text(result.stdout)
    return result.stdout


def offline(directory, arch):
    dump_cubin(native_cubin(delivery, (10, arch % 10)), directory / "native.cubin")
    for name in ("wl3", "wl8", "wl9", "strided", "misaligned"):
        built = compile_for_b200(delivery, name, arch=arch)
        dump_cubin(built.asm["cubin"], directory / f"{name}.cubin")
        (directory / f"{name}.ttgir").write_text(built.asm["ttgir"])
        (directory / f"{name}.ptx").write_text(built.asm["ptx"])
        print(name, built.metadata)


NATIVE_SYMBOLS = {
    "wl0": "_Z11gemv_directILi2EEvPKtS1_Pti",
    "wl7": "_Z12gemm_clusterILi8ELi16ELi7ELi8ELb1ELb0EEvPKtS1_Pti",
    "wl4": "_Z12gemm_clusterILi16ELi8ELi7ELi8ELb0ELb0EEvPKtS1_Pti",
    "wl1": "_Z12gemm_clusterILi16ELi16ELi7ELi8ELb0ELb0EEvPKtS1_Pti",
    "wl10": "_Z12gemm_clusterILi32ELi16ELi7ELi8ELb0ELb1EEvPKtS1_Pti",
    "wl2": "_Z12gemm_clusterILi32ELi32ELi8ELi7ELb0ELb0EEvPKtS1_Pti",
}
INSTRUCTION = re.compile(
    r"/\*([0-9a-f]+)\*/\s+((?:@!?\w+\s+)?([\w.]+).*?;)\s*//\s*\|([^;]+)"
)


def disassembly_sections(sass):
    return dict(re.findall(r'^\s*\.section\s+\.text\.([^,]+),([^\x00]*?)(?=^\s*\.section\s|\Z)',
                           sass, flags=re.M))


def instructions(section):
    rows = []
    for line in section.splitlines():
        match = INSTRUCTION.search(line)
        if match:
            offset, code, atom, columns = match.groups()
            counts = columns.split("|")
            live = int(counts[0].strip() or 0) + int(counts[2].strip() or 0)
            rows.append((int(offset, 16), code, atom, live))
    if not rows:
        raise ValueError("nvdisasm returned no instructions with register life ranges")
    return rows


def signature(rows):
    return [(row[1], row[3]) for row in rows]


def verify_sass(name, rows):
    atoms = [row[2] for row in rows]

    def at(atom, start=0):
        return next(i for i in range(start, len(atoms)) if atoms[i].startswith(atom))

    convert = at("F2FP")
    if name == "wl0":
        shuffle, publish, sync, fold = (at(atom) for atom in ("SHFL", "STS", "BAR.SYNC", "LDS.64"))
        assert shuffle < publish < sync < fold < convert < at("STG")
        cuts = (shuffle, fold, convert)
        evidence = "SHFL STS BAR LDS.64 FP16"
    elif name in NATIVE_SYMBOLS:
        atom = "STS" if name == "wl7" else "STS.64"
        arrive, publish, sync, wait = (at(op) for op in ("UCGABAR_ARV", atom, "BAR.SYNC", "UCGABAR_WAIT"))
        fold = at("LDS.128", wait + 1)
        send = at("STAS.128", fold + 1)
        recv = at("SYNCS.PHASECHK", send + 1)
        assert at("SYNCS.EXCH.64") < arrive
        assert at("SYNCS.ARRIVE.TRANS64") < arrive
        assert at("HMMA") < arrive < publish < sync < wait < fold < send < recv < at("LDS.128", recv + 1) < convert
        assert atoms[publish] == atom
        cuts = (publish, wait + 1, recv, convert)
        evidence = f"{atom} CTA/cluster LDS.128 STAS.128 phase LDS.128"
    elif name in ("strided", "misaligned"):
        first_store = at("STS.128" if name == "strided" else "STS.U16")
        local_barrier = at("BAR.SYNC", first_store + 1)
        matrix_load = at("LDSM", local_barrier + 1)
        assert at("BAR.SYNC") < first_store < local_barrier < matrix_load < at("HMMA") < convert
        output_store = at("STS", convert)
        output_barrier = at("BAR.SYNC", output_store + 1)
        assert atoms[output_store] == "STS" and atoms[at("LDS", output_barrier)] == "LDS"
        if name == "misaligned":
            assert "STS" in atoms[first_store:local_barrier] and "LDS" in atoms[local_barrier:convert]
        cuts = (first_store, convert)
        evidence = f"{atoms[first_store]} BAR LDSM HMMA STS BAR LDS"
    else:
        copy, mma, readback = (at(atom) for atom in ("UTMALDG.2D", "UTCHMMA", "LDTM"))
        assert atoms[:mma].count("UTMALDG.2D") == 6
        assert at("SYNCS.PHASECHK", copy) < mma < at("UTCBAR", mma) < readback < convert
        assert atoms[at("STS")] == "STS" and "LDS" in atoms[:copy]
        if name == "wl3":
            publish, store = at("STSM"), at("UTMASTG.2D")
            assert convert < publish < store < at("DEPBAR", store)
            cuts = (copy, readback, publish, store)
            evidence = "UTMALDG phase UTCHMMA UTCBAR LDTM STSM UTMASTG drain"
        else:
            publish = at("STS.128", readback)
            assert convert < publish < at("LDSM", publish) < at("STG", publish)
            cuts = (copy, readback, publish)
            evidence = "UTMALDG phase UTCHMMA UTCBAR LDTM STS.128 LDSM STG"

    bounds = (0, *cuts, len(rows))
    # Descriptor wait retry and release blocks can be at the end of the text;
    # the disassembly includes them in the final segment as a conservative bound.
    maxima = tuple(max(row[3] for row in rows[lo:hi]) for lo, hi in zip(bounds, bounds[1:]))
    return maxima, evidence


def verify_lowering(name, ir):
    if name in ("strided", "misaligned"):
        preload, remaining = ir.split("scf.for", maxsplit=1)
        expected_preload = 2 if name == "strided" else 0
        assert preload.count("tt.load ") == expected_preload
        assert "ttg.async_copy_global_to_local" not in ir
        staged = 2 if name == "strided" else 1
        assert remaining.count("ttg.local_alloc") == remaining.count("ttg.local_load") == staged
        if name == "misaligned":
            assert re.search(r"ttg.convert_layout .*tensor<32x64xf16", remaining)
        assert "tt.dot" in remaining and "tt.store" in remaining
        return
    tm, tn, tk = (32, 64, 128) if name == "wl3" else (128, 256, 64)
    for shape in (f"4x{tm}x{tk}xf16", f"4x{tn}x{tk}xf16", "4x1xi64", "2x1xi64"):
        assert re.search(r"ttg.local_alloc.*!ttg.memdesc<" + shape, ir)
    assert re.search(r"ttng.tmem_alloc.*!ttg.memdesc<\d+x\d+xf32", ir)
    copies = list(re.finditer(r"ttng.async_tma_copy_global_to_local (.*)", ir))
    mmas = list(re.finditer(r"ttng.tc_gen5_mma (.*)", ir))
    assert len(mmas) == 2 and len(copies) == 10
    assert copies[5].start() < mmas[0].start() < copies[6].start() < copies[7].start()
    assert copies[7].start() < mmas[1].start() < copies[8].start() < copies[9].start()
    for beat in range(0, 10, 2):
        assert copies[beat][1].split(",")[2].strip() == copies[beat + 1][1].split(",")[2].strip()
    first_ready = copies[0][1].split(",")[2].strip()
    assert f"ttng.wait_barrier {first_ready}," in ir[copies[5].end():mmas[0].start()]
    assert "ttng.wait_barrier" in ir[copies[7].end():mmas[1].start()]
    retirement = ir[mmas[1].end():copies[8].start()]
    assert re.search(r"ttng.wait_barrier .* deps ", retirement)
    assert re.search(r"ttng.barrier_expect .*" + str((tm + tn) * tk * 2), retirement)
    drain, readback = ir[copies[9].end():].split("ttng.tmem_load", maxsplit=1)
    assert re.search(r"ttng.wait_barrier .* deps ", drain)
    # The loop carries the previous MMA's barrier and passes the current
    # barrier to the next iteration. The epilogue waits on that returned slot.
    old_barrier, new_barrier = (re.search(r"(%\w+)\[%true\]", mma[1])[1] for mma in mmas)
    inner_loop = ir[copies[7].end():mmas[1].start()]
    loop, bindings = re.search(r"(%\w+):\d+ = scf.for .*iter_args\(([^)]*)\)", inner_loop).groups()
    slots = [binding.split(" = ") for binding in bindings.split(", ")]
    slot = next(i for i, (_, value) in enumerate(slots) if value == old_barrier)
    assert f"ttng.wait_barrier {slots[slot][0]}," in retirement
    yielded = re.search(r"scf.yield ([^\n]+) :", drain)[1].split(", ")
    assert yielded[slot] == new_barrier and f"ttng.wait_barrier {loop}#{slot}," in drain
    if name == "wl3":
        assert re.search(r"async_tma_store_wait[\s\S]+local_store[\s\S]+fence_async_shared"
                         r"[\s\S]+async_tma_copy_local_to_global[\s\S]+async_tma_store_wait", readback)
    else:
        assert re.search(r"ttg.convert_layout[\s\S]+tt.store", readback)


class TrackTriton:
    def __init__(self, jit, launches):
        self.jit = jit
        self.launches = launches

    def __getitem__(self, grid):
        call = self.jit[grid]

        def launch(*args, **opts):
            compiled = call(*args, **opts)
            self.launches.append((grid, compiled, opts))

        return launch


def smoke(card, device, cases):
    from cuda.bindings import driver

    binaries = []
    launches = []
    triton_kernels = {}
    actual = torch.cuda.get_device_properties(device).multi_processor_count
    cap = min(actual, int(os.environ["FK_TARGET_SMS"]))
    original_load = driver.cuModuleLoadData

    def load(data):
        binaries.append(bytes(data))
        return original_load(data)

    driver.cuModuleLoadData = load
    original_jits = [delivery._strided_gemm, delivery._tma_gemm]
    for jit in original_jits:
        setattr(delivery, jit.__name__, TrackTriton(jit, launches))
    try:
        for name, tensors in cases.items():
            route = ROUTES[PEERS.get(name, name)]
            print(f"FACT smoke {name} begin M={tensors[0].shape[0]}", flush=True)
            launches.clear()
            observed = card._profile(lambda: delivery.run(*tensors))
            kernels = [re.sub(r"\s+", "", item[0]) for item in observed]
            expected = re.sub(r"\s+", "", route.kernel)
            assert len(kernels) == 1 and expected in kernels[0], (name, kernels, expected)
            assert len(launches) == int(name not in NATIVE_SYMBOLS and name not in PEERS), name
            if launches:
                grid, compiled, opts = launches[0]
                triton_kernels[name] = compiled, opts
                m = tensors[0].shape[0]
                if name in ("wl8", "wl9"):
                    expected_grid = (min(triton.cdiv(m, 128), cap),)
                elif name == "wl3":
                    expected_grid = (triton.cdiv(m, 32) * 4,)
                else:
                    expected_grid = (triton.cdiv(m, 32), 8)
                assert grid == expected_grid, (name, grid, expected_grid)
                print(f"FACT smoke {name} completed grid={grid} kernel={kernels[0]}", flush=True)
            else:
                print(f"FACT smoke {name} completed kernel={kernels[0]}", flush=True)

        empty = tuple(tensor[:0] if i != 1 else tensor for i, tensor in enumerate(cases["wl0"]))
        assert not card._profile(lambda: delivery.run(*empty))
        # Neither official persistent case saturates the local cap. Exercise the
        # same real workload once with a lower cap to check the dispatch clamp.
        os.environ["FK_TARGET_SMS"] = str(min(cap, 64))
        launches.clear()
        limited = card._profile(lambda: delivery.run(*cases["wl9"]))
        assert len(limited) == 1 and "_tma_gemm" in limited[0][0]
        assert len(launches) == 1 and launches[0][0] == (min(cap, 64),)
        print(f"FACT smoke empty grid=none; wl9 capped grid={launches[0][0]} real_sms={actual}", flush=True)
    finally:
        for jit in original_jits:
            setattr(delivery, jit.__name__, jit)
        driver.cuModuleLoadData = original_load
        os.environ["FK_TARGET_SMS"] = str(cap)
    assert len(binaries) == 1
    return binaries[0], triton_kernels


def ncu_launches():
    _, device, cases = make_cases()
    for name in ROUTES:
        delivery.run(*cases[name])
    torch.cuda.synchronize(device)
    torch.cuda.profiler.start()
    for name in ROUTES:
        for _ in range(3):
            delivery.run(*cases[name])
    torch.cuda.synchronize(device)
    torch.cuda.profiler.stop()


def read_ncu(directory):
    report = directory / "ncu.csv"
    cmd = ["ncu", "--csv", "--page", "raw", "--print-units", "base", "--clock-control", "none",
           "--profile-from-start", "off", "--print-kernel-base", "mangled",
           "--rename-kernels", "off", "--metrics", ",".join(NCU_METRICS),
           "--log-file", str(report), sys.executable, "-B", __file__, "--ncu"]
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
    if run.returncode:
        raise RuntimeError(f"NCU failed ({run.returncode}): {run.stdout[-1400:]} "
                           f"{report.read_text()[-1400:] if report.exists() else ''}")
    rows = list(csv.reader(line for line in report.read_text().splitlines() if line.startswith('"')))
    header = next(i for i, row in enumerate(rows) if all(metric in row for metric in NCU_METRICS))
    fields = rows[header]
    readings = [dict(zip(fields, row)) for row in rows[header + 1:] if row[0].isdigit()]
    assert len(readings) == 3 * len(ROUTES), len(readings)
    result = {}
    for i, (name, route) in enumerate(ROUTES.items()):
        values = readings[3 * i:3 * i + 3]
        for reading in values:
            logged = reading["Kernel Name"]
            assert NATIVE_SYMBOLS.get(name, route.kernel) in logged, (name, logged)

        def metric(row, key):
            value = float(row[key].replace(",", ""))
            assert math.isfinite(value), (key, value)
            return value

        combined = [statistics.median(metric(row, key) for row in values) for key in NCU_METRICS]
        # Any spill sector in any replay falsifies this contract.
        for j in (3, 4):
            combined[j] = max(metric(row, NCU_METRICS[j]) for row in values)
        result[name] = combined
    return result


def static_resources(path):
    output = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(path)], text=True)
    return {symbol: tuple(int(val) for val in (regs, stack, static, local))
            for symbol, regs, stack, static, local in re.findall(
                r"Function\s+(\S+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", output)}


def resident_ctas(route, regs, shared, tmem):
    threads = route.warps * 32
    # Register allocation is rounded per warp and warps are distributed over four
    # SM partitions. Charging every partition for the largest share is conservative.
    per_partition = triton.cdiv(route.warps, 4) * triton.cdiv(regs * 32, 256) * 256
    assert 0 < regs <= 255 and 0 < threads <= 1024 and route.cluster <= 8
    assert 0 <= shared <= 227 * 1024 and 0 <= tmem <= 512
    return min(32, 2048 // threads, 64 // route.warps, 16384 // per_partition,
               (228 * 1024) // max(1, shared), 512 // max(1, tmem))


def inspect_routes(seed, device, native, triton_kernels, directory):
    native_device = torch.cuda.get_device_capability(device)
    symbols = NATIVE_SYMBOLS
    live_sass = disassembly_sections(dump_cubin(native, directory / "native-live.cubin"))
    target_sass = disassembly_sections(dump_cubin(native_cubin(delivery, (10, 0)),
                                                 directory / "native-target.cubin"))
    native_regs = static_resources(directory / "native-target.cubin")
    seed_live = disassembly_sections(dump_cubin(native_cubin(seed, native_device),
                                               directory / "native-seed-live.cubin"))
    seed_target = disassembly_sections(dump_cubin(native_cubin(seed, (10, 0)),
                                                 directory / "native-seed-target.cubin"))

    reads = {}
    for name, route in ROUTES.items():
        if name in symbols:
            symbol = symbols[name]
            live, target, control, target_control = (
                instructions(sections[symbol]) for sections in (live_sass, target_sass, seed_live, seed_target))
            target_regs, stack, target_static, local = native_regs[symbol]
            live_shared, target_shared, live_tmem = route.shared[1], route.shared[1], 0
        else:
            compiled, opts = triton_kernels[name]
            target_build = compile_for_b200(delivery, name, compiled, opts)
            target_seed = compile_for_b200(seed, name, compiled, opts)
            live_module = dump_cubin(compiled.asm["cubin"], directory / f"{name}-live.cubin")
            target_path = directory / f"{name}-target.cubin"
            target_module = dump_cubin(target_build.asm["cubin"], target_path)
            seed_module = dump_cubin(target_seed.asm["cubin"], directory / f"{name}-seed-target.cubin")
            live = instructions(disassembly_sections(live_module)[route.kernel])
            target = instructions(disassembly_sections(target_module)[route.kernel])
            seed_build = compile_for_b200(seed, name, compiled, opts, arch=10 * native_device[0] + native_device[1])
            seed_live_module = dump_cubin(seed_build.asm["cubin"], directory / f"{name}-seed-live.cubin")
            control = instructions(disassembly_sections(seed_live_module)[route.kernel])
            target_control = instructions(disassembly_sections(seed_module)[route.kernel])
            target_regs, stack, target_static, local = static_resources(target_path)[route.kernel]
            verify_lowering(name, compiled.asm["ttgir"])
            verify_lowering(name, target_build.asm["ttgir"])
            live_shared, target_shared = compiled.metadata.shared, target_build.metadata.shared
            live_tmem = compiled.metadata.tmem_size
            assert target_build.metadata.tmem_size == live_tmem
            for metadata in (compiled.metadata, target_build.metadata):
                assert metadata.num_warps == route.warps and metadata.num_ctas == route.cluster
                assert metadata.num_stages == (3 if name in ("strided", "misaligned") else 4)
                assert metadata.global_scratch_size == 0
        assert signature(live) == signature(control) and signature(target) == signature(target_control), name
        assert live_shared == target_shared == route.shared[1] and live_tmem == route.tmem, name
        assert stack == local == 0, (name, stack, local)
        maxima, evidence = verify_sass(name, live)
        target_maxima, target_evidence = verify_sass(name, target)
        assert evidence == target_evidence
        print(f"FACT {name} disassembly {evidence} live={maxima} B200={target_maxima}"
              f" cap={REGISTER_CAPS[name]} target_registers={target_regs}", flush=True)
        assert all(max(a, b) <= cap for a, b, cap in zip(maxima, target_maxima, REGISTER_CAPS[name])), name
        assert route.shared[0] <= target_static <= route.shared[0] + 1024
        target_ctas = resident_ctas(route, target_regs, target_static + target_shared, route.tmem)
        assert target_ctas >= 1, name
        reads[name] = (maxima, target_maxima, target_ctas)
    return reads


def audit(directory):
    os.environ.setdefault("FK_TARGET_SMS", "148")
    os.environ.setdefault("RSI_B200_MEMORY_CAP_BYTES", "180000000000")
    seed_path = ROOT / "prior" / "submission.py"
    seed_sha = hashlib.sha256(seed_path.read_bytes()).hexdigest()
    assert seed_sha == "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
    control = importlib.import_module("prior.submission")
    print(f"FACT delivery={hashlib.sha256((ROOT / 'kernel.py').read_bytes()).hexdigest()} seed={seed_sha}", flush=True)
    card, device, cases = make_cases()
    assert torch.cuda.memory_reserved(device) <= int(os.environ["RSI_B200_MEMORY_CAP_BYTES"])
    print(f"FACT profile_device={torch.cuda.get_device_name(device)} clocks={os.getenv('LB_CLOCK_STATE')}"
          f" reserved_bytes={torch.cuda.memory_reserved(device)}", flush=True)
    native, triton_kernels = smoke(card, device, cases)
    print(f"FACT smoke completed priority={','.join(PRIORITY)} full_card=17 fallback=2 empty=1", flush=True)
    topology = inspect_routes(control, device, native, triton_kernels, directory)
    readings = read_ncu(directory)

    for name, route in ROUTES.items():
        regs, static, dynamic, spill_ld, spill_st, tensor, barrier = readings[name]
        assert (static, dynamic) == route.shared, (name, static, dynamic, route.shared)
        assert spill_ld == spill_st == 0 and tensor >= route.tensor_floor, (name, readings[name])
        assert resident_ctas(route, int(regs), int(static + dynamic), route.tmem) >= 1
        observed, target, ctas = topology[name]
        print(f"FACT {name} smem={int(static)}+{int(dynamic)} tmem={route.tmem} r={int(regs)} "
              f"live={'/'.join(map(str, observed))} target={'/'.join(map(str, target))} "
              f"CTA/SM<={ctas} spill=0/0 tensor={tensor:.2f} barrier={barrier:.2f}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--offline"]:
        offline(Path(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1:2] == ["--ncu"]:
        ncu_launches()
    else:
        try:
            with tempfile.TemporaryDirectory(prefix="d02-audit-", dir=ROOT / "notes") as scratch:
                directory = Path(scratch)
                os.environ["TRITON_CACHE_DIR"] = str(directory / "triton")
                os.environ["TMPDIR"] = str(directory)
                tempfile.tempdir = str(directory)
                audit(directory)
        except (AssertionError, StopIteration, ValueError) as error:
            import traceback

            traceback.print_exc()
            print(f"FACT contract failure: {error}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
