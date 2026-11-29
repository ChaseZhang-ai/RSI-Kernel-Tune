"""Trace the exact seed's BF16 probability operand and synchronize its launches."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from d0_5_seed_launch import ROOT, SEED


def one(lines, pattern):
    matches = [line.strip() for line in lines if re.search(pattern, line)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one match for {pattern}, got {matches}")
    return matches[0].split()[0], matches[0]


def ir_trace(compiled, grouped, tile, warps):
    ir = compiled.asm["ttgir"].splitlines()
    shape = f"{tile}x16" if grouped else f"16x{tile}"
    prob, convert = one(ir, rf"arith\.truncf %p\w* : tensor<{shape}xf32, .* to tensor<{shape}xbf16,")
    desc, writer = one(ir, rf"ttg\.local_alloc {prob} :")
    writer_layout = re.search(rf"\(tensor<{shape}xbf16, (#\w+)>\)", writer)[1]
    shared_layout = re.search(rf"!ttg\.memdesc<{shape}xbf16, (#\w+), #smem", writer)[1]
    layouts = [one(ir, rf"^{layout} =")[1] for layout in (writer_layout, shared_layout)]

    if grouped:
        _, reader = one(ir, rf"ttng\.tc_gen5_mma %\w+, {desc},")
        expected_layout = "#ttg.nvidia_mma" if tile < 64 else "#ttg.linear"
        expected_warps = (r"warpsPerCTA = \[2, 2\]" if tile < 64
                          else r"warp = \[\[\d+, 0\], \[\d+, 0\]\]")
        assert expected_layout in layouts[0] and re.search(expected_warps, layouts[0]), layouts
        assert "#ttg.nvmma_shared<{swizzlingByteWidth = 32, transposed = false" in layouts[1]
        operand = "B/KxN"
    else:
        fragment, reload = one(ir, rf"ttg\.local_load {desc} :")
        assert f"#ttg.dot_op<{{opIdx = 0, parent = {writer_layout}, kWidth = 2}}" in reload
        _, dot = one(ir, rf"tt\.dot {fragment},")
        assert "versionMajor = 2" in layouts[0] and f"warpsPerCTA = [1, {warps}]" in layouts[0]
        phase, max_phase = (2, 4) if tile == 32 else (1, 8)
        assert f"#ttg.swizzled_shared<{{vec = 8, perPhase = {phase}, maxPhase = {max_phase}, order = [1, 0]}}" in layouts[1]
        reader = f"{reload} -> {dot}"
        operand = "A/MxK"
    return f"{operand} {' | '.join(layouts)} | {convert} -> {writer} -> {reader}"


def sass_lines(sass, line_numbers):
    line_no = 0
    for line in sass.splitlines():
        marker = re.search(r'//## File ".*[/\\]kernel\.py", line (\d+)', line)
        if marker:
            line_no = int(marker[1])
        elif line_no in line_numbers and re.match(r"\s*/\*[0-9a-f]+\*/", line):
            yield line_no, line.strip()


def binary_trace(compiled, grouped, tile, warps, cubin, nvdisasm, cuobjdump):
    cubin.write_bytes(compiled.asm["cubin"])
    sass = subprocess.check_output([nvdisasm, "-g", "-gi", "-c", str(cubin)], text=True)
    write_line, read_line = (81, 81) if grouped else (109, 111)
    write_op = ("STSM.16.M88.2" if tile < 64 else "STS.128") if grouped else (
        "STSM.16.M88.2" if tile == 32 and warps == 4 else "STSM.16.M88.4"
    )
    store, consumer = None, None
    loads = {}
    read_op = "UTCHMMA" if grouped else "HMMA.16816.F32.BF16"
    for line_no, instruction in sass_lines(sass, {write_line, read_line}):
        if line_no == write_line:
            if f" {write_op} " in instruction:
                store = instruction
            match = re.search(r" LDSM\.16\.M88\.4 (R\d+),", instruction)
            if match:
                loads[match[1]] = instruction
        if line_no == read_line and f" {read_op} " in instruction:
            if grouped:
                consumer = instruction
                break
            match = re.search(r"HMMA\.16816\.F32\.BF16 R\d+, (R\d+)(?:\.reuse)?,", instruction)
            if match and match[1] in loads:
                consumer = f"{loads[match[1]]} | {instruction}"
                break
    assert store and consumer, (write_op, read_op)
    write_column = 35 if grouped else 18
    ptx_write_op = "st.shared.v4.b32" if write_op == "STS.128" else "stmatrix.sync.aligned"
    loc = None
    for line in compiled.asm["ptx"].splitlines():
        if match := re.match(r"\s*\.loc\s+\d+\s+(\d+)\s+(\d+)", line):
            loc = tuple(map(int, match.groups()))
        elif loc == (write_line, write_column) and ptx_write_op in line:
            ptx_write = line.strip()
            break
    else:
        raise RuntimeError(f"missing probability store at kernel.py:{write_line}:{write_column}")
    usage = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin)], text=True)
    regs, stack, static, local = map(int, re.search(r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", usage).groups())
    dynamic = compiled.metadata.shared
    tmem = getattr(compiled.metadata, "tmem_size", 0) or 0
    registers_per_cta = ((regs * 32 + 255) // 256) * 256 * warps
    shared_per_cta = (static + dynamic + 127) // 128 * 128
    resident = min(32, 64 // warps, 65536 // registers_per_cta,
                   (228 * 1024) // shared_per_cta, 512 // tmem if tmem else 32)
    assert regs <= 255 and static <= 48 * 1024 and shared_per_cta <= 227 * 1024
    assert warps * 32 <= 1024 and resident >= 1 and compiled.metadata.num_ctas == 1
    assert stack == local == 0
    access = f"{write_op} -> {read_op}" if grouped else f"{write_op} -> LDSM.16.M88.4 -> {read_op}"
    return (f"{access} | probability PTX: {ptx_write} | SASS: {store} | {consumer} | "
            f"smem={static}+{dynamic} regs={regs} tmem_cols={tmem} resource_cta_bound={resident}")


def compile_matrix_paths(cache):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sys.path.insert(0, str(ROOT))
    import kernel

    nvdisasm = shutil.which("nvdisasm") or "/usr/local/cuda/bin/nvdisasm"
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    configs = [(kernel._single_row, {"N": n, "D": kernel._VALUE_TILE}, 4) for n in (16, 32, 64, 128)]
    for batch, regime, overflow in (
        (1, "single", False),
        (16, "small_batch_short", False),
        (16, "small_batch_long", False),
        (16, "small_batch_long", True),
        (64, "large_batch", True),
    ):
        n, warps, _ = kernel._SPLIT_CONFIG[regime]
        configs.append((kernel._split, dict(B=batch, N=n, S=kernel._RECORD_STRIDE, CAN_OVERFLOW=overflow), warps))

    runtime_types = dict(Q="*bf16", K="*bf16", V="*bf16", Indptr="*i32", Indices="*i32",
                         O="*bf16", L="*fp32", Scratch="*fp32", scale="fp32", split_cap="i32")
    for capability in (100, 103):
        for fn, constants, warps in configs:
            signature = {name: "constexpr" if name in constants else runtime_types[name] for name in fn.arg_names}
            attrs = {(i,): [["tt.divisibility", 16]] for i, name in enumerate(fn.arg_names)
                     if signature[name].startswith("*")}
            compiled = triton.compile(ASTSource(fn, signature, constants, attrs),
                                      target=GPUTarget("cuda", capability, 32),
                                      options={"num_warps": warps, "num_stages": 1})
            key = "_".join(str(value) for value in constants.values())
            grouped = fn is kernel._single_row
            tile = constants["N"]
            label = f"CC={capability} triton={triton.__version__} {fn.__name__} {constants} warps={warps}"
            print(f"TRACE {label}", flush=True)
            print(ir_trace(compiled, grouped, tile, warps), flush=True)
            print(binary_trace(compiled, grouped, tile, warps, cache / f"{capability}{fn.__name__}_{key}.cubin",
                               nvdisasm, cuobjdump), flush=True)


def smoke(cache):
    for selection in ("all", "tail"):
        result = subprocess.run(
            [sys.executable, "-B", str(ROOT / "notes" / "d0_5_seed_launch.py"), "--worker", selection],
            cwd=ROOT, env=dict(os.environ, TRITON_CACHE_DIR=str(cache / "launch")),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        if result.returncode:
            print(result.stdout, flush=True)
            raise RuntimeError(f"{selection} launch smoke exited {result.returncode}")
        for line in result.stdout.splitlines():
            if line.startswith(("RUNTIME ", "COVERAGE ", "SYNC wl0 ", "SYNC wl1 ", "SYNC wl8 ",
                                "SYNC wl10 ", "SYNC wl13 ", "SYNC wl19 ", "SYNC wl32 ",
                                "SYNC wl33 ", "SYNC wl41 ", "SYNC tail ")):
                print(line, flush=True)
        if selection == "all" and "COVERAGE 48/48 stages=_merge,_short,_single_row,_split" not in result.stdout:
            raise RuntimeError("incomplete real-workload launch coverage")
        if selection == "tail" and "SYNC tail " not in result.stdout:
            raise RuntimeError("missing active split continuation launch")


def main():
    try:
        assert hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest() == SEED
        with TemporaryDirectory(prefix="d0_6_", dir=ROOT / "notes") as cache:
            os.environ.update(TRITON_CACHE_DIR=cache, TRITON_HOME=cache,
                              TMPDIR=cache, TRITON_DISABLE_LINE_INFO="0", PYTHONDONTWRITEBYTECODE="1")
            os.environ.setdefault("FK_TARGET_SMS", "148")
            compile_matrix_paths(Path(cache))
            if sys.argv[1:] == ["--compile-only"]:
                return
            smoke(Path(cache))
    except Exception:
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
    print("HANDOFF CC100 and CC103 grouped [T,16] BF16 -> 32-byte swizzled shared -> "
          "UTCHMMA operand B, STSM.16.M88.2 at T=16/32 and STS.128 at T=64/128.")
    print("HANDOFF CC100 and CC103 split [16,T] BF16 -> swizzled shared -> "
          "LDSM.16.M88.4 -> HMMA register operand A, STSM.16.M88.2 at T=32/4 warps "
          "and STSM.16.M88.4 on the other splits, including the continuation.")
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
