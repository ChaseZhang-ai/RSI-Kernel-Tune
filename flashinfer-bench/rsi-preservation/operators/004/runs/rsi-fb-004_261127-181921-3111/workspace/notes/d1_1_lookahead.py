"""Check the sustained route's B200 operand schedule at each D1.1 setting."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import _K, _LARGE, _N, _tiled_gemm


def compile_preset(rows, bk, warps, stages):
    constants = dict(BM=rows, N=_N, BK=bk, K=_K)
    signature = dict(A="*fp16", B="*fp16", C="*fp16", M="i32")
    signature.update(dict.fromkeys(constants, "constexpr"))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    source = ASTSource(_tiled_gemm, signature, constants, attrs)
    return triton.compile(
        source, target=GPUTarget("cuda", 100, 32),
        options=dict(num_warps=warps, num_stages=stages),
    )


def operand_schedule(compiled, rows, bk, stages):
    ir = compiled.asm["ttgir"]
    ptx = compiled.asm["ptx"]
    prologue, loop = ir.split(" = scf.for ", 1)
    loop, epilogue = loop.split("\n    }", 1)
    depth = sorted(tuple(map(int, ring)) for ring in re.findall(
        r"ttg.local_alloc : \(\) -> !ttg.memdesc<(\d+)x(\d+)x(\d+)xf16,", ir
    ))
    expected = sorted([(stages, rows, bk), (stages, _N, bk)])
    assert depth == expected, (depth, expected)
    assert "tcgen05.mma.cta_group::1.kind::f16" in ptx
    assert "ttng.tmem_alloc" in prologue

    copy = "ttg.async_copy_global_to_local"
    copy_wait = "ttg.async_wait"
    mma = "ttng.tc_gen5_mma"
    retirement = "ttng.wait_barrier"
    primed = prologue[:prologue.index(mma)].count(copy) // 2
    assert primed == stages - 1
    assert prologue.index(copy_wait) < prologue.index(mma)
    assert prologue.count(copy) == 2 * stages

    wait = int(re.search(r"ttg\.async_wait [^\n]+\{num = (\d+) : i32\}", loop)[1])
    assert wait == 2 * (stages - 2)
    assert loop.index(copy_wait) < loop.index(mma) < loop.index(retirement) < loop.index(copy)
    assert loop.count(copy) == 2
    assert " deps " in loop.split(retirement, 1)[1].splitlines()[0]
    assert epilogue.index(retirement) < epilogue.index("ttng.tmem_load")

    # The prologue consumes K tile 0. At loop counter i, the MMA consumes
    # tile i+1 and the refill supplies tile i+offset, in the shared ring.
    counter = re.escape(loop.split(" = ", 1)[0])
    offset = int(re.search(rf"arith\.addi {counter}, %c(\d+)_i32", loop)[1])
    assert offset == stages
    return primed, offset - 1, wait


def resources(compiled, rows, warps, scratch):
    cubin = scratch / "gemm.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(cubin)], text=True)
    registers, stack, static, local = map(int, re.search(
        r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", usage
    ).groups())
    shared = compiled.metadata.shared
    tmem = compiled.metadata.tmem_size
    assert tmem == rows
    assert stack == local == 0
    assert registers <= (80 if rows == 64 else 144)
    assert compiled.metadata.num_warps == warps and compiled.metadata.num_ctas == 1
    assert 48 * 1024 < shared + static <= 227 * 1024
    rounded_shared = triton.cdiv(shared + static, 256) * 256
    rounded_regs = triton.cdiv(registers, 8) * 8 * warps * 32
    ctas = min(32, (228 * 1024) // rounded_shared, 65536 // rounded_regs,
               64 // warps, 2048 // (warps * 32), 512 // tmem)
    assert ctas > 0
    return shared, static, registers, tmem, ctas


def main():
    source = (ROOT / "kernel.py").read_bytes()
    seed = hashlib.sha256(source).hexdigest()
    assert seed == "670cfc765d77d2d909edd92f19bfebf55b4f457c0033e42297538ee2da73464f", seed
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as directory:
        scratch = Path(directory)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "cache")
        tempfile.tempdir = directory
        for stages in (3, 4, 2):
            trial = source.replace(b", 64, 4, 3),", f", 64, 4, {stages}),".encode())
            print(f"source_sha256={hashlib.sha256(trial).hexdigest()} launch=num_stages requested={stages}")
            for rows, bk, warps, _ in _LARGE.values():
                compiled = compile_preset(rows, bk, warps, stages)
                primed, lead, wait = operand_schedule(compiled, rows, bk, stages)
                shared, static, regs, tmem, ctas = resources(compiled, rows, warps, scratch)
                print(f"B200 BM={rows} ring={stages} primed_tiles={primed} "
                      f"steady_refill_lead_tiles={lead} wait_groups={wait} "
                      f"shared_dynamic={shared} cubin_shared_field={static} "
                      f"registers={regs} tmem_columns={tmem} resident_cta_bound={ctas}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, AttributeError, IndexError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"{type(error).__name__}: {error}")
        print("PROBE FAIL max_diff=n/a")
