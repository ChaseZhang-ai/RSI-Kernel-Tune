"""Certify the seed down projection's activation staging from aligned B200 cubins."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SEED_HASH = "74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231"
WORKLOADS = (
    ("wl0", 7, "sparse"),
    ("wl4", 901, "direct"),
    ("wl8", 14107, "persistent"),
    ("wl9", 11948, "persistent"),
)
SOURCE_LINE = re.compile(r'//## File "([^"]+)", line (\d+)')
INSTRUCTION = re.compile(r"/\*([0-9a-f]+)\*/\s+(?:@!?U?P\d+\s+)?(\S+)\s+(.*)")
SHARED_OFFSET = re.compile(r"\[[^\]]+\+(0x[0-9a-f]+)\]")


def compile_down(tokens, regime):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from kernel import _SHAPE_KNOBS, _gemm

    rows, stages, warps, _ = _SHAPE_KNOBS[regime]
    pointer_types = (
        "*fp8e4nv", "*fp32", "*fp8e4nv", "*fp32", "*i32",
        "*i32", "*i32", "*i32", "*fp32", "*fp32",
    )
    constants = dict(M=rows, N=7168, K=2048, DOWN=True, STAGES=stages,
                     SWAP=regime == "sparse")
    types = pointer_types + ("i32", "i32") + ("constexpr",) * len(constants)
    signature = dict(zip(_gemm.arg_names, types, strict=True))
    aligned_args = list(range(len(pointer_types)))
    for scalar in ("T", "CAP"):
        value = tokens if scalar == "T" else 8 * tokens
        if value % 16 == 0:
            aligned_args.append(_gemm.arg_names.index(scalar))
    attrs = {(i,): [["tt.divisibility", 16]] for i in aligned_args}
    source = ASTSource(_gemm, signature, constants, attrs)
    return triton.compile(source, target=GPUTarget("cuda", 100, 32),
                          options={"num_warps": warps})


def source_instructions(sass):
    by_source = {}
    line = None
    for record in sass.splitlines():
        if match := SOURCE_LINE.search(record):
            line = int(match[2]) if Path(match[1]).name == "kernel.py" else None
        elif line is not None and (match := INSTRUCTION.search(record)):
            pc, opcode, operands = match.groups()
            by_source.setdefault((line, opcode), []).append((pc, operands))
    return by_source


def sparse_mma_uses_activation(ttgir, term):
    value = r"%[\w.]+"
    load = re.search(rf"^\s*(%a{term}_\d+) = tt.load ", ttgir, re.M)
    assert load, f"term {term} activation load missing"
    allocation = re.search(rf"^\s*({value}) = ttg.local_alloc {load[1]}\b.*#smem",
                           ttgir, re.M)
    assert allocation, f"term {term} activation allocation missing"
    transpose = re.search(rf"^\s*({value}) = ttg.memdesc_trans {allocation[1]}\b",
                          ttgir, re.M)
    assert transpose, f"term {term} activation descriptor missing"
    assert re.search(rf"ttng.tc_gen5_mma {value}, {transpose[1]},", ttgir), (
        f"term {term} activation descriptor does not feed MMA"
    )


def instructions_at_offset(instructions, start, stop):
    return [(pc, operands) for pc, operands in instructions
            if (match := SHARED_OFFSET.search(operands))
            and start <= int(match[1], 16) < stop]


def verify_staging(name, regime, compiled, sass):
    assert re.search(r"^\s*\.target\s+sm_100a\b", sass, re.M), "B200 target missing"
    instructions = source_instructions(sass)
    if regime == "sparse":
        writer, reader = "STS.128", "UTCQMMA"
        assert "tcgen05.mma.cta_group::1.kind::f8f6f4" in compiled.asm["ptx"]
    else:
        writer, reader = "LDGSTS.E.BYPASS.128", "LDSM.16.M88.4"
        assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in compiled.asm["ptx"]

    for term in range(3):
        if regime == "sparse":
            sparse_mma_uses_activation(compiled.asm["ttgir"], term)
            dot_line = 115 + term
            start = 0x4000 + term * 0x800
            writes = instructions_at_offset(instructions.get((dot_line, writer), []),
                                            start, start + 0x800)
            reads = instructions.get((dot_line, reader), [])
        else:
            start = 0x8000 + term * 0x2000
            writes = instructions_at_offset(instructions.get((111 + term, writer), []),
                                            start, start + 0x2000)
            reads = instructions_at_offset(instructions.get((119 + term, reader), []),
                                           start, start + 0x2000)
        assert writes and reads, f"{name} term {term}: missing {writer} or {reader}"
        print(f"{name} {regime} term={term} {writer} @{writes[0][0]} {writes[0][1]} "
              f"-> {reader} @{reads[0][0]} {reads[0][1]}")


def main():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert digest == SEED_HASH, f"unexpected seed source SHA-256 {digest}"
    print(f"B200 seed=106686 SOL=0.932883 target=sm_100a source_sha256={digest}")
    with tempfile.TemporaryDirectory(prefix=".down-staging-", dir=ROOT) as directory:
        work = Path(directory)
        os.environ["TRITON_CACHE_DIR"] = str(work / "cache")
        os.environ["TRITON_DISABLE_LINE_INFO"] = "0"
        for name, tokens, regime in WORKLOADS:
            compiled = compile_down(tokens, regime)
            cubin = compiled.asm["cubin"]
            path = work / f"{name}.cubin"
            path.write_bytes(cubin)
            sass = subprocess.check_output(["nvdisasm", "-c", "-g", str(path)], text=True)
            print(f"{name} T={tokens} cubin_sha256={hashlib.sha256(cubin).hexdigest()} "
                  f"shared_bytes={compiled.metadata.shared} "
                  f"tmem_columns={compiled.metadata.tmem_size}")
            verify_staging(name, regime, compiled, sass)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        print(f"Staging contract failed: {error}")
        print("PROBE FAIL max_diff=n/a")
