"""Audit both directions of the exact seed's CTA-private reduction scratch."""

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas

from m0_seed_dispatch import CARD_DISPATCH, ROOT, SEED_SHA, kernel, report, tensors_for


RELOAD_PC = {
    "wl0": 0x0550,
    "wl1": 0x0550,
    "wl2": 0x0680,
    "wl3": 0x0640,
    "wl4": 0x04A0,
    "wl5": 0x04F0,
    "wl6": 0x0640,
}
INSTRUCTION = re.compile(r"/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?([.\w]+)\s*([^;]*);")
TARGET = GPUTarget("cuda", 100, 32)


def select_toolchain():
    candidates = (
        get_ptxas(TARGET.arch).path,
        shutil.which("ptxas"),
        "/usr/local/cuda-13.2/bin/ptxas",
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            version = subprocess.check_output([candidate, "--version"], text=True)
            if "V13.2.78" in version:
                os.environ["TRITON_PTXAS_BLACKWELL_PATH"] = candidate
                sibling = Path(candidate).with_name("nvdisasm")
                return str(sibling) if sibling.is_file() else "nvdisasm"
    raise AssertionError("CUDA ptxas 13.2.78 is required to compare the archived reload PCs")


def capture_source(batch, family):
    fn = getattr(kernel, family)
    original_run = fn.run
    launches = []

    def capture(*args, **kwargs):
        observed = original_run(*args, **kwargs)
        launches.append((observed.src, kwargs))
        return observed

    with patch.object(fn, "run", capture):
        kernel.run(*tensors_for(batch, 2048, "aligned"))
        torch.cuda.synchronize()
    ((source, launch),) = launches
    options = {key: launch[key] for key in ("num_warps", "num_stages", "enable_fp_fusion")}
    return source, options, launch["grid"]


def check_scratch(sass, expected_pc):
    ops = [(int(pc, 16), op, args.strip()) for pc, op, args in INSTRUCTION.findall(sass)]
    exchange = [item for item in ops if item[1].split(".")[0] in {"STS", "LDS", "BAR"}]
    assert [op for _, op, _ in exchange] == [
        "STS", "BAR.SYNC.DEFER_BLOCKING", "LDS",
        "STS", "BAR.SYNC.DEFER_BLOCKING", "LDS",
    ], exchange
    reload_pc, _, reload_args = exchange[-1]
    assert reload_pc == expected_pc, f"reload PC {reload_pc:#06x}, expected {expected_pc:#06x}"

    scale = [item for item in ops if item[0] > reload_pc and item[1] in {"FMUL", "FADD", "MUFU.RSQ"}]
    scale = scale[:3]
    assert [op for _, op, _ in scale] == ["FMUL", "FADD", "MUFU.RSQ"], scale
    register = reload_args.split(",", 1)[0]
    for _, _, operands in scale:
        dest, src, *_ = operands.split(", ")
        assert src.removesuffix(".reuse") == register, (register, operands)
        register = dest
    return exchange + scale


def main():
    source_sha = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_sha == SEED_SHA, source_sha
    disassembler = select_toolchain()
    report(f"source_sha256={source_sha} target=sm_100a triton={triton.__version__} ptxas=13.2.78")

    with TemporaryDirectory(dir=ROOT / "notes") as temporary:
        scratch = Path(temporary)
        os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton")
        cubin = scratch / "seed.cubin"
        for name, batch, family, grid, threads in CARD_DISPATCH:
            source, options, launch_grid = capture_source(batch, family)
            assert tuple(launch_grid) == grid[:len(launch_grid)], (name, launch_grid)
            assert options == {"num_warps": threads // 32, "num_stages": 1, "enable_fp_fusion": False}
            compiled = triton.compile(source, target=TARGET, options=options)
            assert ".target sm_100a" in compiled.asm["ptx"]
            assert compiled.metadata.shared == 4 * options["num_warps"]
            cubin.write_bytes(compiled.asm["cubin"])
            sass = subprocess.check_output([disassembler, "--no-dataflow", str(cubin)], text=True)
            exchange = check_scratch(sass, RELOAD_PC[name])
            report(f"{name} {family} grid={grid} threads={threads} scratch_bytes={compiled.metadata.shared}")
            for pc, instruction, operands in exchange:
                report(f"  {pc:#06x} {instruction} {operands}")

    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as error:
        report(f"Scratch contract failed: {error}")
        print("PROBE FAIL max_diff=n/a", flush=True)
