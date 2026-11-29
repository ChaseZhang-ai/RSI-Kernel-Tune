"""Synchronized launch and dispatch certificate for the pointer candidate."""

import hashlib
import os
from pathlib import Path
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


SOURCE_SHA = "170a65f1f596a815b008fe4f3ef46fe2c9fa3424918cafb19c878e3087ddeb9d"
ROWS = (6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93, 4,
        289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128)


class LaunchRecorder:
    def __init__(self, function, launches):
        self.function = function
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            compiled = self.function[grid](*args, **kwargs)
            self.launches.append((self.function.__name__, grid, compiled, kwargs))
            return compiled

        return launch


def expected_launch(m, sms):
    if m in (1, 2):
        return "_gemv", (1280,)
    if m in (4, 5, 6, 8):
        return "_pointer_gemm", (320, 1)
    if m == 32:
        return "_pointer_gemm", (160, 1)
    if m in (16, 17, 25):
        return "_raster_gemm", (160,)
    if m in (34, 63, 64, 93, 128):
        return "_raster_gemm", (80,)
    if m == 172:
        return "_raster_gemm", (240,)
    n_tiles = 40 if m in (289, 952) else 20
    return "_persistent_tcgen", (min(sms, triton.cdiv(m, 128) * n_tiles),)


def main():
    source_sha = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    assert source_sha == SOURCE_SHA, source_sha
    os.environ["FK_TARGET_SMS"] = "148"
    sms = min(148, torch.cuda.get_device_properties(0).multi_processor_count)
    print(f"FACT source_sha256={source_sha} persistent_cap={sms}", flush=True)

    launches = []
    for name in ("_gemv", "_pointer_gemm", "_raster_gemm", "_persistent_tcgen"):
        setattr(kernel, name, LaunchRecorder(getattr(kernel, name), launches))

    b = torch.zeros((5120, 2048), device="cuda", dtype=torch.float16)
    for index, m in enumerate(ROWS):
        a = torch.zeros((m, 2048), device=b.device, dtype=b.dtype)
        c = torch.empty((m, 5120), device=b.device, dtype=b.dtype)
        launches.clear()
        print(f"FACT launching wl{index} M={m}", flush=True)
        kernel.run(a, b, c)
        torch.cuda.synchronize()

        assert len(launches) == 1, (index, len(launches))
        name, grid, compiled, options = launches[0]
        assert (name, grid) == expected_launch(m, sms), (index, name, grid)
        metadata = compiled.metadata
        tmem = getattr(metadata, "tmem_size", None) or 0
        assert metadata.shared <= 227 * 1024 and tmem <= 512, index
        assert metadata.num_warps * 32 <= 1024 and compiled.n_regs <= 255, index
        if m == 32:
            assert options["num_warps"] == 4 and options["num_stages"] == 2
            assert metadata.shared <= 48 * 1024 and compiled.n_spills == 0 and tmem == 0
        print(f"FACT wl{index} {name} grid={grid} shared={metadata.shared} "
              f"regs={compiled.n_regs} spills={compiled.n_spills} tmem={tmem}", flush=True)

    print(f"FACT source_sha256={source_sha} synchronized_workloads={len(ROWS)} cap={sms}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
