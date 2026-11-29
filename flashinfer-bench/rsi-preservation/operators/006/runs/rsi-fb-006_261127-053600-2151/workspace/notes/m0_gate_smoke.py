"""Launch every seeded GEMM route without comparing outputs."""

import ctypes
import os
import re
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import triton
from triton.compiler.compiler import CompiledKernel

import kernel


def check_resources(compiled, warps, columns, get_attribute):
    meta = compiled.metadata
    assert meta.num_warps == warps, (meta.num_warps, warps)
    assert meta.num_ctas == 1, meta.num_ctas
    assert warps * 32 <= compiled.n_max_threads, compiled.n_max_threads

    static = ctypes.c_int()
    # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES
    status = get_attribute(ctypes.byref(static), 1, ctypes.c_void_p(compiled.function))
    assert status == 0, status
    shared = static.value + meta.shared
    assert static.value <= 48 * 1024 and shared <= 227 * 1024, shared

    regs = compiled.n_regs
    assert 0 < regs <= 255, regs
    regs_per_cta = warps * triton.cdiv(regs * 32, 256) * 256
    tmem = getattr(meta, "tmem_size", None)
    assert tmem in (None, columns), (tmem, columns)
    resident = min(32, 64 // warps, 65536 // regs_per_cta,
                   (228 * 1024) // (shared + 1024))
    if columns:
        resident = min(resident, 512 // columns)
        assert resident == 1, resident
    assert resident >= 1, resident
    return f"regs={regs} smem={static.value}+{meta.shared} tmem={columns} ctas_per_sm<={resident}"


def check_mechanism(name, ptx, columns):
    if name == "_small_gemm" or name == "_strided_gemm":
        assert re.search(r"\b(?:mma\.sync|tcgen05\.mma)\.", ptx), name
    if columns:
        assert "cp.async.bulk.tensor.2d.shared" in ptx
        assert "cp.async.bulk.tensor.2d.global.shared" in ptx
        assert "mbarrier.arrive.expect_tx" in ptx
        assert "mbarrier.arrive.shared" in ptx
        assert len(re.findall(r"\bmbarrier\.(?:try_wait|test_wait)\.parity", ptx)) >= 4
        assert "tcgen05.mma" in ptx and "tcgen05.ld" in ptx
        assert ptx.count("tcgen05.commit") >= 2
        allocations = re.findall(r"tcgen05\.alloc\.[^;]*, (\d+);", ptx)
        assert [int(value) for value in allocations] == [columns], allocations


def main():
    os.environ["TRITON_CACHE_DIR"] = str(ROOT / ".m0-gate-smoke-cache")
    worker_limit = int(os.environ.setdefault("FK_TARGET_SMS", "148"))
    device = torch.device("cuda", torch.cuda.current_device())
    workers = min(torch.cuda.get_device_properties(device).multi_processor_count,
                  max(1, worker_limit))
    driver = ctypes.CDLL("libcuda.so.1")
    get_attribute = driver.cuFuncGetAttribute
    get_attribute.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p)
    get_attribute.restype = ctypes.c_int

    n, k = 2048, 4096
    # The four TMA shapes are the milestone's measured D0.2 sentinels.
    cases = (
        ("wl1", 1, "_gemv", (512,), 8, 0),
        ("wl15", 2, "_vector_gemm", (1024,), 4, 0),
        ("wl0", 6, "_small_gemm", (1, 128), 4, 0),
        ("wl9", 17, "_small_gemm", (1, 128), 8, 0),
        ("wl2", 34, "_matmul", (32,), 8, 64),
        ("wl18", 289, "_matmul", (min(96, workers),), 8, 128),
        ("wl10", 952, "_matmul", (min(128, workers),), 8, 256),
        ("wl12", 16294, "_matmul", (min(1024, workers),), 8, 512),
        ("wl2-strided", 34, "_strided_gemm", (2, 32), 4, 0),
    )
    kwargs = dict(device=device, dtype=torch.float16)
    b = torch.empty((n, k), **kwargs)
    launches = []
    launch_metadata = CompiledKernel.launch_metadata

    def capture(compiled, grid, stream, *args):
        launches.append((compiled, tuple(grid)))
        return launch_metadata(compiled, grid, stream, *args)

    with patch.object(CompiledKernel, "launch_metadata", capture):
        for case, m, name, grid, warps, columns in cases:
            if case == "wl2-strided":
                a = torch.empty((m, 2 * k), **kwargs)[:, ::2]
                c = torch.empty((m, 2 * n), **kwargs)[:, ::2]
            else:
                a = torch.empty((m, k), **kwargs)
                c = torch.empty((m, n), **kwargs)

            print(f"launching {case} {name}", file=sys.stderr, flush=True)
            kernel.run(a, b, c)
            torch.cuda.synchronize(device)
            assert len(launches) == 1, (case, len(launches))
            compiled, actual_grid = launches.pop()
            assert compiled.src.fn.__name__ == name, (case, compiled.name)
            assert actual_grid == grid, (case, actual_grid, grid)
            resources = check_resources(compiled, warps, columns, get_attribute)
            check_mechanism(name, compiled.asm["ptx"], columns)
            print(f"{case} grid={grid} block={32 * warps} {resources}", file=sys.stderr, flush=True)

        kernel.run(a[:0], b, c[:0])
        torch.cuda.synchronize(device)
        assert not launches, launches

    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
