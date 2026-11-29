"""Verify seed dispatch, target builds, and synchronized launches without timing."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel


def cubin_resources(cubin):
    with TemporaryDirectory(dir=ROOT) as tmp:
        path = Path(tmp) / "smoke.cubin"
        path.write_bytes(cubin)
        report = subprocess.check_output(["cuobjdump", "--dump-resource-usage", path], text=True)
    return {name: (int(regs), int(shared)) for name, regs, shared in re.findall(
        r"Function\s+(\S+):\s*REG:(\d+)\s+STACK:\d+\s+SHARED:(\d+)", report
    )}


def resource_summary(threads, cluster, static, dynamic, regs, tmem=0):
    shared = static + dynamic
    allocated_regs = triton.cdiv(regs, 8) * 8 * threads
    assert 0 < threads <= 1024 and 0 < cluster <= 8
    assert static <= 48 * 1024 and shared <= 227 * 1024
    assert 0 < regs <= 255 and allocated_regs <= 65536 and tmem <= 512
    resident = min(32, 2048 // threads, 65536 // allocated_regs,
                   228 * 1024 // max(1, shared), 512 // max(1, tmem))
    return f"shared_static+dynamic={static}+{dynamic} regs={regs} tmem={tmem} residency_bound={resident}"


def expected(m, workers, fallback):
    if m == 0:
        return None, (0, 0, 0), 0, 0, 0
    if fallback:
        return "_strided_gemm", (triton.cdiv(m, 32), 8, 1), 128, 1, None
    if m == 1:
        return "gemv_direct_2", (128, 1, 1), 448, 1, 0
    for limit, tm, tn, cluster, warps, layout in (
        (8, 8, 16, 7, 8, "swap"),
        (16, 16, 8, 7, 8, "normal"),
        (32, 16, 16, 7, 8, "normal"),
        (64, 32, 16, 7, 8, "normal"),
        (128, 32, 32, 8, 7, "normal"),
    ):
        if m <= limit:
            name = f"mma_{tm}_{tn}_{cluster}_{warps}_{layout}"
            grid = (256 // tn * cluster, triton.cdiv(m, tm), 1)
            return name, grid, 32 * warps, cluster, warps * tm * (tn + 8) * 4
    tiles = triton.cdiv(m, 32) * 4 if m <= 1024 else min(triton.cdiv(m, 128), workers)
    return "_tma_gemm", (tiles, 1, 1), 128, 1, None


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    workers = min(torch.cuda.get_device_properties(device).multi_processor_count,
                  int(os.environ["FK_TARGET_SMS"]))
    stream = torch.cuda.Stream(device=device)
    target = GPUTarget("cuda", 100, 32)
    cubin, symbols = kernel._compile_native(10, 0)
    native_target = cubin_resources(cubin)
    names = {symbol.decode(): name for name, symbol in symbols.items()}
    target_builds = {}
    print("seed_sha256=" + hashlib.sha256((ROOT / "prior/submission.py").read_bytes()).hexdigest()
          + " tested_sha256=" + hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest(), flush=True)
    print(f"offline_target={target.arch} local_cc={capability} persistent_cap={workers}", flush=True)

    launches = []
    driver = kernel.driver
    launch = driver.cuLaunchKernel
    launch_ex = driver.cuLaunchKernelEx
    attrs = driver.CUfunction_attribute

    def attr(fn, suffix):
        return kernel._checked(driver.cuFuncGetAttribute(getattr(attrs, "CU_FUNC_ATTRIBUTE_" + suffix), fn))

    def native(fn, grid, block, shared, launch_stream):
        name = kernel._checked(driver.cuFuncGetName(fn))
        if isinstance(name, bytes):
            name = name.decode()

        cluster = max(1, attr(fn, "REQUIRED_CLUSTER_WIDTH"))
        assert attr(fn, "BINARY_VERSION") == capability[0] * 10 + capability[1]
        assert attr(fn, "REQUIRED_CLUSTER_HEIGHT") in (0, 1) and attr(fn, "REQUIRED_CLUSTER_DEPTH") in (0, 1)
        assert block[1:] == (1, 1) and grid[0] % cluster == 0
        assert int(launch_stream) == stream.cuda_stream
        local = resource_summary(block[0], cluster, attr(fn, "SHARED_SIZE_BYTES"), shared, attr(fn, "NUM_REGS"))
        regs, static = native_target[name]
        cross = resource_summary(block[0], cluster, static, shared, regs)
        launches.append((names[name], grid, block[0], cluster, shared, local, cross))

    def direct(fn, x, y, z, tx, ty, tz, shared, launch_stream, *args):
        native(fn, (x, y, z), (tx, ty, tz), shared, launch_stream)
        return launch(fn, x, y, z, tx, ty, tz, shared, launch_stream, *args)

    def clustered(config, fn, *args):
        native(fn, (config.gridDimX, config.gridDimY, config.gridDimZ),
               (config.blockDimX, config.blockDimY, config.blockDimZ), config.sharedMemBytes, config.hStream)
        return launch_ex(config, fn, *args)

    def observe(jit):
        launch_jit = jit.run

        def wrapped(*args, grid, **kwargs):
            compiled = launch_jit(*args, grid=grid, **kwargs)
            meta = compiled.metadata
            threads = meta.num_warps * 32
            cluster = getattr(meta, "num_ctas", 1)
            fn = driver.CUfunction(compiled.function)
            assert attr(fn, "BINARY_VERSION") == capability[0] * 10 + capability[1]
            local = resource_summary(threads, cluster, attr(fn, "SHARED_SIZE_BYTES"), meta.shared, compiled.n_regs,
                                     getattr(meta, "tmem_size", None) or 0)
            if compiled.hash not in target_builds:
                cross = triton.compile(compiled.src, target=target,
                                       options={key: kwargs[key] for key in ("num_warps", "num_stages")})
                assert cross.metadata.num_warps == meta.num_warps
                assert getattr(cross.metadata, "num_ctas", 1) == cluster
                regs, static = cubin_resources(cross.kernel)[cross.name]
                target_builds[compiled.hash] = (cross, resource_summary(
                    threads, cluster, static, cross.metadata.shared, regs,
                    getattr(cross.metadata, "tmem_size", None) or 0,
                ))
            cross, cross_summary = target_builds[compiled.hash]
            if jit is kernel._tma_gemm:
                a, b, c, _, m, tm, tn, tk, count, swap, store = args
                assert (tm, tn, tk, swap, store) == (
                    (32, 64, 128, True, True) if m <= 1024 else (128, 256, 64, False, False)
                )
                assert count == grid[0] and (c is not None) == store
                for desc, shape, tile in ((a, (m, 7168), (tm, tk)), (b, (256, 7168), (tn, tk)),
                                          (c, (m, 256), (tm, tn))):
                    if desc is not None:
                        assert tuple(desc.shape) == shape and tuple(desc.block_shape) == tile
                        assert tuple(desc.strides) == (shape[1], 1) and desc.base.data_ptr() % 32 == 0
                for build in (compiled, cross):
                    ptx = build.asm["ptx"]
                    assert re.search(r"cp\.async\.bulk\.tensor\.2d\.shared(?:::\w+)?\.global", ptx)
                    assert ("cp.async.bulk.tensor.2d.global.shared" in ptx) == store
            launches.append((jit.__name__, grid + (1,) * (3 - len(grid)), threads, cluster,
                             None, local, cross_summary))
            return compiled

        return wrapped

    problem = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    with patch.object(driver, "cuLaunchKernel", direct), patch.object(driver, "cuLaunchKernelEx", clustered), \
         patch.object(kernel._strided_gemm, "run", observe(kernel._strided_gemm)), \
         patch.object(kernel._tma_gemm, "run", observe(kernel._tma_gemm)), torch.cuda.stream(stream):
        cases = [(w["name"], w["workload"]["axes"]["M"]) for w in problem["group"]]
        for name, m in cases + [("empty", 0), ("strided", 53), ("misaligned", 901)]:
            launches.clear()
            route = expected(m, workers, name in ("strided", "misaligned"))
            print(f"launch {name} M={m} expected={route[0]}", end=" ", flush=True)
            a = torch.empty((m, 7168), device=device, dtype=torch.float16)
            b = torch.empty((256, 7168), device=device, dtype=torch.float16)
            c = torch.empty((m, 256), device=device, dtype=torch.float16)
            if name == "strided":
                c = torch.empty((256, m), device=device, dtype=torch.float16).T
            if name == "misaligned":
                a = torch.empty(m * 7168 + 1, device=device, dtype=torch.float16)[1:].view(m, 7168)
            kernel.run(a, b, c)
            stream.synchronize()
            if m == 0:
                assert not launches, launches
                print("complete without launch", flush=True)
            else:
                assert len(launches) == 1 and launches[0][:5] == route, (route, launches)
                _, grid, threads, cluster, _, local, cross = launches[0]
                print(f"complete grid={grid} threads={threads} cluster={cluster} "
                      f"local[{local}] target[{cross}]", flush=True)
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
