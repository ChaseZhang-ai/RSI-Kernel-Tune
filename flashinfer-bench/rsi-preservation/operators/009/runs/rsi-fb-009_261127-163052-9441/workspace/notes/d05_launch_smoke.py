"""Cross-compile and smoke-test the exact D0.5 candidate on the locked runner."""

from contextlib import ExitStack
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
TARGET_SMS = 148
TARGETED = {
    "wl2": ("_raster_gemm", (80,), (64, 64, 128), 4, 4, 34),
    "wl5": ("_raster_gemm", (160,), (16, 32, 256), 2, 3, 0),
    "wl6": ("_raster_gemm", (240,), (64, 64, 128), 4, 3, 44),
    "wl12": ("_raster_gemm", (80,), (128, 64, 128), 4, 4, 93),
    "wl7": ("_persistent_tcgen", (TARGET_SMS,), (128, 256, 64), 4, 4, 38),
}
ROUTES = ("_gemv", "_pointer_gemm", "_raster_gemm", "_persistent_tcgen")


def resource_summary(compiled):
    metadata = compiled.metadata
    cubin = next(p for name, p in compiled.metadata_group.items() if name.endswith(".cubin"))
    usage = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
    regs = int(re.search(r"\bREG:\s*(\d+)", usage)[1])
    static = int(re.search(r"\bSHARED:\s*(\d+)", usage)[1])
    dynamic = metadata.shared
    tmem = getattr(metadata, "tmem_size", 0) or 0
    warps = metadata.num_warps
    ctas = metadata.num_ctas
    regs_per_warp = ((regs * 32 + 255) // 256) * 256
    assert 0 < warps <= 32 and 0 < ctas <= 8, (warps, ctas)
    assert regs <= 255 and regs_per_warp * warps <= 65536, (regs, warps)
    assert static <= 48 * 1024 and static + dynamic <= 227 * 1024, (static, dynamic)
    assert tmem <= 512, tmem
    return f"threads={32 * warps} regs={regs} smem={static}+{dynamic} tmem_cols={tmem} cluster={ctas}"


def descriptor_summary(desc, tensor, block):
    assert desc.base is tensor and tuple(desc.shape) == tuple(tensor.shape)
    assert tuple(desc.strides) == tensor.stride() and tuple(desc.block_shape) == block
    assert desc.padding == "zero" and tensor.data_ptr() % 16 == 0
    return f"{tuple(desc.shape)}:{tuple(desc.strides)}:{block}:align16"


def main():
    import torch
    import triton
    from triton.backends.compiler import GPUTarget

    sys.path.insert(0, str(ROOT))
    import kernel

    source_hash = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    workloads = {row["name"]: row["workload"] for row in card["group"]}
    k = card["definition"]["axes"]["K"]["value"]
    n = card["definition"]["axes"]["N"]["value"]
    device = torch.device("cuda")
    sms = min(TARGET_SMS, torch.cuda.get_device_properties(device).multi_processor_count)
    target = GPUTarget("cuda", 100, 32)
    print(f"source_sha256={source_hash} local_capability={torch.cuda.get_device_capability(device)} "
          f"triton={triton.__version__} effective_sms={sms}", flush=True)
    resources = {}

    def smoke(name, m, uuid, view=None):
        options = {"device": device, "dtype": torch.float16}
        if view == "strided":
            a = torch.ones((m, 2 * k), **options)[:, ::2]
            c = torch.empty((m, 2 * n), **options)[:, ::2]
        elif view == "misaligned":
            a = torch.ones(m * k + 1, **options)[1:].view(m, k)
            c = torch.empty(m * n + 1, **options)[1:].view(m, n)
        else:
            a = torch.ones((m, k), **options)
            c = torch.empty((m, n), **options)
        b = torch.ones((n, k), **options)
        torch.cuda.synchronize()
        launches = []

        def trace(route, run, *args, grid, warmup, **kwargs):
            launches.append(route)
            details = ""
            if name in TARGETED:
                expected, expected_grid, (tm, tn, tk), warps, stages, tail = TARGETED[name]
                assert route == expected and kwargs["num_warps"] == warps, (route, kwargs)
                assert m % tm == tail, (m, tm, tail)
                da = descriptor_summary(args[0], a, (tm, tk))
                db = descriptor_summary(args[1], b, (tn, tk))
                details = f" A={da} B={db} tile={(tm, tn, tk)} tail_rows={tail} stages={stages}"
                if route == "_persistent_tcgen":
                    expected_grid = (sms,)
                    assert args[3:] == (4, tn, stages), args[3:]
                    dc = descriptor_summary(args[2], c, (tm, 32))
                    details += f" C={dc} logical_tiles={triton.cdiv(m, tm) * (n // tn)} store=tma"
                else:
                    assert kwargs["num_stages"] == stages and args[3:] == (m, tm, tn, tk, True)
                    details += " store=row_mask"
                assert grid == expected_grid, (grid, expected_grid)
            print(f"{name} uuid={uuid} M={m} route={route} grid={grid}{details}", flush=True)
            local = run(*args, grid=grid, warmup=True, **kwargs)
            new_specialization = local.hash not in resources
            if new_specialization:
                export = triton.compile(local.src, target=target, options=kwargs)
                if route == "_persistent_tcgen":
                    expected_cols = 2 * args[4]
                    assert export.metadata.tmem_size == expected_cols
                    assert local.metadata.tmem_size == expected_cols
                resources[local.hash] = (resource_summary(export), resource_summary(local))
            b200, b300 = resources[local.hash]
            if new_specialization or name in TARGETED:
                print(f"{name} B200[{b200}] B300[{b300}]", flush=True)
            return run(*args, grid=grid, warmup=warmup, **kwargs)

        # Trace private Python bindings during this probe. The launched JIT functions,
        # descriptor objects, and actual dispatch arguments are those of the candidate.
        with ExitStack() as patches:
            for route in ROUTES:
                fn = getattr(kernel, route)
                patches.enter_context(patch.object(fn, "run", partial(trace, route, fn.run)))
            kernel.run(a, b, c)
            torch.cuda.synchronize()
        if m == 0:
            assert not launches, launches
        else:
            assert len(launches) == 1, launches
            if view is not None:
                assert launches == ["_pointer_gemm"], launches

    for name in dict.fromkeys((*TARGETED, *workloads)):
        workload = workloads[name]
        smoke(name, workload["axes"]["M"], workload["uuid"])
    smoke("strided", 34, "synthetic", "strided")
    smoke("misaligned", 34, "synthetic", "misaligned")
    smoke("empty", 0, "synthetic")
    print(f"synchronized={len(workloads)}/{len(workloads)} targeted={len(TARGETED)}/{len(TARGETED)} "
          f"cross_compiled_specializations={len(resources)} source_sha256={source_hash}")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    os.environ["FK_TARGET_SMS"] = str(TARGET_SMS)
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix="d05-triton-", dir=ROOT / "notes") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        main()
