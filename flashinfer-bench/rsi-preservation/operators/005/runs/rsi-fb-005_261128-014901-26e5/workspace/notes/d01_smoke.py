"""Smoke the partial-row dispatch and the whole operator through its public entry."""

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from cupti import cupti


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import kernel as candidate
from prior import submission as seed


def warm(module, args, label):
    def native_build(build):
        def wrapped(*args):
            print(f"{label} build=native start", flush=True)
            result = build(*args)
            print(f"{label} build=native ok", flush=True)
            return result

        return wrapped

    def triton_build(run, name):
        def wrapped(*args, grid, warmup, **kwargs):
            print(f"{label} build={name} start", flush=True)
            compiled = run(*args, grid=grid, warmup=True, **kwargs)
            metadata = compiled.metadata
            print(f"{label} build={name} ok warps={metadata.num_warps} "
                  f"smem={metadata.shared} tmem={getattr(metadata, 'tmem_size', 0)}", flush=True)
            return run(*args, grid=grid, warmup=warmup, **kwargs)

        return wrapped

    with ExitStack() as patches:
        patches.enter_context(patch.object(module, "_module", native_build(module._module)))
        for function in (module._strided_gemm, module._tma_gemm):
            patches.enter_context(patch.object(function, "run", triton_build(function.run, function.__name__)))
        module.run(*args)
        print(f"{label} launch=returned", flush=True)
        torch.cuda.synchronize()
        print(f"{label} completion=ok", flush=True)


def expected(module, m, layout, n):
    if layout != "packed" or (module is candidate and 32 < m <= 64 and m % 32):
        return "_strided_gemm", (triton.cdiv(m, 32), n // 32, 1), (1, 1, 1), 128
    if m == 1:
        return "gemv_direct", (128, 1, 1), (1, 1, 1), 448
    if m <= 128:
        if m <= 8:
            tm, tn, width, warps = 8, 16, 7, 8
        elif m <= 16:
            tm, tn, width, warps = 16, 8, 7, 8
        elif m <= 32:
            tm, tn, width, warps = 16, 16, 7, 8
        elif m <= 64:
            tm, tn, width, warps = 32, 16, 7, 8
        else:
            tm, tn, width, warps = 32, 32, 8, 7
        return "gemm_cluster", (n // tn * width, triton.cdiv(m, tm), 1), (width, 1, 1), warps * 32
    if m <= 1024:
        workers = triton.cdiv(m, 32) * (n // 64)
    else:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        try:
            cap = int(os.environ.get("FK_TARGET_SMS", "0"))
        except ValueError:
            cap = 0
        if module is candidate and cap > 0:
            sms = min(sms, cap)
        workers = min(triton.cdiv(m, 128), sms)
    return "_tma_gemm", (workers, 1, 1), (1, 1, 1), None


def trace(calls):
    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def complete(activities):
        for act in activities:
            if act.kind == kind:
                records.append((
                    act.name,
                    (act.grid_x, act.grid_y, act.grid_z),
                    tuple(max(1, dim) for dim in (act.cluster_x, act.cluster_y, act.cluster_z)),
                    act.block_x * act.block_y * act.block_z,
                ))

    cupti.activity_enable(kind)
    try:
        cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), complete)
        for label, module, args, wanted in calls:
            first = len(records)
            print(f"{label} trace_launch=start", flush=True)
            module.run(*args)
            print(f"{label} trace_launch=returned", flush=True)
            torch.cuda.synchronize()
            print(f"{label} trace_completion=ok", flush=True)
            cupti.activity_flush_all(0)
            actual = records[first:]
            print(f"{label} compute_count={len(actual)} activity={actual}", flush=True)
            if len(actual) != 1:
                raise RuntimeError(f"{label}: expected one compute activity")
            name, grid, cluster, threads = actual[0]
            want_name, want_grid, want_cluster, want_threads = wanted
            if (want_name not in name or grid != want_grid or cluster != want_cluster
                    or (want_threads is not None and threads != want_threads)):
                raise RuntimeError(f"{label}: expected {wanted}, observed {actual[0]}")
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()


def main():
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    n, k = (card["definition"]["axes"][axis]["value"] for axis in ("N", "K"))
    workloads = {row["name"]: row["workload"]["axes"]["M"] for row in card["group"]}
    controls = ("wl10", "wl11", "wl12", "wl13", "wl15", "wl16", "wl1", "wl6")
    order = ("wl14", *controls)
    cases = [(label, workloads[label], "packed", True) for label in order]
    cases += [("full_tile", 64, "packed", True), ("stride_guard", 55, "strided", True),
              ("alignment_guard", 55, "unaligned", True)]
    cases += [(label, m, "packed", False) for label, m in workloads.items() if label not in order]

    torch.manual_seed(0)
    opts = {"device": "cuda", "dtype": torch.float16}
    b = torch.randn((n, k), **opts)
    calls = []
    for label, m, layout, paired in cases:
        if layout == "strided":
            a = torch.randn((m, 2 * k), **opts)[:, ::2]
        elif layout == "unaligned":
            a = torch.randn(m * k + 1, **opts)[1:].view(m, k)
        else:
            a = torch.randn((m, k), **opts)
        args = a, b, torch.empty((m, n), **opts)
        torch.cuda.synchronize()
        packed = all(x.is_contiguous() and x.data_ptr() % 32 == 0 for x in args)
        if packed != (layout == "packed"):
            raise RuntimeError(f"{label}: could not construct the requested input layout")
        info = [(tuple(x.shape), x.stride(), str(x.dtype), x.data_ptr() % 32) for x in args]
        print(f"{label} {layout} shape/strides/dtype/address_mod_32={info}", flush=True)
        for module in (seed, candidate) if paired else (candidate,):
            side = "seed" if module is seed else "candidate"
            case = f"{label}/{side}"
            warm(module, args, case)
            calls.append((case, module, args, expected(module, m, layout, n)))

    trace(calls)
    print("FACT 107831 wl14 M=55: seed gemm_cluster grid=(112,2,1) cluster=(7,1,1); "
          "candidate _strided_gemm grid=(2,8,1) cluster=(1,1,1); both synchronized")
    print(f"FACT all {len(workloads)} official shapes and three controls synchronized; "
          f"{len(calls)} warmed calls matched their one-kernel launch contract")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise
    print("PROBE PASS max_diff=n/a", flush=True)
