"""Smoke the frozen DPS entry on every card shape and check the three edge tiles."""

from contextlib import ExitStack
import faulthandler
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
FOCUS = ("wl17", "wl38", "wl39")
BOARD_WORKERS = 148


def audit(compiled, static_shared):
    metadata = compiled.metadata
    warps = metadata.num_warps
    threads = 32 * warps
    registers = compiled.n_regs
    cta_registers = triton.cdiv(registers * 32, 256) * 256 * warps
    shared = metadata.shared + static_shared
    tmem = getattr(metadata, "tmem_size", None) or 0
    allocated_columns = triton.next_power_of_2(max(32, tmem)) if tmem else 0
    limits = [32, 64 // warps, 2048 // threads, 65536 // max(1, cta_registers)]
    if shared:
        limits.append(228 * 1024 // shared)
    if allocated_columns:
        limits.append(512 // allocated_columns)
    resident_upper = min(limits)
    report = (f"smem={metadata.shared}+{static_shared}B regs={registers}/thread({cta_registers}/CTA) warps={warps} "
              f"threads={threads} tmem={tmem}/{allocated_columns}cols "
              f"cluster={metadata.num_ctas} resident_ctas<={resident_upper}")
    if (shared > 227 * 1024 or registers > 255 or threads > 1024
            or metadata.num_ctas != 1 or resident_upper < 1):
        raise RuntimeError(f"B200 resource envelope exceeded: {report}")
    return report


def observe(jit, case, resources, worker_cap, m):
    from cuda.bindings import driver

    original_run = jit.run

    def checked_run(*args, grid, warmup, **kwargs):
        dispatch = jit.__name__
        if dispatch == "_matmul":
            _, _, _, _, _, tm, tn, tk, stages, workers, swap, slots, group, epi = args
            mode = "staged" if epi else "direct"
            dispatch = f"{tm}x{tn}x{tk}/{mode}/s{stages}/a{slots}/g{group}"
            case["row_tile"] = tm
            case["workers"] = workers
            expected = min(triton.cdiv(m, tm) * (4096 // tn), worker_cap)
            if workers != expected or grid != (expected,):
                raise RuntimeError(f"persistent grid={grid}, workers={workers}, expected={expected}")
        case.update(dispatch=dispatch, stage="compile")
        print(f"{case['name']} dispatch={dispatch} grid={grid} stage=compile", flush=True)
        compiled = original_run(*args, grid=grid, warmup=True, **kwargs)
        if hasattr(compiled, "result"):
            compiled = compiled.result()
        case["stage"] = "resource audit"
        compiled._init_handles()
        status, static_shared = driver.cuFuncGetAttribute(
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            compiled.function,
        )
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"static shared memory query failed: {status}")
        resources[dispatch] = audit(compiled, static_shared)
        case["stage"] = "launch"
        print(f"{case['name']} compile=ok stage=launch {resources[dispatch]}", flush=True)
        return original_run(*args, grid=grid, warmup=warmup, **kwargs)

    return patch.object(jit, "run", checked_run)


def main():
    source = ROOT / "kernel.py"
    digest = sha256(source.read_bytes()).hexdigest()
    spec = importlib.util.spec_from_file_location("kernel", source)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)

    override = min(int(os.environ.get("FK_TARGET_SMS") or BOARD_WORKERS), BOARD_WORKERS)
    os.environ["FK_TARGET_SMS"] = str(override)
    os.environ["TRITON_ALWAYS_COMPILE"] = "1"
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    worker_cap = min(override, props.multi_processor_count)
    provenance = (f"sha256={digest} device={props.name} cc={props.major}.{props.minor} "
                  f"physical_sms={props.multi_processor_count} worker_cap={worker_cap} "
                  f"triton={triton.__version__}")
    print(provenance, flush=True)
    problem = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    group = {entry["name"]: entry["workload"] for entry in problem["group"]}
    order = [*FOCUS, *(name for name in group if name not in FOCUS)]
    resources = {}
    summary = {}
    focus_results = []
    b = torch.full((4096, 4096), 0.125, device=device, dtype=torch.float16)
    for name in order:
        workload = group[name]
        m = workload["axes"]["M"]
        case = {"name": name, "dispatch": "pending", "stage": "setup"}
        uuid = workload["uuid"]
        print(f"{name} id={uuid} M={m}", flush=True)
        faulthandler.dump_traceback_later(60, exit=True)
        try:
            a = torch.full((m, 4096), 0.125, device=device, dtype=torch.float16)
            c = torch.empty((m, 4096), device=device, dtype=torch.float16)
            if name in FOCUS:
                c.fill_(float("nan"))
            torch.cuda.synchronize(device)
            with ExitStack() as hooks:
                for jit in (kernel._matmul, kernel._thin_gemm, kernel._gemv, kernel._strided_gemm):
                    hooks.enter_context(observe(jit, case, resources, worker_cap, m))
                kernel.run(a, b, c)
            if case["stage"] != "launch":
                raise RuntimeError("DPS entry did not launch a tracked kernel")
            case["stage"] = "synchronize"
            print(f"{name} stage=synchronize", flush=True)
            torch.cuda.synchronize(device)
            dispatch = case["dispatch"]
            workers = case.get("workers", "-")
            print(f"{name} dispatch={dispatch} workers={workers} synchronize=ok", flush=True)
            if name in FOCUS:
                case["stage"] = "tail completion"
                start = (m - 1) // case["row_tile"] * case["row_tile"]
                if not torch.isfinite(c[start:]).all().item():
                    raise RuntimeError(f"logical rows {start} through {m - 1} contain nonfinite values")
                focus_results.append(f"{name} tail_rows={m - start} workers={workers} finite=all")
            summary.setdefault((dispatch, resources[dispatch]), []).append(f"{name}@{workers}")
        except Exception as error:
            print(f"{provenance}\n{name} id={uuid} M={m} dispatch={case['dispatch']} "
                  f"stage={case['stage']} error={error!r}", flush=True)
            print("PROBE FAIL max_diff=n/a", flush=True)
            raise
        finally:
            faulthandler.cancel_dump_traceback_later()

    print(provenance)
    for (dispatch, resource_report), workloads in summary.items():
        print(f"{dispatch} {resource_report} synchronized={' '.join(workloads)}")
    print("Focus completion " + ", ".join(focus_results))
    print(f"Synchronized {len(order)}/{len(group)} real shapes")
    print("PROBE PASS max_diff=n/a")


if __name__ == "__main__":
    main()
