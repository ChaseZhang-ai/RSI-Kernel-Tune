"""Synchronized dispatch smoke and stage attribution on the frozen card."""
import hashlib
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

SEED_HASH = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
REPLAY = {
    "wl5": (107782, "06936f65-e175-42d8-a90d-8b59e38a346d"),
    "wl0": (107464, "9f5150a0-744c-4699-a970-f15b0ea14a38"),
}


def log(message):
    print(message, flush=True)


def describe(args):
    return [
        (str(t.dtype), tuple(t.shape), t.stride(), t.storage_offset(),
         t.data_ptr() % 16, t.data_ptr() % 32)
        for t in args
    ]


def diagnostic(args, strided):
    result = []
    for i, tensor in enumerate(args):
        if strided:
            strides = (2 * tensor.shape[-1] + 3 + i * 2, 2) if tensor.ndim == 2 else (2,)
            span = sum((dim - 1) * step for dim, step in zip(tensor.shape, strides))
            base = tensor.new_empty(span + 2)
            view = base.as_strided(tensor.shape, strides, storage_offset=1)
        else:
            base = tensor.new_empty(tensor.numel() + 1)
            view = base[1:].view(tensor.shape)
        if i < 3:
            view.copy_(tensor)
        result.append(view)
    return result


def candidate_route(module, args):
    batch = args[0].shape[0]
    cfg = module._dense_config(tuple(args), batch)
    if cfg is None:
        return module._strided_row, (batch,), 4
    rows, parts, warps, _ = cfg
    if parts > 1:
        return module._dense_slice, (batch, parts), warps
    return module._dense_rows, ((batch + rows - 1) // rows,), warps


def run_worker(which, name):
    stage = "import"
    try:
        import torch
        import leaderboard as lb

        path = ROOT / ("prior/submission.py" if which == "control" else "kernel.py")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if which == "control":
            assert digest == SEED_HASH, digest
        module_spec = importlib.util.spec_from_file_location("replay_kernel", path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_spec.name] = module
        module_spec.loader.exec_module(module)
        log(f"{which} {name} import sha256={digest}")
        stage = "CUDA setup"
        lb._apply_b200_memory_cap()
        device = torch.device("cuda", torch.cuda.current_device())
        torch.manual_seed(lb.SOL_SEED)
        views = {view["_wl_name"]: view for view in lb.workload_views(lb.load_problem())}
        names = tuple(n for n in views if n not in REPLAY) if name == "cover" else (name,)

        for workload in names:
            case = views[workload]
            if workload in REPLAY:
                assert case["workload"]["uuid"] == REPLAY[workload][1]
            stage = f"{workload} card allocation"
            args = lb.gen_inputs(case, device) + lb.allocate_outputs(case, device)
            stream = torch.cuda.current_stream(device)
            cap = torch.cuda.get_device_capability(device)
            log(f"{which} {workload} GB300 reproduction device={device} cc={cap} "
                f"stream={stream.cuda_stream} dtype/shape/strides/offset/mod16/mod32={describe(args)}")

            batch = args[0].shape[0]
            stage = f"{workload} compile/module load"
            if which == "control":
                entry, threads, parts = ("quartile_rows", 256, 4) if batch <= 16 else (
                    "streaming_rows", 128, 1)
                assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in args)
                ctx = module._checked(module.driver.cuCtxGetCurrent())
                function = module._function(cap, int(ctx), entry)
                attr = module.driver.CUfunction_attribute
                regs = module._checked(module.driver.cuFuncGetAttribute(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, function))
                shared = module._checked(module.driver.cuFuncGetAttribute(
                    attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, function))
                log(f"{which} {workload} {entry} grid={(batch * parts,)} block={threads} "
                    f"regs={regs} shared={shared}")
            else:
                fn, grid, warps = candidate_route(module, args)
                entry = fn.__name__
                log(f"{which} {workload} {entry} grid={grid} block={warps * 32}")

            stage = f"{workload} first dispatch"
            if which == "candidate":
                stage += " (includes JIT/module load)"
            module.run(*args)
            stage = f"{workload} first synchronization"
            torch.cuda.synchronize(device)
            if which == "candidate":
                cache = fn.device_caches[device.index][0]
                log(f"{which} {workload} loaded variants="
                    f"{[(obj.n_regs, obj.metadata.shared, obj.n_spills) for obj in cache.values()]}")

            if workload in REPLAY:
                stage = f"{workload} shifted buffer setup"
                pool = lb._Shifted(args, 2, lb.SOL_SEED)
                pool.next()
                shifted = pool.next()
                log(f"{which} {workload} harness-shifted metadata={describe(shifted)}")
                if which == "candidate":
                    assert candidate_route(module, shifted) == (fn, grid, warps)
                stage = f"{workload} warm shifted dispatch"
                module.run(*shifted)
                torch.cuda.synchronize(device)
                stage = f"{workload} unchanged timing"
                timer, basis = lb.choose_timer(case["suite"])
                span = lb._time_once(
                    case["suite"], timer, module.run, args[:3], args[3:], device,
                    warmup=lb.SOL_WARMUP, iters=lb.SOL_ITERS, seed=lb.SOL_SEED,
                )
                assert basis == lb.BASIS_CUPTI and math.isfinite(span) and span > 0, (basis, span)
                stage = f"{workload} isolated activity trace"
                activities = lb._profile(lambda: module.run(*shifted), include_memory=True)
                assert len(activities) == 1 and entry in activities[0][0], activities
                assert activities[0][2] > activities[0][1], activities
                log(f"{which} {workload} one {entry} activity and positive {basis} via {timer}")

            if which == "candidate" and workload == "wl0":
                for strided in (False, True):
                    stage = f"{workload} {'strided' if strided else 'misaligned'} fallback"
                    custom_stream = torch.cuda.Stream(device=device)
                    torch.cuda.synchronize(device)
                    with torch.cuda.stream(custom_stream):
                        fallback = diagnostic(args, strided)
                        fallback_fn, fallback_grid, fallback_warps = candidate_route(module, fallback)
                        assert fallback_fn is module._strided_row
                        log(f"{stage} stream={custom_stream.cuda_stream} "
                            f"grid={fallback_grid} block={fallback_warps * 32} "
                            f"metadata={describe(fallback)}")
                        module.run(*fallback)
                        custom_stream.synchronize()
                        cache = fallback_fn.device_caches[device.index][0]
                        log(f"{stage} loaded variants="
                            f"{[(obj.n_regs, obj.metadata.shared, obj.n_spills) for obj in cache.values()]}")
        return 0
    except Exception:
        log(f"{which} {name} first unsuccessful stage={stage}")
        traceback.print_exc(limit=6)
        return 1


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(run_worker(*sys.argv[1:]))
    for name, (trial, uuid) in REPLAY.items():
        log(f"B200 archived source for {trial} {uuid} is outside the read allowlist. "
            "Official allocator and error stage are unavailable.")
    results = {}
    for name in REPLAY:
        for which in ("control", "candidate"):
            results[which, name] = subprocess.run(
                [sys.executable, "-B", __file__, which, name],
                cwd=ROOT, check=False,
            ).returncode
    results["candidate", "cover"] = subprocess.run(
        [sys.executable, "-B", __file__, "candidate", "cover"],
        cwd=ROOT, check=False,
    ).returncode
    for (which, name), code in results.items():
        log(f"REPLAY {which} {name}: {'completed' if code == 0 else f'failed ({code})'}")
    passed = all(code == 0 for (which, _), code in results.items() if which == "candidate")
    log(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")
