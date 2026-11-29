"""Replay synchronized launches of the supplied control and two exact SOL archives."""

import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
CONTROL = 106240
SOURCE_HASHES = {
    CONTROL: "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837",
    107844: "7513e8bf7b8ec5d5e42bd9da5c1214b60faac1523297a96ac6d8710d9cfa0e07",
    107464: "d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc",
}
FAILURE_UUIDS = {
    107844: "788c4d95-4e75-49c4-bf79-a00594161842",
    107464: "9f5150a0-744c-4699-a970-f15b0ea14a38",
}
EXPECTED_KERNELS = {
    107844: ("_dense_rows", (170,), 4),
    107464: ("quartile_rows", (28,), 8),
}


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_submission(trial):
    entry = "run"
    if trial == CONTROL:
        path = ROOT / "kernel.py"
    else:
        folder = ROOT / "notes" / f"replay_{trial}"
        solution = json.loads((folder / "solution.json").read_text())
        filename, entry = solution["spec"]["entry_point"].split("::")
        assert solution["spec"]["destination_passing_style"] is True
        source, = solution["sources"]
        assert filename == source["path"] == "kernel.py"
        path = folder / filename
        assert path.read_bytes() == source["content"].encode()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == SOURCE_HASHES[trial], (trial, digest)
    module = import_file(f"replay_{trial}", path)
    return module, getattr(module, entry)


def instrument(module, trace, torch):
    """Record the path taken by the original entry and the last runtime stage."""
    import triton.knobs
    from triton.runtime.jit import JITFunction

    triton.knobs.compilation.always_compile = True
    state = triton.knobs.runtime

    def mark(stage):
        def hook(*args, **kwargs):
            trace["stage"] = stage
        return hook

    def compile_start(*, compile, **kwargs):
        trace["stage"] = "triton_compile"
        for key in ("signature", "constants", "configs", "num_warps", "num_stages"):
            if key in compile:
                trace[key] = compile[key]

    state.jit_cache_hook = compile_start
    state.jit_post_compile_hook = mark("triton_compile_complete")
    state.kernel_load_start_hook.add(mark("triton_module_load"))
    state.kernel_load_end_hook.add(mark("triton_module_loaded"))
    state.launch_enter_hook.add(mark("triton_enqueue"))
    state.launch_exit_hook.add(mark("triton_enqueued"))

    def attach_jit(kernel):
        original = kernel.run

        def run(*args, grid, **kwargs):
            trace["stage"] = "triton_dispatch"
            trace["launches"].append((kernel.__name__, grid, kwargs.get("num_warps")))
            trace["stream"] = torch.cuda.current_stream().cuda_stream
            trace["constants"] = [arg for arg in args if isinstance(arg, (int, float))]
            trace["options"] = kwargs
            compiled = original(*args, grid=grid, **kwargs)
            trace["resources"] = {
                "regs": compiled.n_regs, "spills": compiled.n_spills,
                "shared_bytes": compiled.metadata.shared,
            }
            return compiled
        kernel.run = run

    for value in vars(module).values():
        if isinstance(value, JITFunction):
            attach_jit(value)

    if hasattr(module, "_launch_native"):
        native = module._launch_native

        def launch(h, r, w, o, name, threads, parts):
            trace["stage"] = "native_dispatch"
            trace["launches"].append((name, (h.shape[0] * parts,), threads // 32))
            trace["stream"] = torch.cuda.current_stream().cuda_stream
            trace["options"] = {"threads": threads, "parts": parts}
            handle = native(h, r, w, o, name, threads, parts)
            attr = module.driver.CUfunction_attribute
            get_attr = module.driver.cuFuncGetAttribute
            trace["resources"] = {
                "regs": module._checked(get_attr(attr.CU_FUNC_ATTRIBUTE_NUM_REGS, handle)),
                "shared_bytes": module._checked(
                    get_attr(attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, handle)
                ),
                "local_bytes": module._checked(
                    get_attr(attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, handle)
                ),
            }
            return handle
        module._launch_native = launch

        def attach_call(binding, name, stage):
            operation = getattr(binding, name)

            def call(*args, **kwargs):
                trace["stage"] = stage
                result = operation(*args, **kwargs)
                if int(result[0]) == 0:
                    trace["stage"] = stage + "_complete"
                return result
            setattr(binding, name, call)

        attach_call(module.nvrtc, "nvrtcCompileProgram", "nvrtc_compile")
        attach_call(module.driver, "cuModuleLoadData", "native_module_load")
        attach_call(module.driver, "cuModuleGetFunction", "native_function_lookup")
        attach_call(module.driver, "cuLaunchKernel", "native_enqueue")


def fixture_tensors(card, workload, device, fixture):
    import torch

    random.seed(card.SOL_SEED)
    torch.manual_seed(card.SOL_SEED)
    args = card.gen_inputs(workload, device) + card.allocate_outputs(workload, device)
    if fixture == "strided":
        views = [
            torch.empty((*t.shape, 2), dtype=t.dtype, device=device)[..., 0] for t in args
        ]
    elif fixture == "offset":
        views = [
            torch.empty(t.numel() + 1, dtype=t.dtype, device=device)[1:].view(t.shape)
            for t in args
        ]
    else:
        return args
    for view, tensor in zip(views[:-1], args[:-1]):
        view.copy_(tensor)
    return views


def expected_launch(trial, batch, fixture):
    if trial != CONTROL:
        return EXPECTED_KERNELS[trial]
    if fixture != "card":
        return "_strided_row", (batch,), 4
    if batch <= 16:
        return "quartile_rows", (batch * 4,), 8
    if batch <= 170:
        return "half_rows", (batch * 2,), 8
    return "streaming_rows", (batch,), 4


def worker(trial):
    trace = {"stage": "import"}
    try:
        import torch
        import triton
        from cuda.bindings import driver, nvrtc

        sys.path.insert(0, str(ROOT / "eval"))
        card = import_file("replay_card", ROOT / "eval" / "leaderboard.py")
        module, entry = load_submission(trial)
        instrument(module, trace, torch)
        trace["stage"] = "device_initialize"
        torch.cuda.init()
        device = torch.device("cuda", torch.cuda.current_device())
        target = torch.cuda.get_device_capability(device)
        assert target == (10, 3), f"expected GB300, found {target}"
        print(
            f"trial={trial} sha256={SOURCE_HASHES[trial]} python={sys.version.split()[0]} "
            f"torch={torch.__version__} torch_cuda={torch.version.cuda} "
            f"triton={triton.__version__} driver={driver.cuDriverGetVersion()[1:]} "
            f"nvrtc={nvrtc.nvrtcVersion()[1:]} device={torch.cuda.get_device_name(device)} "
            f"cc={target} official_failing_stage=unknown",
            flush=True,
        )

        workloads = card.workload_views(card.load_problem())
        by_uuid = {view["workload"]["uuid"]: view for view in workloads}
        replays = [by_uuid[FAILURE_UUIDS[key]] for key in FAILURE_UUIDS]
        if trial == CONTROL:
            checks = [(view, "card") for view in replays]
            checks.extend((view, "card") for view in workloads if view not in replays)
            checks.extend((replays[1], fixture) for fixture in ("strided", "offset"))
        else:
            checks = [(by_uuid[FAILURE_UUIDS[trial]], "card")]

        cases = []
        for workload, fixture in checks:
            label = f'{workload["_wl_name"]}/{fixture}'
            trace.clear()
            trace.update(stage="fixture", launches=[], case=label)
            args = fixture_tensors(card, workload, device, fixture)
            torch.cuda.synchronize(device)
            layouts = [
                (tuple(t.shape), str(t.dtype), str(t.device), t.stride(), t.data_ptr() % 256)
                for t in args
            ]
            print(f"case={label} uuid={workload['workload']['uuid']} tensors={layouts}", flush=True)

            def call():
                trace["stage"] = "entry"
                entry(*args)
                trace["stage"] = "stream_synchronize"
                torch.cuda.current_stream(device).synchronize()
                trace["stage"] = "stream_completed"

            trace["stage"] = "profiler_start"
            events = card._profile(call)
            observed, = trace["launches"]
            assert observed == expected_launch(trial, args[0].shape[0], fixture), observed
            assert len(events) == 1 and observed[0] in events[0][0], events
            print(f"case={label} {trace} activity={events[0][0]}", flush=True)
            cases.append(f"{label}:{observed[0]}{observed[1]}x{observed[2]}w")
        print(f"trial={trial} synchronized {len(cases)}/{len(checks)} " + " ".join(cases), flush=True)
        return 0
    except Exception:
        print(f"trial={trial} first_failure={trace}", flush=True)
        traceback.print_exc()
        return 1


def main():
    if len(sys.argv) == 2:
        return worker(int(sys.argv[1]))
    passed = True
    for trial in SOURCE_HASHES:
        try:
            completed = subprocess.run([sys.executable, "-B", __file__, str(trial)], timeout=120)
            ok = completed.returncode == 0
        except subprocess.TimeoutExpired:
            print(f"trial={trial} timed out", flush=True)
            ok = False
        print(f"PROBE {'PASS' if ok else 'FAIL'} max_diff=n/a contract=launch_{trial}", flush=True)
        passed &= ok
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
