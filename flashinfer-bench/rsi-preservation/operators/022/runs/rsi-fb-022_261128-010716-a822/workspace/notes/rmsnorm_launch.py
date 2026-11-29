"""Launch-only certificate for D0.1 using the unchanged SOL card inputs."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
CONTROL = 106855
SOURCES = {
    CONTROL: ("kernel.py", "8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61"),
    107618: ("prior/submission-107618.py", "a7637cf51e331bf4dd8c80bdfb9e43cca56519a363bc343ce14a195178a6d666"),
    107480: ("prior/submission-107480.py", "b9923c129da69da50c11f82e6518919276c078162a5f9bde6ca1ccfe685692b3"),
}
FAILURES = ((107618, "wl3", 0.421557), (107480, "wl2", 0.419804))


def source_path(submission):
    relative, digest = SOURCES[submission]
    path = ROOT / relative
    if path.resolve() != path:
        raise ValueError(f"expected a regular workspace file: {relative}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch for {submission}: {actual}")
    return path


def target_resources(source, warps, stages):
    import triton
    from triton.backends.compiler import GPUTarget

    compiled = triton.compile(
        source,
        target=GPUTarget("cuda", 100, 32),
        options={"num_warps": warps, "num_stages": stages},
    )
    cubin = Path(os.environ["TMPDIR"]) / "target.cubin"
    cubin.write_bytes(compiled.asm["cubin"])
    report = subprocess.check_output(["cuobjdump", "--dump-resource-usage", cubin], text=True)
    resources = {key: int(value) for key, value in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)", report)}
    regs = resources["REG"]
    shared = resources["SHARED"] + compiled.metadata.shared
    if not (regs <= 255 and warps * 32 <= 1024 and shared <= 48 * 1024):
        raise RuntimeError(f"B200 per-CTA resource limits exceeded: {resources}")
    if compiled.metadata.num_ctas != 1 or getattr(compiled.metadata, "tmem_size", 0):
        raise RuntimeError("Unexpected cluster or tensor-memory allocation")
    registers_per_warp = ((regs * 32 + 255) // 256) * 256
    registers_per_cta = max(registers_per_warp * warps, 1)
    shared_per_cta = max(((shared + 255) // 256) * 256, 1)
    resident = min(32, 64 // warps, 65536 // registers_per_cta, (228 * 1024) // shared_per_cta)
    return regs, shared, resources["STACK"], resources["LOCAL"], resident


def card():
    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard

    return leaderboard, {v["_wl_name"]: v for v in leaderboard.workload_views(leaderboard.load_problem())}


def compiled_only():
    from triton.compiler import ASTSource

    sys.path.insert(0, str(ROOT))
    import kernel

    signature = {name: "*bf16" for name in ("x_ptr", "weight_ptr", "output_ptr")}
    signature["batch_size"] = "i32"
    signature.update({name: "constexpr" for name in ("ROWS", "FEATURES", "HAS_TAIL")})
    for rows, tail in ((1, False), (4, True), (8, True)):
        attrs = {(index,): [["tt.divisibility", 16]] for index in range(3)}
        constants = dict(ROWS=rows, FEATURES=512, HAS_TAIL=tail)
        resources = target_resources(ASTSource(kernel._rmsnorm, signature, constants, attrs), 4, 1)
        print(f"B200 rows={rows} tail={tail} reg/shared/stack/local/CTA-limit={resources}")


def trace_launch(torch, fn, args, device, expected_grid, expected_block, expected_name):
    torch.cuda.synchronize(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as trace:
        fn(*args)
        torch.cuda.synchronize(device)
    path = Path(os.environ["TMPDIR"]) / "launch.json"
    trace.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    launches = [event for event in events if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if len(launches) != 1 or launches[0]["cat"] != "kernel":
        raise RuntimeError(f"expected one fused CUDA kernel, got {[(e['cat'], e['name']) for e in launches]}")
    event = launches[0]
    fields = event["args"]
    if expected_name not in event["name"] or fields["grid"] != expected_grid or fields["block"] != expected_block:
        raise RuntimeError(f"unexpected CUDA launch {event['name']}: {fields}")
    return fields.get("stream")


def cuda_version(library, api):
    version = ctypes.c_int()
    try:
        function = getattr(ctypes.CDLL(library), api)
    except (OSError, AttributeError):
        return "unavailable"
    status = function(ctypes.byref(version))
    return version.value if status == 0 else f"status:{status}"


def worker(submission, workload):
    stage = "import"
    try:
        import torch
        import triton
        import triton.compiler as compiler
        from triton.runtime.jit import JITFunction

        lb, views = card()
        start = time.perf_counter()
        fn = lb.load_entry(source_path(submission), "run")
        import_ms = (time.perf_counter() - start) * 1000
        stage = "CUDA setup and card allocation"
        device = torch.device("cuda", torch.cuda.current_device())
        lb._apply_b200_memory_cap()
        view = views[workload]
        random.seed(lb.SOL_SEED)
        torch.manual_seed(lb.SOL_SEED)
        torch.cuda.manual_seed_all(lb.SOL_SEED)
        inputs = lb.gen_inputs(view, device)
        args = inputs + lb.allocate_outputs(view, device)
        torch.cuda.synchronize(device)

        calls = []
        launch = JITFunction.run
        compile_kernel = compiler.compile
        compile_ms = 0.0

        def observe_compile(*args, **kwargs):
            nonlocal stage, compile_ms
            stage = "cold Triton compilation"
            start = time.perf_counter()
            result = compile_kernel(*args, **kwargs)
            compile_ms += (time.perf_counter() - start) * 1000
            stage = "first compiled kernel load/launch"
            return result

        def observe(kernel, *args, grid, warmup, **kwargs):
            nonlocal stage
            stage = f"cold JIT/launch {kernel.__name__} grid={grid} kwargs={kwargs}"
            start = time.perf_counter()
            compiled = launch(kernel, *args, grid=grid, warmup=warmup, **kwargs)
            calls.append((compiled, grid, kwargs, (time.perf_counter() - start) * 1000))
            return compiled

        JITFunction.run, compiler.compile = observe, observe_compile
        try:
            stage = "cold entry"
            fn(*args)
        finally:
            JITFunction.run, compiler.compile = launch, compile_kernel
        stage = "first-call synchronization"
        torch.cuda.synchronize(device)
        if len(calls) != 1:
            raise RuntimeError(f"expected one cold JIT launch, got {len(calls)}")
        compiled, grid, knobs, cold_ms = calls[0]
        warps, stages = compiled.metadata.num_warps, compiled.metadata.num_stages
        rows, tail = knobs.get("ROWS"), knobs.get("HAS_TAIL")
        batch = inputs[0].shape[0]
        if submission == CONTROL:
            expected_rows = 1 if batch <= 64 else 4 if batch <= 1024 else 8
            expected = (expected_rows, batch % expected_rows != 0, 4, 1, (triton.cdiv(batch, expected_rows),))
            if (rows, tail, warps, stages, grid) != expected:
                raise RuntimeError(f"unexpected control dispatch: grid={grid} knobs={knobs}")

        stage = "warmed call and synchronization"
        fn(*args)
        torch.cuda.synchronize(device)
        for _ in range(1, lb.SOL_ROUNDS):
            inputs = lb.gen_inputs(view, device)
        times = lb.SOL_WARMUP + lb.SOL_ITERS + 1
        pool = lb._Shifted(inputs + lb.allocate_outputs(view, device), times, lb.SOL_SEED)
        flush = lb._flush_buffer(device)
        min_alignment = [float("inf")] * len(args)
        first_offsets = None
        for index in range(times):
            stage = f"shifted allocation and L2 flush {index}"
            shifted = pool.next()
            for i, tensor in enumerate(shifted):
                ptr = tensor.data_ptr()
                min_alignment[i] = min(min_alignment[i], ptr & -ptr)
            if index == 1:
                first_offsets = [tensor.storage_offset() * tensor.element_size() for tensor in shifted]
            lb._reset_persisting_l2()
            flush.zero_()
            stage = f"shifted call {index}"
            fn(*shifted)
            stage = f"shifted synchronization {index}"
            torch.cuda.synchronize(device)
        if min(min_alignment) < lb.SOL_POOL_ALIGNMENT or not all(first_offsets):
            raise RuntimeError(f"invalid shifted timing allocations: {min_alignment}, {first_offsets}")

        stage = "CUDA launch trace"
        stream_id = trace_launch(torch, fn, shifted, device, [*grid, 1, 1][:3], [warps * 32, 1, 1], compiled.name)
        stage = "B200 cross-compilation and resources"
        target = target_resources(compiled.src, warps, stages)
        capability = ".".join(map(str, torch.cuda.get_device_capability(device)))
        stream = torch.cuda.current_stream(device).cuda_stream
        print(f"FACT {submission}/{workload} B={batch} grid={grid[0]}x{warps * 32} "
              f"R/S/T={rows}/{stages}/{int(bool(tail))} "
              f"B200={','.join(map(str, target))} local={compiled.n_regs},{compiled.metadata.shared},{compiled.n_spills} "
              f"align={min_alignment} off={first_offsets} import/compile/cold={import_ms:.0f}/{compile_ms:.0f}/{cold_ms:.0f}ms")
        if workload in ("wl3", "wl2"):
            layout = [f"{tuple(t.shape)}/{t.stride()}/{str(t.dtype).removeprefix('torch.')}" for t in args]
            driver = cuda_version("libcuda.so.1", "cuDriverGetVersion")
            cuda_build = torch.version.cuda
            cudart = cuda_version(f"libcudart.so.{cuda_build.split('.')[0]}", "cudaRuntimeGetVersion")
            print(f"FACT {submission}/{workload} {device} CC={capability} stream={stream}/{stream_id} "
                  f"{';'.join(layout)} driver/runtime/build={driver}/{cudart}/{cuda_build} "
                  f"torch={torch.__version__} triton={triton.__version__}")
        return 0
    except Exception as exc:
        print(f"FACT {submission}/{workload} {stage}: {type(exc).__name__}: {exc}", flush=True)
        return 1


def main():
    if len(sys.argv) == 3:
        return worker(int(sys.argv[1]), sys.argv[2])
    with tempfile.TemporaryDirectory(prefix=".rmsnorm-launch-", dir=ROOT / "notes") as temp:
        if sys.argv[1:] == ["--compile-only"]:
            os.environ["TMPDIR"] = temp
            os.environ["TRITON_CACHE_DIR"] = temp
            source_path(CONTROL)
            compiled_only()
            return 0

        env = dict(os.environ, TMPDIR=temp, TRITON_CACHE_DIR=temp,
                   TRITON_ALWAYS_COMPILE="1", PYTHONDONTWRITEBYTECODE="1")
        pairs = []
        availability = []
        for submission, workload, score in FAILURES:
            pairs.append((CONTROL, workload))
            try:
                source_path(submission)
            except (FileNotFoundError, ValueError) as exc:
                availability.append(f"FACT B200 {submission} {score:.6f} {workload} RUNTIME_ERROR "
                                    f"exact-source comparison pending ({type(exc).__name__})")
            else:
                pairs.append((submission, workload))
        pairs.extend((CONTROL, name) for name in ("wl0", "wl1", "wl4", "wl5", "wl6", "wl7"))
        passed = True
        for submission, workload in pairs:
            process = subprocess.run([sys.executable, __file__, str(submission), workload], env=env, cwd=ROOT)
            passed &= process.returncode == 0
        for message in availability:
            print(message)
        print("FACT B200 resources=reg/thread,shared/CTA,stack,local,CTA/SM limit; local=reg/thread,dynamic shared,spills")
        print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")
        return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
