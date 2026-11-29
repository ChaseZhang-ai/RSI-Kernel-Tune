"""Compile the confirmed seed for B200 and smoke its launch routes on the runner."""

import hashlib
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SEED_HASH = "a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0"
FOCUS_UUID = "042aaf83-e452-482a-844f-0267918beaf2"
LOAD_BALANCING = "CU_CLUSTER_SCHEDULING_POLICY_LOAD_BALANCING"


class FingerprintMismatch(Exception):
    pass


def report(phase, state, **fields):
    print(phase, state, *(f"{key}={value}" for key, value in fields.items()), flush=True)


def require_equal(actual, expected):
    if actual != expected:
        raise FingerprintMismatch(f"observed={actual!r}, expected={expected!r}")


def export_b200(seed):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    class CubinReady(Exception):
        pass

    def capture(cubin):
        binaries["native"] = bytes(cubin)
        raise CubinReady

    binaries = {}
    report("native.compile", "begin", target=(10, 0))
    with patch.object(seed.driver, "cuModuleLoadData", capture):
        try:
            seed._compile(10, 0, 0)
        except CubinReady:
            report("native.compile", "ok", cubin_bytes=len(binaries["native"]))

    report("triton.compile", "begin", target=(10, 0), route="unaligned")
    row = seed._unaligned_row
    source = ASTSource(row, {name: "*bf16" for name in row.arg_names})
    compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32), options={"num_warps": 8})
    require_equal((compiled.metadata.target.arch, compiled.metadata.num_warps), (100, 8))
    binaries["triton"] = compiled.asm["cubin"]
    report("triton.compile", "ok", shared_bytes=compiled.metadata.shared,
           cubin_bytes=len(binaries["triton"]))

    for route, cubin in binaries.items():
        path = Path(os.environ["TRITON_CACHE_DIR"]) / f"{route}.cubin"
        path.write_bytes(cubin)
        subprocess.run(["cuobjdump", "--dump-resource-usage", str(path)], check=True)


def launch_card(seed, arm):
    import torch
    import leaderboard as card

    device = torch.device("cuda", torch.cuda.current_device())
    report("runtime", "ok", gpu=torch.cuda.get_device_name(device),
           target=torch.cuda.get_device_capability(device), arm=arm)
    card._apply_b200_memory_cap()
    stream = torch.cuda.current_stream(device)
    driver = seed.driver
    entries = {}
    observed = []

    def trace_call(phase, fn):
        def call(*args, **kwargs):
            report(phase, "begin")
            result = fn(*args, **kwargs)
            report(phase, "ok" if int(result[0]) == 0 else "error", status=result[0])
            return result
        return call

    def trace_function(module, name):
        result = get_function(module, name)
        if int(result[0]) == 0:
            entries[int(result[1])] = name.decode()
        return result

    driver.cuModuleLoadData = trace_call("native.module_load", driver.cuModuleLoadData)
    seed.nvrtc.nvrtcCompileProgram = trace_call("native.compile", seed.nvrtc.nvrtcCompileProgram)
    get_function = driver.cuModuleGetFunction
    driver.cuModuleGetFunction = trace_function
    launch = driver.cuLaunchKernel
    launch_ex = driver.cuLaunchKernelEx

    def report_resources(fn, threads, shared):
        attr = driver.CUfunction_attribute

        def read(key):
            return seed._checked(driver.cuFuncGetAttribute(getattr(attr, key), fn))

        ctas = seed._checked(driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, threads, shared))
        report("native.resources", "observed", entry=entries[int(fn)],
               static_shared=read("CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES"),
               registers=read("CU_FUNC_ATTRIBUTE_NUM_REGS"),
               local_bytes=read("CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES"),
               max_threads=read("CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK"), active_ctas=ctas)

    def fingerprint(fn, grid, block, shared, handle, cluster, policy):
        entry = entries[int(fn)]
        report("native.fingerprint", "observed", entry=entry, grid=grid, block=block,
               dynamic_shared=shared, cluster=cluster, policy=policy,
               stream=hex(int(handle)))
        require_equal((entry, grid, block, shared, cluster, policy, int(handle)),
                      (*expected, stream.cuda_stream))
        observed.append((fn, block[0], shared))

    def observe_launch(fn, gx, gy, gz, bx, by, bz, shared, handle, params, extra):
        fingerprint(fn, (gx, gy, gz), (bx, by, bz), shared, handle, (1, 1, 1), None)
        return launch(fn, gx, gy, gz, bx, by, bz, shared, handle, params, extra)

    def observe_launch_ex(config, fn, params, extra):
        ids = driver.CUlaunchAttributeID
        attrs = {a.id: a.value for a in config.attrs}
        require_equal(config.numAttrs, len(attrs))
        dim = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION].clusterDim
        policy = attrs[ids.CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE]
        fingerprint(fn, (config.gridDimX, config.gridDimY, config.gridDimZ),
                    (config.blockDimX, config.blockDimY, config.blockDimZ),
                    config.sharedMemBytes, config.hStream, (dim.x, dim.y, dim.z),
                    policy.clusterSchedulingPolicyPreference.name)
        return launch_ex(config, fn, params, extra)

    driver.cuLaunchKernel = trace_call("native.cuLaunchKernel", observe_launch)
    driver.cuLaunchKernelEx = trace_call("native.cuLaunchKernelEx", observe_launch_ex)

    class ObservedRow:
        def __getitem__(self, grid):
            def call(*args, **knobs):
                require_equal((grid, knobs["num_warps"]), ((32,), 8))
                report("triton.compile", "begin")
                compiled = row.run(*args, grid=grid, warmup=True, **knobs)
                report("triton.compile", "ok", target=compiled.metadata.target.arch)
                report("triton.module_load", "begin")
                compiled._init_handles()
                report("triton.module_load", "ok")
                report("triton.launch", "begin", entry=compiled.name, grid=(*grid, 1, 1),
                       block=(compiled.metadata.num_warps * 32, 1, 1),
                       dynamic_shared=compiled.metadata.shared,
                       cluster_ctas=getattr(compiled.metadata, "num_ctas", 1),
                       registers=compiled.n_regs, spills=compiled.n_spills,
                       stream=hex(stream.cuda_stream))
                row[grid](*args, **knobs)
                observed.append(None)
                report("triton.launch", "ok")
            return call

    row = seed._unaligned_row
    seed._unaligned_row = ObservedRow()

    workloads = card.workload_views(card.load_problem())
    require_equal([view["workload"]["axes"]["batch_size"] for view in workloads],
                  [7, 1, 32, 18, 539, 14521, 11949, 64])
    require_equal([v["workload"]["axes"]["batch_size"] for v in workloads
                   if v["workload"]["uuid"] == FOCUS_UUID], [32])
    for view in workloads:
        workload = view["workload"]
        focused = workload["uuid"] == FOCUS_UUID
        if focused != (arm != "group"):
            continue
        batch = workload["axes"]["batch_size"]
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        args = card.gen_inputs(view, device) + card.allocate_outputs(view, device)
        if arm == "unaligned":
            shifted = [torch.empty(t.numel() + 1, device=device, dtype=t.dtype)[1:].view(t.shape)
                       for t in args]
            for dst, src in zip(shifted[:-1], args[:-1]):
                dst.copy_(src)
            args = shifted
        alignment = tuple(t.data_ptr() % 32 for t in args)
        require_equal(alignment, ((2,) if arm == "unaligned" else (0,)) * len(args))
        report("workload", "begin", name=view["_wl_name"], uuid=workload["uuid"],
               shape=args[0].shape, pointer_mod_32=alignment, stream=hex(stream.cuda_stream))
        if batch <= 40:
            expected = ("split_four", (batch, 4, 1), (448, 1, 1), 0,
                        (1, 4 if batch <= 24 else 1, 1), LOAD_BALANCING)
        elif batch <= 64:
            expected = ("split_two", (batch, 2, 1), (448, 1, 1), 0, (1, 1, 1), LOAD_BALANCING)
        else:
            expected = ("whole_row", (batch, 1, 1), (224, 1, 1), 0, (1, 1, 1), None)

        # A synchronization before the launch isolates faults in input preparation.
        report("input_sync", "begin")
        stream.synchronize()
        report("input_sync", "ok")
        observed.clear()
        seed.run(*args)
        report("stream_sync", "begin")
        stream.synchronize()
        report("stream_sync", "ok", name=view["_wl_name"])
        require_equal(len(observed), 1)
        require_equal(observed[0] is None, arm == "unaligned")
        if observed[0] is not None:
            report_resources(*observed[0])


def main():
    path = ROOT / "kernel.py"
    require_equal(hashlib.sha256(path.read_bytes()).hexdigest(), SEED_HASH)
    if len(sys.argv) == 3 and sys.argv[1] == "--arm":
        sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
        import kernel as seed

        arm = sys.argv[2]
        if arm == "export":
            export_b200(seed)
        else:
            launch_card(seed, arm)
        return 0

    compile_only = sys.argv[1:] == ["--export-only"]
    arms = ("export",) if compile_only else (
        "focus", "unaligned", "group", "export",
    )
    report("campaign", "control", seed=SEED_HASH, failed_trial=106685,
           failed_source="unavailable in supplied inputs")
    failure = 0
    with tempfile.TemporaryDirectory(prefix=".d01-", dir=ROOT) as directory:
        env = dict(os.environ, TRITON_CACHE_DIR=directory, CUDA_CACHE_PATH=directory,
                   TMPDIR=directory)
        for arm in arms:
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                     "--arm", arm], cwd=ROOT, env=env)
            if result.returncode != 0:
                report("arm", "stopped", name=arm, exit_code=result.returncode)
                failure = failure or abs(result.returncode)
    if failure:
        return failure
    if not compile_only:
        print("PROBE PASS max_diff=n/a")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FingerprintMismatch as error:
        report("fingerprint", "mismatch", detail=error)
        print("PROBE FAIL max_diff=n/a")
        sys.exit(2)
