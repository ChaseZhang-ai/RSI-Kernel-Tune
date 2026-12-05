"""Smoke the archived control's launch count, geometry, and synchronization."""

from contextlib import nullcontext
from ctypes import c_void_p
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import traceback
from unittest.mock import patch

import torch
import triton
from cuda.bindings import driver
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
BATCHES = (7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15)
WIDTH = 4096


def configure_launcher_headers(scratch):
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    include_dir = f"python{version}{sys.abiflags}"
    configured = os.environ.get("C_INCLUDE_PATH", "")
    shared = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    uv_python = Path(os.environ.get("UV_PYTHON_INSTALL_DIR", shared / "uv/python"))
    candidates = [Path(sysconfig.get_path(kind)) for kind in ("include", "platinclude")]
    candidates.extend(Path(path) for path in configured.split(os.pathsep) if path)
    candidates.extend((Path("/usr/local/include") / include_dir,
                       Path("/opt/sol/include") / include_dir))
    candidates.extend(sorted(uv_python.glob(f"cpython-{version}*/include/{include_dir}")))
    candidates.extend(sorted((Path.home() / ".pyenv/versions").glob(f"{version}*/include/{include_dir}")))

    headers = next((path for path in candidates if (path / "Python.h").is_file()), None)
    extra_includes = []
    if headers is None and shutil.which("dpkg-deb"):
        cache = Path("/var/cache/apt/archives")
        packages = [sorted(cache.glob(f"{name}{version}-dev_*.deb"))
                    for name in ("libpython", "python")]
        package = next((group[-1] for group in packages if group), None)
        if package is not None:
            unpacked = scratch / "python-dev"
            subprocess.run(["dpkg-deb", "--extract", str(package), str(unpacked)], check=True)
            extracted_include = unpacked / "usr/include"
            candidate = extracted_include / include_dir
            if (candidate / "Python.h").is_file():
                headers = candidate
                extra_includes.append(str(extracted_include))
                multiarch = sysconfig.get_config_var("MULTIARCH")
                if multiarch:
                    extra_includes.append(str(extracted_include / multiarch))

    if headers is None:
        return False

    runtime = Path(triton.__file__).resolve().parent / "runtime"
    include_paths = [str(headers), *extra_includes]
    if (runtime / "launch.h").is_file():
        include_paths.append(str(runtime))
    if configured:
        include_paths.append(configured)
    os.environ["C_INCLUDE_PATH"] = os.pathsep.join(include_paths)
    print(f"launcher Python.h={headers / 'Python.h'}")
    return True


def compile_strided(jit_kernel, tensors, strides, warps, capability):
    names = jit_kernel.arg_names
    constants = dict(zip(names[4:], strides, strict=True))
    signature = {name: "*bf16" for name in names[:4]}
    signature.update(dict.fromkeys(constants, "constexpr"))
    attrs = {(i,): [["tt.divisibility", 16]]
             for i, tensor in enumerate(tensors) if tensor.data_ptr() % 16 == 0}
    major, minor = capability
    target = GPUTarget("cuda", major * 10 + minor, 32)
    source = ASTSource(jit_kernel, signature, constexprs=constants, attrs=attrs)
    return triton.compile(source, target=target, options={"num_warps": warps})


def launch_strided(jit_kernel, checked, modules, h, r, w, out, *strides,
                   grid, num_warps, warmup):
    assert not warmup
    tensors = (h, r, w, out)
    cubin = compile_strided(jit_kernel, tensors, strides, num_warps,
                           torch.cuda.get_device_capability(h.device))
    metadata = cubin.metadata
    assert metadata.num_ctas == 1 and metadata.num_warps == num_warps
    assert not getattr(metadata, "global_scratch_size", 0)
    assert not getattr(metadata, "profile_scratch_size", 0)

    module = checked(driver.cuModuleLoadData(bytearray(cubin.asm["cubin"])))
    modules.append(module)
    function = checked(driver.cuModuleGetFunction(module, cubin.name.encode()))
    params = [tensor.data_ptr() for tensor in tensors]
    # Some Triton versions append unused global/profiling scratch pointers.
    for index in range(7):
        status, _, size = driver.cuFuncGetParamInfo(function, index)
        if status == driver.CUresult.CUDA_ERROR_INVALID_VALUE:
            assert 4 <= index <= 6
            break
        checked((status,))
        assert size == 8
        if index >= 4:
            params.append(0)
    else:
        raise RuntimeError("unexpected Triton kernel parameter layout")

    grid_xyz = tuple(grid) + (1,) * (3 - len(grid))
    stream = torch.cuda.current_stream(h.device).cuda_stream
    checked(driver.cuLaunchKernel(
        function, *grid_xyz, num_warps * 32, 1, 1, metadata.shared, stream,
        (tuple(params), (c_void_p,) * len(params)), 0,
    ))


def main(scratch):
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"seed SHA-256 mismatch: {digest}")
        return False

    have_headers = configure_launcher_headers(scratch)
    sys.path.insert(0, str(ROOT))
    from kernel import _checked, _strided_row, run

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"seed={digest} device={device} gpu={props.name} cc={props.major}.{props.minor} "
          f"torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}")

    options = {"device": device, "dtype": torch.bfloat16}
    stream = torch.cuda.Stream(device=device)
    calls = []
    with torch.cuda.device(device), torch.cuda.stream(stream):
        h = torch.ones((max(BATCHES), WIDTH), **options)
        r = torch.ones_like(h)
        w = torch.ones(WIDTH, **options)
        out = torch.empty_like(h)
        assert all(t.is_contiguous() and t.data_ptr() % 32 == 0 for t in (h, r, w, out))
        for batch in BATCHES:
            if batch <= 16:
                expected = ("quartile_rows", batch * 4, 256)
            elif batch <= 170:
                expected = ("half_rows", batch * 2, 256)
            else:
                expected = ("streaming_rows", batch, 128)
            calls.append((str(batch), (h[:batch], r[:batch], w, out[:batch]), expected))

        strided = (
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones(2 * WIDTH, **options)[::2],
            torch.empty((2, 2 * WIDTH), **options)[:, ::2],
        )
        calls.append(("strided", strided, ("_strided_row", 2, 128)))
        stream.synchronize()

        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        modules = []

        def launch_without_headers(*args, **kwargs):
            return launch_strided(_strided_row, _checked, modules, *args, **kwargs)

        launcher = nullcontext()
        if not have_headers:
            print("Python.h unavailable. The auxiliary stride dispatch uses the CUDA driver "
                  "to launch its Triton cubin. The card dispatches use the seed launcher.")
            launcher = patch.object(_strided_row, "run", launch_without_headers)
        try:
            with launcher, torch.profiler.profile(activities=activities) as profile:
                for name, args, _ in calls:
                    print(f"launch batch={name} stream={stream.cuda_stream}")
                    run(*args)
                    stream.synchronize()
                run(h[:0], r[:0], w, out[:0])
                stream.synchronize()
        finally:
            for module in modules:
                _checked(driver.cuModuleUnload(module))

    trace = scratch / "launches.json"
    profile.export_chrome_trace(str(trace))
    records = json.loads(trace.read_text())["traceEvents"]
    kernels = sorted((event for event in records if event.get("cat") == "kernel"),
                     key=lambda event: event["ts"])

    if len(kernels) != len(calls):
        print(f"kernel count: observed={len(kernels)} expected={len(calls)}")
        return False
    matches = True
    for (name, _, (symbol, grid_x, block_x)), event in zip(calls, kernels):
        grid = event["args"]["grid"]
        block = event["args"]["block"]
        print(f"batch={name} kernel={event['name']} grid={grid} block={block}")
        matches &= symbol in event["name"] and grid == [grid_x, 1, 1] and block == [block_x, 1, 1]
    return matches


if __name__ == "__main__":
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / "notes") as tmp:
            scratch = Path(tmp)
            tempfile.tempdir = tmp
            os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton-cache")
            passed = main(scratch)
    except Exception:
        traceback.print_exc()
        passed = False
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")
