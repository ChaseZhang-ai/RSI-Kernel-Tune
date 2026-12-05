"""Smoke the archived control's launch count, geometry, and synchronization."""

import faulthandler
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import traceback


ROOT = Path(__file__).resolve().parents[1]
SEED_SHA256 = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
BATCHES = (7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15)
WIDTH = 4096


def configure_launcher_headers(scratch, triton):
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
        raise RuntimeError(f"CPython {version} development headers unavailable")

    runtime = Path(triton.__file__).resolve().parent / "runtime"
    include_paths = [str(headers), *extra_includes]
    if (runtime / "launch.h").is_file():
        include_paths.append(str(runtime))
    if configured:
        include_paths.append(configured)
    os.environ["C_INCLUDE_PATH"] = os.pathsep.join(include_paths)
    print(f"launcher Python.h={headers / 'Python.h'}")


def launch_cases(run, stream, cases, stage):
    for name, args, _ in cases:
        print(f"{stage}: dispatch batch={name} stream={stream.cuda_stream}")
        run(*args)
        print(f"{stage}: synchronize batch={name}")
        stream.synchronize()
        print(f"{stage}: completed batch={name}")


def collect_launches(run, stream, cases):
    from cupti import cupti

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def request_buffer():
        return 1024 * 1024, 0

    def complete_buffer(activities):
        for kernel in activities:
            if kernel.kind == kind:
                grid = (kernel.grid_x, kernel.grid_y, kernel.grid_z)
                block = (kernel.block_x, kernel.block_y, kernel.block_z)
                records.append((kernel.start, str(kernel.name), grid, block))

    print("activity: enable CUPTI kernel tracing")
    cupti.activity_enable(kind)
    cupti.activity_register_callbacks(request_buffer, complete_buffer)
    launch_cases(run, stream, cases, "activity")
    print("activity: flush")
    cupti.activity_flush_all(0)
    print("activity: disable")
    cupti.activity_disable(kind)

    kernels = sorted(records, key=lambda record: record[0])
    expected = [(name, geometry) for name, _, geometry in cases if geometry is not None]
    if len(kernels) != len(expected):
        print(f"kernel count: observed={len(kernels)} expected={len(expected)}")
        return False
    matches = True
    for (name, (symbol, grid_x, block_x)), (_, kernel, grid, block) in zip(expected, kernels, strict=True):
        print(f"batch={name} kernel={kernel} grid={grid} block={block}")
        matches &= symbol in kernel and grid == (grid_x, 1, 1) and block == (block_x, 1, 1)
    return matches


def main(scratch):
    digest = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        print(f"seed SHA-256 mismatch: {digest}")
        return False

    print("setup: import torch and triton")
    import torch
    import triton

    configure_launcher_headers(scratch, triton)
    sys.path.insert(0, str(ROOT))
    print("setup: import seed")
    from kernel import run

    print("setup: initialize CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    print(f"seed={digest} device={device} gpu={props.name} cc={props.major}.{props.minor} "
          f"torch={torch.__version__} cuda={torch.version.cuda} triton={triton.__version__}")

    options = {"device": device, "dtype": torch.bfloat16}
    print("setup: create stream and allocate fixtures")
    stream = torch.cuda.Stream(device=device)
    cases = []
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
            cases.append((str(batch), (h[:batch], r[:batch], w, out[:batch]), expected))

        strided = (
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones((2, 2 * WIDTH), **options)[:, ::2],
            torch.ones(2 * WIDTH, **options)[::2],
            torch.empty((2, 2 * WIDTH), **options)[:, ::2],
        )
        cases.append(("strided", strided, ("_strided_row", 2, 128)))
        cases.append(("empty", (h[:0], r[:0], w, out[:0]), None))
        print("setup: synchronize fixtures")
        stream.synchronize()

        launch_cases(run, stream, cases, "smoke")
        return collect_launches(run, stream, cases)


def supervise():
    with tempfile.TemporaryDirectory(dir=ROOT / "notes") as tmp:
        env = os.environ.copy()
        env["TMPDIR"] = tmp
        env["TRITON_CACHE_DIR"] = str(Path(tmp) / "triton-cache")
        result = subprocess.run(
            [sys.executable, "-Bu", __file__, "--worker", tmp],
            env=env, timeout=150, check=False,
        )
        return result.returncode == 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        faulthandler.dump_traceback_later(110)
        try:
            sys.exit(0 if main(Path(sys.argv[2])) else 1)
        finally:
            faulthandler.cancel_dump_traceback_later()
    try:
        passed = supervise()
    except subprocess.TimeoutExpired:
        print("smoke worker exceeded 150 seconds")
        passed = False
    except Exception:
        traceback.print_exc()
        passed = False
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")
