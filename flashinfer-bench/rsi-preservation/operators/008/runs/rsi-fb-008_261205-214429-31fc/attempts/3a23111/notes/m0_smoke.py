"""Check launch completion, CUPTI launch geometry, and the split scratch ABI."""

import faulthandler
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import traceback

ROWS = (
    *range(256, 7, -8), 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15,
)
N = 4096
K = 14336


def configure_python_headers(workdir):
    """Expose an existing matching CPython SDK to GCC for this probe process."""
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    include_name = f"python{version}{sys.abiflags}"
    multiarch = sysconfig.get_config_var("MULTIARCH")
    configured = [
        sysconfig.get_path("include"), sysconfig.get_path("platinclude"),
        sysconfig.get_config_var("INCLUDEPY"), sysconfig.get_config_var("CONFINCLUDEPY"),
    ]
    includes = [Path(path) for path in configured if path]
    includes.extend(Path(path) for path in os.getenv("C_INCLUDE_PATH", "").split(":") if path)
    prefixes = [Path(prefix) for prefix in (sys.prefix, sys.base_prefix, "/usr/local", "/opt/sol")]
    if prefix := os.getenv("CONDA_PREFIX"):
        prefixes.append(Path(prefix))
    roots = (
        (Path(os.getenv("UV_PYTHON_INSTALL_DIR", Path.home() / ".local/share/uv/python")), f"cpython-{version}*"),
        (Path(os.getenv("PYENV_ROOT", Path.home() / ".pyenv")) / "versions", f"{version}*"),
        (Path.home() / "miniconda3/envs", "*"),
        (Path.home() / "miniforge3/envs", "*"),
        (Path("/opt"), "*"),
        (Path("/usr/local"), f"*{version}*"),
    )
    prefixes.extend(prefix for root, pattern in roots for prefix in sorted(root.glob(pattern)))
    includes.extend(prefix / "include" / include_name for prefix in prefixes)
    includes.extend(prefix / "include" / multiarch / include_name for prefix in prefixes if multiarch)

    def select_headers(directories):
        for include in dict.fromkeys(directories):
            header = include / "patchlevel.h"
            if not ((include / "Python.h").is_file() and header.is_file()):
                continue
            macros = dict(re.findall(r"^#define\s+PY_(MAJOR|MINOR)_VERSION\s+(\d+)", header.read_text(), re.M))
            if (macros.get("MAJOR"), macros.get("MINOR")) == tuple(version.split(".")):
                if (include / "pyconfig.h").is_file():
                    return include
        return None

    include = select_headers(includes)
    if include is None and (dpkg_deb := shutil.which("dpkg-deb")):
        # A runner may have cached the development package without installing it.
        archives = Path("/var/cache/apt/archives")
        unpacked = workdir / "python-dev"
        deb_arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(os.uname().machine)
        if deb_arch:
            for package in (f"libpython{version}-dev", f"python{version}-dev"):
                candidates = sorted(archives.glob(f"{package}_*_{deb_arch}.deb"))
                if candidates:
                    subprocess.run([dpkg_deb, "-x", str(candidates[-1]), str(unpacked)], check=True)
            sdk = unpacked / "usr/include"
            include = select_headers([sdk / include_name])
            if include is not None:
                # Debian's pyconfig.h includes the multiarch header via this root.
                includes.insert(0, sdk)

    if include is None:
        raise RuntimeError(f"CPython {version} development headers are missing from the runner")
    print(f"Triton launcher Python headers: {include}", flush=True)
    os.environ["C_INCLUDE_PATH"] = os.pathsep.join(
        str(path) for path in dict.fromkeys([include, *includes]) if path.is_dir()
    )


def smoke(torch, run, b):
    for rows in ROWS:
        a = b.new_empty((rows, K))
        c = b.new_empty((rows, N))
        print(f"Smoke launch M={rows}", flush=True)
        run(a, b, c)
        torch.cuda.synchronize()
        print(f"Smoke complete M={rows}", flush=True)


def trace(torch, run, b):
    # Kineto's CUDA profiler records CUPTI kernel activity, including CTA sizes.
    expected = {
        2053: [("_direct", (544, 1, 1))],
        70: [("_split_producer", (64, 2, 1)), ("_split_merge", (1120, 1, 1))],
        1: [("_single_row", (2048, 1, 1))],
    }
    inputs = {
        rows: (b.new_empty((rows, K)), b.new_empty((rows, N)))
        for rows in expected
    }
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
        for rows, (a, c) in inputs.items():
            print(f"Tracing M={rows}", flush=True)
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
            ) as prof:
                run(a, b, c)
                torch.cuda.synchronize()
            filename = Path(tmp) / "activity.json"
            prof.export_chrome_trace(str(filename))
            events = json.loads(filename.read_text())["traceEvents"]
            launches = sorted(
                (event for event in events if event.get("cat") == "kernel"),
                key=lambda event: event["ts"],
            )
            summary = []
            for event in launches:
                args = event["args"]
                summary.append({
                    "name": event["name"],
                    "grid": args.get("grid"),
                    "block": args.get("block"),
                    "registers": args.get("registers per thread"),
                    "shared": args.get("shared memory"),
                })
            print(f"CUPTI M={rows} {summary}")
            ok = len(launches) == len(expected[rows]) and all(
                name in event["name"]
                and tuple(event["args"].get("grid", ())) == grid
                and tuple(event["args"].get("block", ())) == (128, 1, 1)
                for event, (name, grid) in zip(launches, expected[rows])
            )
            verdict = "PASS" if ok else "FAIL"
            yield f"PROBE {verdict} max_diff=n/a"


def split_abi(torch, launch_short, b):
    rows, col = 70, 4095
    a = b.new_zeros((rows, K))
    c = b.new_empty((rows, N))
    b.zero_()
    a[-1, 0:2] = 1
    a[-1, -2:] = 1
    b[col, 0], b[col, 1] = 2048, 0.5
    b[col, -2], b[col, -1] = -2048, 0.25
    partial = torch.empty((2, rows, N), device="cuda", dtype=torch.float32)
    launch_short(a, b, c, partial, rows)
    parts = partial[:, -1, col].tolist()
    output = c[-1, col].item()
    diff = (abs(parts[0] - 2048.5) + abs(parts[1] + 2047.75)
            + abs(output - 0.75))
    print(f"Split planes {parts}, destination {output}")
    verdict = "PASS" if diff == 0 else "FAIL"
    return f"PROBE {verdict} max_diff={diff}"


def run_checks():
    faulthandler.enable()
    faulthandler.dump_traceback_later(30, repeat=True)
    try:
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            print("Locating Python development headers", flush=True)
            configure_python_headers(Path(tmp))
            print("Importing PyTorch", flush=True)
            import torch

            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            print("Importing the delivery kernel", flush=True)
            import kernel

            print("Allocating CUDA input", flush=True)
            b = torch.empty((N, K), device="cuda", dtype=torch.float16)
            smoke(torch, kernel.run, b)
            print("PROBE PASS max_diff=n/a", flush=True)
            print("Collecting warmed CUPTI launch records", flush=True)
            for verdict in trace(torch, kernel.run, b):
                print(verdict, flush=True)
            print("Checking split scratch values", flush=True)
            print(split_abi(torch, kernel._launch_short, b), flush=True)
    except Exception:
        traceback.print_exc()
        print("PROBE FAIL max_diff=n/a", flush=True)
    finally:
        faulthandler.cancel_dump_traceback_later()


def main():
    print("M0 probe started", flush=True)
    # A parent timeout can report a verdict even if CUDA or the compiler blocks
    # the worker inside native code. The worker logs its active stage above.
    try:
        result = subprocess.run([sys.executable, "-u", __file__, "--worker"], timeout=180)
    except subprocess.TimeoutExpired:
        print("M0 probe worker exceeded 180s", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)
        return
    if result.returncode:
        print(f"M0 probe worker exited with status {result.returncode}", flush=True)
        print("PROBE FAIL max_diff=n/a", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        run_checks()
    else:
        main()
