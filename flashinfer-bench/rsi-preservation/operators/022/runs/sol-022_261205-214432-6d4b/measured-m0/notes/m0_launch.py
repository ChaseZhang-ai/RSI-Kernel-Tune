"""Smoke the delivered DPS entry and verify the CUDA activity at each card shape."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import traceback

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


# Expected x-dimension from the milestone, independent of the dispatch table.
EXPECTED_GRID_X = {
    "wl0": 7,
    "wl1": 1,
    "wl2": 32,
    "wl3": 18,
    "wl4": 135,
    "wl5": 1816,
    "wl6": 1494,
    "wl7": 64,
}


def prepare_launcher_headers(scratch):
    """Use existing CPython development headers if the image omits its include path."""
    include = Path(sysconfig.get_path("include"))
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    multiarch = sysconfig.get_config_var("MULTIARCH")
    compiler = shlex.split(os.environ.get("CC", "gcc"))

    def check(extra_paths=()):
        return subprocess.run(
            [*compiler, "-I", str(include), *[f"-I{path}" for path in extra_paths],
             "-E", "-x", "c", "-"],
            input=(
                "#include <Python.h>\n"
                f"#if PY_MAJOR_VERSION != {sys.version_info.major} || "
                f"PY_MINOR_VERSION != {sys.version_info.minor}\n"
                "#error CPython header version mismatch\n"
                "#endif\n"
            ),
            text=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )

    original = check()
    if original.returncode == 0:
        return

    uv_root = Path(os.environ.get(
        "UV_PYTHON_INSTALL_DIR",
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "uv/python",
    ))
    alternatives = [
        Path(sys.base_prefix) / "include" / version,
        Path(sys.executable).resolve().parent.parent / "include" / version,
        Path("/usr/local/include") / version,
        *sorted(uv_root.glob(f"cpython-{sys.version_info.major}.{sys.version_info.minor}.*/include/{version}")),
    ]
    apt_cache = Path("/var/cache/apt/archives")
    cached_headers = sorted(apt_cache.glob(f"lib{version}-dev_*.deb"), reverse=True)
    for package in cached_headers:
        extracted = scratch / package.stem
        subprocess.run(["dpkg-deb", "-x", str(package), str(extracted)], check=True)
        alternatives.append(extracted / "usr/include" / version)

    for candidate in dict.fromkeys(alternatives):
        if not (candidate / "Python.h").is_file():
            continue
        paths = [candidate, candidate.parent]
        if multiarch:
            paths.append(candidate.parent / multiarch / version)
        if check(paths).returncode == 0:
            existing = os.environ.get("CPATH")
            os.environ["CPATH"] = os.pathsep.join([*map(str, paths), *([existing] if existing else [])])
            print(f"Triton launcher CPython headers: {candidate}", flush=True)
            return
    raise RuntimeError(f"Missing usable {version} development headers for Triton launcher\n{original.stderr.strip()}")


def verify(scratch):
    card = json.loads((ROOT / "eval/leaderboard/problem.json").read_text())
    workloads = card["group"]
    names = [workload["name"] for workload in workloads]
    if sorted(names) != sorted(EXPECTED_GRID_X):
        raise RuntimeError(f"Unexpected card workloads: {names}")

    prepare_launcher_headers(scratch)
    trace_path = scratch / "cuda.json"
    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    passed = True
    for workload in workloads:
        name = workload["name"]
        batch = workload["workload"]["axes"]["batch_size"]
        print(f"{name} B={batch} launching smoke", flush=True)
        x = torch.empty((batch, 512), device="cuda", dtype=torch.bfloat16)
        weight = torch.empty((512,), device="cuda", dtype=torch.bfloat16)
        output = torch.empty_like(x)

        run(x, weight, output)
        torch.cuda.synchronize()

        if name == names[0]:
            # Initialize Kineto's CUDA collection in a separate session. The
            # first session completed its launch but exported no kernel event.
            with profile(activities=activities) as bootstrap:
                run(x, weight, output)
                torch.cuda.synchronize()
            bootstrap.export_chrome_trace(str(trace_path))

        with profile(activities=activities) as trace:
            run(x, weight, output)
            torch.cuda.synchronize()
        trace.export_chrome_trace(str(trace_path))

        events = json.loads(trace_path.read_text())["traceEvents"]
        launches = [
            (event["args"].get("grid"), event["args"].get("block"))
            for event in events
            if event.get("cat") == "kernel"
        ]
        expected = [([EXPECTED_GRID_X[name], 1, 1], [128, 1, 1])]
        print(f"{name} B={batch} smoke=completed kernels={len(launches)} "
              f"observed_grid_block={launches} expected_grid_block={expected}", flush=True)
        passed &= launches == expected
    return passed


if __name__ == "__main__":
    try:
        with TemporaryDirectory(dir=ROOT) as scratch:
            passed = verify(Path(scratch))
    except Exception:
        traceback.print_exc()
        passed = False
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)
