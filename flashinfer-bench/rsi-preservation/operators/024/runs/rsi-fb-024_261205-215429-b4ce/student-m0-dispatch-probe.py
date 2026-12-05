"""Smoke the staged entry and verify its warmed GPU launch footprint."""

import json
import os
from pathlib import Path
import re
import sys
import sysconfig
from tempfile import TemporaryDirectory

import torch
from torch.profiler import ProfilerActivity, profile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernel import run


HIDDEN = 2048
PROFILER_ACTIVITIES = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
EXPECTED = (
    ("wl0", 6, "dense", ("_rms_rows", (6, 4, 1), (256, 1, 1))),
    ("wl1", 1, "dense", ("_rms_rows", (1, 4, 1), (256, 1, 1))),
    ("wl2", 34, "dense", ("_rms_rows", (34, 4, 1), (128, 1, 1))),
    ("wl3", 79, "dense", ("_rms_rows", (79, 2, 1), (128, 1, 1))),
    ("wl4", 16254, "dense", ("_rms_stream", (8127, 1, 1), (256, 1, 1))),
    ("wl5", 12383, "dense", ("_rms_stream", (6192, 1, 1), (256, 1, 1))),
    ("wl6", 64, "dense", ("_rms_rows", (64, 2, 1), (128, 1, 1))),
    ("strided", 12383, "strided", ("_rms_rows", (12383, 1, 1), (128, 1, 1))),
    ("unaligned", 12383, "unaligned", ("_rms_rows", (12383, 1, 1), (128, 1, 1))),
    ("empty", 0, "dense", None),
)


def configure_launcher_headers():
    """Expose a matching installed CPython header directory to GCC."""
    major, minor = sys.version_info[:2]
    include_name = f"python{major}.{minor}"
    search = [Path(sysconfig.get_path("include")), Path(sysconfig.get_path("platinclude"))]
    search.extend(Path(path) for path in os.environ.get("CPATH", "").split(os.pathsep) if path)
    for prefix in (sys.prefix, sys.base_prefix, "/usr", "/usr/local", "/opt/sol", "/opt/conda"):
        search.append(Path(prefix) / "include" / include_name)

    uv_root = Path(os.environ.get("UV_PYTHON_INSTALL_DIR", Path.home() / ".local/share/uv/python"))
    search.extend(uv_root.glob(f"cpython-{major}.{minor}.*/include/{include_name}"))
    search.extend((Path.home() / ".pyenv/versions").glob(f"{major}.{minor}.*/include/{include_name}"))
    search.extend(Path("/opt/sol").glob(f"*/include/{include_name}"))

    for directory in dict.fromkeys(search):
        if not (directory / "Python.h").is_file():
            continue
        patchlevel = directory / "patchlevel.h"
        if not patchlevel.is_file():
            continue
        version = re.findall(r"^#define\s+PY_(?:MAJOR|MINOR)_VERSION\s+(\d+)", patchlevel.read_text(), re.M)
        if version != [str(major), str(minor)]:
            continue
        existing = os.environ.get("CPATH")
        os.environ["CPATH"] = os.pathsep.join((str(directory), existing)) if existing else str(directory)
        print(f"Triton launcher Python headers: {directory}", flush=True)
        return

    raise SystemExit(
        f"Triton launcher build requires CPython {major}.{minor} development headers. "
        f"Python.h was missing from the matching include directories checked: {search}"
    )


def make_args(batch, layout):
    options = {"device": "cuda", "dtype": torch.bfloat16}
    if layout == "strided":
        x = torch.ones((batch, 2 * HIDDEN), **options)[:, ::2]
        w = torch.ones(2 * HIDDEN, **options)[::2]
        y = torch.empty((batch, 2 * HIDDEN), **options)[:, ::2]
    elif layout == "unaligned":
        x = torch.ones(batch * HIDDEN + 1, **options)[1:].view(batch, HIDDEN)
        w = torch.ones(HIDDEN + 1, **options)[1:]
        y = torch.empty(batch * HIDDEN + 1, **options)[1:].view(batch, HIDDEN)
    else:
        x = torch.ones((batch, HIDDEN), **options)
        w = torch.ones(HIDDEN, **options)
        y = torch.empty((batch, HIDDEN), **options)

    for tensor in (x, w, y):
        assert tensor.is_contiguous() == (layout != "strided")
        if layout == "unaligned":
            assert tensor.data_ptr() % 32 != 0
        elif layout == "dense":
            assert tensor.data_ptr() % 32 == 0
    return x, w, y


def capture(args, trace_path):
    run(*args)
    torch.cuda.synchronize()
    with profile(activities=PROFILER_ACTIVITIES) as trace:
        run(*args)
        torch.cuda.synchronize()
    trace.export_chrome_trace(str(trace_path))
    result = []
    for event in json.loads(trace_path.read_text())["traceEvents"]:
        if event.get("cat") == "kernel":
            result.append(
                (event["name"], tuple(event["args"]["grid"]), tuple(event["args"]["block"]))
            )
    return result


def main():
    configure_launcher_headers()
    # The first profiler session can miss GPU activity during initialization.
    _, batch, layout, _ = EXPECTED[0]
    prime_args = make_args(batch, layout)
    run(*prime_args)
    torch.cuda.synchronize()
    with profile(activities=PROFILER_ACTIVITIES):
        run(*prime_args)
        torch.cuda.synchronize()

    passed = True
    with TemporaryDirectory(dir=ROOT / "notes") as directory:
        trace_path = Path(directory) / "trace.json"
        for name, batch, layout, expected in EXPECTED:
            actual = capture(make_args(batch, layout), trace_path)
            matches = actual == ([] if expected is None else [expected])
            print(f"{name}: observed={actual!r} expected={expected!r}", flush=True)
            passed &= matches
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")


if __name__ == "__main__":
    main()
