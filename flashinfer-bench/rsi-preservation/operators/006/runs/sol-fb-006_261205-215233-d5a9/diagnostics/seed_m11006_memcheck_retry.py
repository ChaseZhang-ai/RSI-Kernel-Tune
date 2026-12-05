"""Reproduce official trial #106684's M=11006 runtime error under memcheck."""

import importlib.util
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import sysconfig
import tarfile
from tempfile import TemporaryDirectory


LAUNCH_COMPLETE = "SEED_LAUNCH_COMPLETE"
ERROR_SUMMARY = re.compile(r"ERROR SUMMARY:\s+(\d+)\s+errors?\b")
COMPILER_FAILURE = re.compile(r"fatal error:|cannot find -l|undefined reference")


def compiler_environment(notes, build_dir):
    includes = []
    if not any(
        (Path(sysconfig.get_path(kind)) / "Python.h").is_file()
        for kind in ("include", "platinclude")
    ):
        if (sys.version_info[:2], sys.platform, platform.machine()) != (
            (3, 12), "linux", "x86_64",
        ):
            raise RuntimeError("Python development headers are missing for this interpreter")
        # Probe-only fallback from the CPython 3.12.14 standalone installation.
        # The archive contains the CPython license and x86-64 Linux headers.
        with tarfile.open(notes / "cpython-3.12-headers.tar.gz") as archive:
            archive.extractall(build_dir, filter="data")
        includes.append(str(build_dir / "python3.12"))

    # Some Triton wheels place launch.h under runtime/ instead of the backend.
    triton = importlib.util.find_spec("triton")
    if triton is not None:
        includes.append(str(Path(triton.origin).parent / "runtime"))
    if os.environ.get("CPATH"):
        includes.append(os.environ["CPATH"])
    return {
        **os.environ,
        "CPATH": os.pathsep.join(includes),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(build_dir),
        "TRITON_DISABLE_LINE_INFO": "0",
        "TRITON_CACHE_DIR": str(notes / ".seed_m11006_triton_cache"),
    }


def launch():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import torch
    from kernel import run

    rows = 11006
    a = torch.zeros((rows, 4096), dtype=torch.float16, device="cuda")
    b = torch.zeros((2048, 4096), dtype=torch.float16, device="cuda")
    c = torch.empty((rows, 2048), dtype=torch.float16, device="cuda")
    torch.cuda.synchronize()
    run(a, b, c)
    torch.cuda.synchronize()
    print(LAUNCH_COMPLETE, flush=True)


def main():
    script = Path(__file__).resolve()
    with TemporaryDirectory(prefix=".seed_memcheck_", dir=script.parent) as build_path:
        result = subprocess.run(
            [
                "compute-sanitizer",
                "--tool",
                "memcheck",
                "--error-exitcode",
                "99",
                sys.executable,
                str(script),
                "--launch",
            ],
            env=compiler_environment(script.parent, Path(build_path)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    lines = result.stdout.splitlines()
    first_fault = next(
        (index for index, line in enumerate(lines) if "=========" in line and "Invalid " in line),
        None,
    )
    if first_fault is not None:
        for line in lines[first_fault:]:
            if line.strip() == "=========" or not line.startswith("========="):
                break
            print(line)
    summaries = [line for line in lines if ERROR_SUMMARY.search(line)]
    for line in summaries:
        print(line)

    found_error = first_fault is not None or any(
        int(ERROR_SUMMARY.search(line).group(1)) for line in summaries
    )
    completed = LAUNCH_COMPLETE in lines and bool(summaries)
    if first_fault is None and (result.returncode or not completed):
        compiler_errors = [line for line in lines if COMPILER_FAILURE.search(line)]
        print("\n".join(compiler_errors or [line for line in lines[-6:] if line not in summaries]))
    if not completed and not found_error:
        raise RuntimeError("Memcheck did not certify a completed seed launch")

    passed = completed and not found_error and result.returncode == 0
    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        main()
