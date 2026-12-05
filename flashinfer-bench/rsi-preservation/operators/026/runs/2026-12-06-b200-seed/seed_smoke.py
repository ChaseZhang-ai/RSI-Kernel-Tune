"""Launch the exact seed once per card workload without comparing outputs."""

import hashlib
import os
import random
import re
import subprocess
import sys
import sysconfig
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT))

from kernel import run
from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views


_check_call = subprocess.check_call


@lru_cache(maxsize=1)
def python_include_dirs():
    """Find headers when the active interpreter's configured prefix was relocated."""
    major, minor = sys.version_info[:2]
    name = f"python{major}.{minor}{sys.abiflags}"
    candidates = [Path(sysconfig.get_path(key)) for key in ("include", "platinclude")]
    prefixes = [Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix),
                Path(sys.executable).resolve().parent.parent, Path("/usr"), Path("/usr/local"),
                Path.home() / ".local", Path("/opt/sol")]
    for variable in ("CONDA_PREFIX", "VIRTUAL_ENV", "UV_PYTHON_INSTALL_DIR"):
        if value := os.getenv(variable):
            prefixes.append(Path(value))
    uv_root = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "uv/python"
    prefixes.extend(uv_root.glob(f"cpython-{major}.{minor}*"))
    prefixes.extend(Path("/opt").glob("*"))
    prefixes.extend(Path("/opt/sol").glob("*"))
    candidates.extend(prefix / "include" / name for prefix in prefixes)
    for directory in os.getenv("CPATH", "").split(os.pathsep):
        if directory:
            candidates.append(Path(directory))

    for directory in dict.fromkeys(path.resolve() for path in candidates):
        patchlevel = directory / "patchlevel.h"
        if (directory / "Python.h").is_file() and patchlevel.is_file():
            versions = dict(re.findall(r"^#define\s+PY_(MAJOR|MINOR)_VERSION\s+(\d+)",
                                       patchlevel.read_text(), re.MULTILINE))
            if versions == {"MAJOR": str(major), "MINOR": str(minor)}:
                return (directory,)
    return ()


def check_launcher_build(command, *args, **kwargs):
    if not any(Path(arg).name in {"__triton_launcher.c", "cuda_utils.c"} for arg in command):
        return _check_call(command, *args, **kwargs)

    triton_dir = Path(triton.__file__).resolve().parent
    # Some images package the launcher header under runtime and only ship
    # the versioned CUDA driver soname. Keep the fixes process-local.
    command = list(command)
    includes = python_include_dirs()
    command.extend(f"-I{directory}" for directory in includes)
    for directory in (triton_dir / "runtime", triton_dir / "backends" / "nvidia"):
        if (directory / "launch.h").is_file():
            command.append(f"-I{directory}")
    library_dirs = [Path(arg[2:]) for arg in command if arg.startswith("-L")]
    if "-lcuda" in command and any((p / "libcuda.so.1").is_file() for p in library_dirs):
        command[command.index("-lcuda")] = "-l:libcuda.so.1"

    result = subprocess.run(command, *args, **kwargs, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        # Keep GCC's actual error at the end of the probe log.
        raise SystemExit(
            f"Triton launcher build failed with {sys.executable} (Python {sys.version.split()[0]}), "
            f"configured include={sysconfig.get_path('include')}, discovered includes={includes}:\n"
            f"{result.stderr.rstrip()}"
        )
    return 0


def main():
    seed_hash = hashlib.sha256((ROOT / "kernel.py").read_bytes()).hexdigest()
    if seed_hash != "af64ac654c0a531ce5c063159c40061e61f335edfdc5e6747c17f648bd21b27d":
        raise RuntimeError(f"Unexpected seed hash {seed_hash}")

    torch.manual_seed(SOL_SEED)
    random.seed(SOL_SEED)
    workloads = workload_views(load_problem())
    batches = tuple(view["workload"]["axes"]["batch_size"] for view in workloads)
    if batches != (7, 1, 32, 18, 539, 14521, 11949, 64):
        raise RuntimeError(f"Unexpected card workloads {batches}")

    for view, batch in zip(workloads, batches):
        hidden_states, weight = gen_inputs(view, "cuda")
        (output,) = allocate_outputs(view, "cuda")
        torch.cuda.synchronize()
        if batch == 7:
            tensors = {"hidden_states": hidden_states, "weight": weight, "output": output}
            for name, tensor in tensors.items():
                print(
                    f"batch={batch} {name} shape={tuple(tensor.shape)} "
                    f"stride={tensor.stride()} dtype={tensor.dtype} "
                    f"address_mod_256={tensor.data_ptr() % 256}",
                    flush=True,
                )
        print(f"Launching seed at batch={batch}", flush=True)
        run(hidden_states, weight, output)
        torch.cuda.synchronize()
        print(f"Launch completed at batch={batch}", flush=True)
        del hidden_states, weight, output


if __name__ == "__main__":
    with patch.object(subprocess, "check_call", check_launcher_build):
        main()
    print("PROBE PASS max_diff=n/a", flush=True)
