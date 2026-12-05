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
        "SEED_MEMCHECK_BUILD_DIR": str(build_dir),
        "TRITON_DISABLE_LINE_INFO": "0",
        "TRITON_CACHE_DIR": str(notes / ".seed_m11006_triton_cache"),
    }


def load_seed(build_dir):
    from triton.experimental.gluon.language.nvidia import blackwell

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    if not hasattr(blackwell.TensorMemoryLayout, "__dataclass_fields__"):
        raise RuntimeError("Unrecognized Triton tensor-memory layout")
    if "unpacked" not in blackwell.TensorMemoryLayout.__dataclass_fields__:
        import kernel

        return kernel

    # Translate the Triton 3.6+ APIs to 3.5 in a probe-only copy of the seed.
    source = (root / "kernel.py").read_text()
    source = source.replace(
        'gl.constexpr(hasattr(blackwell, "get_tmem_reg_layout"))', "gl.constexpr(True)",
    )
    source = source.replace(
        "EPILOGUE: gl.constexpr, REGISTER_LAYOUT: gl.constexpr):\n    a_ring",
        "EPILOGUE: gl.constexpr, REGISTER_LAYOUT: gl.constexpr, TMEM_LAYOUT: gl.constexpr):\n    a_ring",
    )
    source = source.replace(
        "    layout: gl.constexpr = TensorMemoryLayout([TM, TN], col_stride=1)\n"
        "    acc = allocate_tensor_memory(gl.float32, [ACC_STAGES, TM, TN], layout)",
        "    acc = allocate_tensor_memory(gl.float32, [ACC_STAGES, TM, TN], TMEM_LAYOUT)",
    )
    begin = source.index("    gl.warp_specialize([")
    end = source.index("\n\n\ndef _desc", begin)
    source = source[:begin] + """    gl.warp_specialize(
        (c, acc, acc_free, acc_ready, TM, TN, GROUP, ACC_STAGES, EPILOGUE, REGISTER_LAYOUT),
        _write_tiles,
        (a, b, a_ring, b_ring, load_free, load_ready, acc, acc_free, acc_ready,
         TM, TN, TK, STAGES, GROUP, ACC_STAGES),
        (_legacy_read_tiles, _legacy_multiply_tiles),
        [1, 1],
        [24, 32],
    )


@gluon.jit
def _legacy_read_tiles(a, b, a_ring, b_ring, load_free, load_ready, acc, acc_free, acc_ready,
                       TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                       STAGES: gl.constexpr, GROUP: gl.constexpr, ACC_STAGES: gl.constexpr):
    _read_tiles(a, b, a_ring, b_ring, load_free, load_ready, TM, TN, TK, STAGES, GROUP)


@gluon.jit
def _legacy_multiply_tiles(a, b, a_ring, b_ring, load_free, load_ready, acc, acc_free, acc_ready,
                           TM: gl.constexpr, TN: gl.constexpr, TK: gl.constexpr,
                           STAGES: gl.constexpr, GROUP: gl.constexpr, ACC_STAGES: gl.constexpr):
    _multiply_tiles(a.shape[0], a_ring, b_ring, load_free, load_ready,
                    acc, acc_free, acc_ready, TM, TN, TK, STAGES, GROUP, ACC_STAGES)""" + source[end:]
    begin = source.index("    register_layout = None")
    end = source.index("    _matmul[", begin)
    source = source[:begin] + """    tmem_layout = TensorMemoryLayout((tm, tn), unpacked=True)
    register_layout = blackwell.get_tmem_32x32b_reg_layout(tm, part, [tm, part], _TMA_WARPS)
""" + source[end:]
    source = source.replace(
        "part, register_layout, num_warps=_TMA_WARPS",
        "part, register_layout, tmem_layout, num_warps=_TMA_WARPS",
    )

    seed_path = build_dir / "legacy_seed.py"
    seed_path.write_text(source)
    spec = importlib.util.spec_from_file_location("legacy_seed", seed_path)
    seed = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = seed
    spec.loader.exec_module(seed)
    return seed


def launch():
    import torch

    seed = load_seed(Path(os.environ["SEED_MEMCHECK_BUILD_DIR"]))
    rows = 11006
    a = torch.empty((rows, 4096), dtype=torch.float16, device="cuda")
    b = torch.empty((2048, 4096), dtype=torch.float16, device="cuda")
    c = torch.empty((rows, 2048), dtype=torch.float16, device="cuda")
    seed.run(a, b, c)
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
        print("PROBE FAIL max_diff=n/a", flush=True)
        raise RuntimeError("Memcheck did not certify a completed seed launch")

    passed = completed and not found_error and result.returncode == 0
    verdict = "PASS" if passed else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a")


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch()
    else:
        main()
