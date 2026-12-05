"""Compile the preserved seed's native and Triton paths for B200 without a GPU."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from cuda.bindings import nvrtc
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def compile_native(seed):
    source = seed._CUDA.encode()
    program = seed._checked(nvrtc.nvrtcCreateProgram(source, b"fused_rmsnorm.cu", 0, [], []))
    flags = [b"--gpu-architecture=sm_100", b"--std=c++17"]
    try:
        status = nvrtc.nvrtcCompileProgram(program, len(flags), flags)[0]
        if int(status):
            log = bytearray(seed._checked(nvrtc.nvrtcGetProgramLogSize(program)))
            seed._checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\x00"))
        size = seed._checked(nvrtc.nvrtcGetCUBINSize(program))
        cubin = bytearray(size)
        seed._checked(nvrtc.nvrtcGetCUBIN(program, cubin))
        kernels = ("quartile_rows", "half_rows", "streaming_rows")
        assert all(name.encode() in cubin for name in kernels)
        return {"nvrtc": seed._checked(nvrtc.nvrtcVersion()), "cubin_bytes": size,
                "kernels": kernels}
    finally:
        seed._checked(nvrtc.nvrtcDestroyProgram(program))


def compile_fallback(seed):
    signature = dict.fromkeys(("H", "R", "W", "O"), "*bf16")
    # Two valid noncontiguous layouts entering run's fallback. A misaligned
    # contiguous pointer enters the same kernel with contiguous strides.
    layouts = {
        "strided": (8192, 2, 8192, 2, 2, 8192, 2),
        "transposed": (1, 170, 1, 170, 2, 4096, 1),
        "unaligned_contiguous": (4096, 1, 4096, 1, 1, 4096, 1),
    }
    sizes = {}
    for name, strides in layouts.items():
        constants = dict(zip(("HS0", "HS1", "RS0", "RS1", "WS", "OS0", "OS1"),
                             strides, strict=True))
        compiled = triton.compile(ASTSource(seed._strided_row, signature, constants),
                                  target=GPUTarget("cuda", 100, 32),
                                  options={"num_warps": 4})
        sizes[name] = len(compiled.asm["cubin"])
    return {"triton": triton.__version__, "cubin_bytes_by_layout": sizes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    path = parser.parse_args().seed
    spec = importlib.util.spec_from_file_location("operator_002_seed", path)
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    result = {
        "arch": "sm100",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "native": compile_native(seed),
        "fallback": compile_fallback(seed),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
