"""Cross-compile both preserved seed paths without loading or launching a kernel."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from cuda.bindings import nvrtc
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile


def checked(result):
    code, *values = result
    if int(code):
        raise RuntimeError(f"NVRTC error {code}")
    return values[0] if values else None


def main():
    spec = spec_from_file_location("rsi001_seed", Path(__file__).with_name("kernel.py"))
    seed = module_from_spec(spec)
    sys.modules[spec.name] = seed
    spec.loader.exec_module(seed)

    program = checked(nvrtc.nvrtcCreateProgram(seed._CUDA.encode(), b"fused_rmsnorm.cu", 0, [], []))
    try:
        flags = [b"--gpu-architecture=sm_100", b"--std=c++17"]
        result = nvrtc.nvrtcCompileProgram(program, len(flags), flags)
        if int(result[0]):
            log = bytearray(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode(errors="replace").rstrip("\0"))
        print(f"NVRTC SM100 cubin: {checked(nvrtc.nvrtcGetCUBINSize(program))} bytes")
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))

    fallback = seed._unaligned_row
    source = ASTSource(fallback, dict.fromkeys(fallback.arg_names, "*bf16"), constexprs={})
    compiled = compile(source, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4})
    print(f"Triton SM100 cubin: {len(compiled.asm['cubin'])} bytes")


if __name__ == "__main__":
    main()
