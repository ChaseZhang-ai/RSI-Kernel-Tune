"""Cross-compile Gluon configurations from the preserved warmstart."""

import argparse
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource


def descriptor_type(rows, columns):
    layout = gl.NVMMASharedLayout.get_default_for([rows, columns], gl.float16)
    return f"tensordesc<fp16[{rows},{columns}],{layout!r}>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--config", type=int, nargs=3, metavar=("BM", "BK", "STAGES"),
                        action="append", help="Repeat for each preset to compile")
    args = parser.parse_args()
    path = args.source.resolve()
    spec = importlib.util.spec_from_file_location("operator_004_warmstart", path)
    warmstart = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = warmstart
    # The host launchers use PyTorch. Compiling _staged does not invoke them.
    sys.modules.setdefault("torch", ModuleType("torch"))
    spec.loader.exec_module(warmstart)

    for bm, bk, stages in args.config or [(64, 128, 4), (128, 64, 6)]:
        signature = {
            "a": descriptor_type(bm, bk),
            "b": descriptor_type(128, bk),
            "c": "*fp16",
            "M": "i32",
            "STAGES": "constexpr",
        }
        source = GluonASTSource(warmstart._staged, signature, {"STAGES": stages})
        compiled = triton.compile(
            source, target=GPUTarget("cuda", 100, 32), options={"num_warps": 4}
        )
        cubin = compiled.asm["cubin"]
        assert cubin, "Expected a CUDA binary"
        print(f"Triton {triton.__version__} CC 10.0, BM={bm}, BK={bk}, "
              f"stages={stages}: {len(cubin)} bytes, {compiled.metadata.shared} B shared")


if __name__ == "__main__":
    main()
