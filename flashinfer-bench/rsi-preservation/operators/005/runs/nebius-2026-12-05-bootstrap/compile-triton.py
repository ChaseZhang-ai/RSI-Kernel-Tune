"""Compile operator 005's warm-start Triton dispatches without a GPU."""

import argparse
import ast
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


def compile_kernel(kernel, args, stages):
    signature = {name: value if isinstance(value, str) else "constexpr"
                 for name, value in args.items()}
    constexprs = {name: value for name, value in args.items() if not isinstance(value, str)}
    compiled = triton.compile(
        ASTSource(kernel, signature, constexprs=constexprs),
        target=GPUTarget("cuda", 100, 32),
        options={"num_warps": 4, "num_stages": stages},
    )
    print(kernel.__name__, constexprs, compiled.metadata.shared, "shared bytes",
          len(compiled.asm["cubin"]), "cubin bytes", flush=True)


def descriptor(rows, cols):
    return f"tensordesc<fp16[{rows},{cols}]>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    args = parser.parse_args()
    source = args.kernel.read_text()
    names = {"_strided_gemm", "_tma_gemm"}
    functions = [ast.get_source_segment(source, node) for node in ast.parse(source).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]

    # Load only the JIT functions so compiling requires neither NVRTC nor a CUDA device.
    with TemporaryDirectory(prefix="operator-005-triton-") as directory:
        module_path = Path(directory) / "kernels.py"
        module_path.write_text("import triton\nimport triton.language as tl\n\n" +
                               "\n\n".join("@triton.jit\n" + fn for fn in functions) + "\n")
        spec = importlib.util.spec_from_file_location("operator_005_offline", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        print("Triton", triton.__version__, flush=True)
        compile_kernel(module._strided_gemm, {
            **dict.fromkeys(("A", "B", "C"), "*fp16"),
            **dict.fromkeys(("M", "AM", "AK", "BM", "BK", "CM", "CN"), "i32"),
        }, 3)

        # M=901 uses 116 ordinary tiles. The two large cases use 94 and 111 persistent workers.
        for tm, tn, tk, workers, swap, store in (
            (32, 64, 128, 116, True, True),
            (128, 256, 64, 94, False, False),
            (128, 256, 64, 111, False, False),
        ):
            compile_kernel(module._tma_gemm, {
                "a": descriptor(tm, tk), "b": descriptor(tn, tk),
                "c": descriptor(tm, tn) if store else None, "C": "*fp16", "M": "i32",
                "TM": tm, "TN": tn, "TK": tk, "WORKERS": workers,
                "SWAP": swap, "TMA_STORE": store,
            }, 4)


if __name__ == "__main__":
    main()
