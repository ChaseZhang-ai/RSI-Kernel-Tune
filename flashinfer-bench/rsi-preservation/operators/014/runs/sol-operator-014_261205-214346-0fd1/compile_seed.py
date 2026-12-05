"""Cross-compile every launch specialization selected by the seed on the task card."""
import argparse
import importlib.util
import json
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction


class TensorSpec:
    def __init__(self, triton_type, shape):
        self.triton_type = triton_type
        self.shape = shape

    def numel(self):
        return self.shape[0]


class CaptureLaunch:
    def __init__(self, function):
        self.function = function
        self.calls = []

    def __getitem__(self, grid):
        def capture(*args, **options):
            self.calls.append((args, options))
        return capture


def compile_seed(kernel_path, workload_path):
    spec = importlib.util.spec_from_file_location("operator_014_seed", kernel_path)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    functions = {
        name: CaptureLaunch(value)
        for name, value in vars(kernel).items()
        if isinstance(value, JITFunction)
    }
    for name, capture in functions.items():
        setattr(kernel, name, capture)

    workloads = [json.loads(line) for line in workload_path.read_text().splitlines()]
    for workload in workloads:
        axes = workload["axes"]
        q = TensorSpec("*bf16", (axes["total_q"], 32, 128))
        kv = TensorSpec("*bf16", (axes["num_pages"], 1, 4, 128))
        indptr = TensorSpec("*i32", (axes["len_indptr"],))
        indices = TensorSpec("*i32", (axes["num_kv_indices"],))
        lse = TensorSpec("*fp32", (axes["total_q"], 32))
        kernel.run(q, kv, kv, indptr, indptr, indices, 128**-0.5, q, lse)

    for name, capture in functions.items():
        setattr(kernel, name, capture.function)
    total = 0
    for name, capture in functions.items():
        specializations = set()
        max_shared_bytes = 0
        for args, options in capture.calls:
            fn = capture.function
            signature = {}
            constants = {}
            for idx, (arg_name, arg) in enumerate(zip(fn.arg_names, args, strict=True)):
                if idx in fn.constexprs:
                    signature[arg_name] = "constexpr"
                    constants[arg_name] = arg
                elif isinstance(arg, TensorSpec):
                    signature[arg_name] = arg.triton_type
                else:
                    signature[arg_name] = "fp32" if isinstance(arg, float) else "i32"
            key = (tuple(signature.items()), tuple(constants.items()), tuple(sorted(options.items())))
            if key in specializations:
                continue
            source = ASTSource(fn, signature, constants)
            compiled = triton.compile(source, target=GPUTarget("cuda", 100, 32), options=options)
            assert compiled.asm["cubin"], name
            assert ".target sm_100a" in compiled.asm["ptx"], name
            max_shared_bytes = max(max_shared_bytes, compiled.metadata.shared)
            specializations.add(key)
        if capture.calls:
            print(
                f"{name}: {len(capture.calls)} workloads, {len(specializations)} compiled "
                f"specializations, {max_shared_bytes} max shared bytes"
            )
            total += len(specializations)

    assert sum(len(capture.calls) for capture in functions.values()) == len(workloads)
    print(f"{len(workloads)} workloads, {total} SM100 specializations, Triton {triton.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    compile_seed(args.kernel, args.workloads)
