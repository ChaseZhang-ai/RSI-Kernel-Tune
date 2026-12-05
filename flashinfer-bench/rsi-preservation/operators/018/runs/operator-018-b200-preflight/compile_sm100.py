"""Compile launch specializations for the 018 Triton warm start and split-size variants."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import JITFunction

TRITON_POINTER_TYPES = {
    torch.bfloat16: "*bf16",
    torch.float32: "*fp32",
    torch.int32: "*i32",
}


def launch_specializations(module, workloads):
    specializations = {}

    def record_grid(function, _grid):
        def record_launch(*args, **options):
            constexpr_names = {function.arg_names[i] for i in function.constexprs}
            named_arguments = {name: options.pop(name) for name in function.arg_names
                               if name in options}
            call = inspect.signature(function.fn).bind(*args, **named_arguments)
            call.apply_defaults()
            signature = {}
            constants = {}
            for name, argument in call.arguments.items():
                if name in constexpr_names:
                    signature[name] = "constexpr"
                    constants[name] = argument
                elif isinstance(argument, torch.Tensor):
                    signature[name] = TRITON_POINTER_TYPES[argument.dtype]
                elif isinstance(argument, float):
                    signature[name] = "fp32"
                else:
                    raise TypeError(f"Unsupported launch argument {name}: {type(argument)}")

            key = (function.__name__, tuple(signature.items()), tuple(constants.items()),
                   tuple(sorted(options.items())))
            specializations[key] = function, signature, constants, options

        return record_launch

    with patch.object(JITFunction, "__getitem__", record_grid):
        for workload in workloads:
            axis = workload["axes"]
            batch = axis["batch_size"]
            pages = axis["num_pages"]

            def meta(shape, dtype=torch.bfloat16):
                return torch.empty(shape, device="meta", dtype=dtype)

            module.run(
                meta((batch, 16, 512)),
                meta((batch, 16, 64)),
                meta((pages, 1, 512)),
                meta((pages, 1, 64)),
                meta((axis["len_indptr"],), torch.int32),
                meta((axis["num_kv_indices"],), torch.int32),
                workload["inputs"]["sm_scale"]["value"],
                meta((batch, 16, 512)),
                meta((batch, 16), torch.float32),
            )
    return specializations.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    workloads = [json.loads(line) for line in args.workloads.read_text().splitlines() if line]
    spec = importlib.util.spec_from_file_location("mla018", args.source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    compiled = []
    for fn, signature, constants, options in launch_specializations(module, workloads):
        source = ASTSource(fn, signature, constants)
        result = triton.compile(source, target=GPUTarget("cuda", 100, 32), options=options)
        cubin = result.asm["cubin"]
        ptx_target = next(line.strip() for line in result.asm["ptx"].splitlines()
                          if line.lstrip().startswith(".target"))
        if not cubin or not ptx_target.startswith(".target sm_100"):
            raise RuntimeError(f"{fn.__name__} did not produce a CUDA SM100 cubin")
        compiled.append({
            "kernel": fn.__name__,
            "constants": constants,
            "options": options,
            "ptx_target": ptx_target,
            "cubin_bytes": len(cubin),
        })
    print(json.dumps({
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "triton": triton.__version__,
        "workloads": len(workloads),
        "compiled_specializations": compiled,
    }, indent=2))


if __name__ == "__main__":
    main()
