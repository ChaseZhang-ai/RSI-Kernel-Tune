"""Cross-compile the 012 seed's launch configurations without allocating CUDA tensors."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


class Tensor:
    def __init__(self, pointer_type, shape=()):
        self.pointer_type = pointer_type
        self.shape = shape
        self.device = "cuda:0"

    def numel(self):
        return self.shape[0]


class Capture:
    def __init__(self, fn, launches):
        self.fn = fn
        self.launches = launches

    def __getitem__(self, grid):
        def record(*args, **options):
            signature, constants = {}, {}
            for i, (name, value) in enumerate(zip(self.fn.arg_names, args, strict=True)):
                if i in self.fn.constexprs:
                    signature[name] = "constexpr"
                    constants[name] = value
                elif isinstance(value, Tensor):
                    signature[name] = value.pointer_type
                else:
                    signature[name] = {float: "fp32", int: "i32"}[type(value)]
            key = (self.fn.__name__, tuple(constants.items()), tuple(options.items()))
            self.launches[key] = (self.fn, signature, constants, options)

        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    workloads = [json.loads(line) for line in args.workloads.read_text().splitlines()]
    spec = importlib.util.spec_from_file_location("operator_012_seed", args.seed)
    seed = importlib.util.module_from_spec(spec)
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda device: SimpleNamespace(multi_processor_count=148)),
        empty=lambda shape, **kwargs: Tensor("*fp32", shape),
        float32="float32",
    )
    launches = {}
    with patch.dict("sys.modules", {"torch": fake_torch}):
        spec.loader.exec_module(seed)
    for name in ("_short", "_single_row", "_split", "_merge"):
        setattr(seed, name, Capture(getattr(seed, name), launches))
    with patch.dict("os.environ"):
        os.environ.pop("FK_TARGET_SMS", None)
        for workload in workloads:
            axes = workload["axes"]
            seed.run(
                Tensor("*bf16", (axes["batch_size"],)), Tensor("*bf16"), Tensor("*bf16"),
                Tensor("*i32"), Tensor("*i32", (axes["num_kv_indices"],)),
                workload["inputs"]["sm_scale"]["value"], Tensor("*bf16"), Tensor("*fp32"),
            )
    results = []
    for fn, signature, constants, options in launches.values():
        compiled = triton.compile(ASTSource(fn, signature, constants),
                                  target=GPUTarget("cuda", 100, 32), options=options)
        results.append({"kernel": fn.__name__, "constexpr": constants, "options": options,
                        "shared_bytes": compiled.metadata.shared,
                        "cubin_bytes": len(compiled.asm["cubin"])})
    print(json.dumps({"triton": triton.__version__, "target": "sm100", "workloads": len(workloads),
                      "configurations": results}, indent=2))


if __name__ == "__main__":
    main()
