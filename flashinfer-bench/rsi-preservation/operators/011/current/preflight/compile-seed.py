"""Compile the operator 011 seed's real dispatch for SM100 with Triton 3.6.0."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import make_backend
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature


class Tensor:
    dtype = np.dtype("float16")
    device = SimpleNamespace(index=0)

    def __init__(self, rows, columns):
        self.shape = (rows, columns)

    def stride(self):
        return (self.shape[1], 1)

    def data_ptr(self):
        return 256


class CompileOnly:
    def __init__(self, function, target, records):
        self.function = function
        self.target = target
        self.backend = make_backend(target)
        self.bind = create_function_from_signature(function.signature, function.params, self.backend)
        self.records = records

    def __getitem__(self, grid):
        def compile_launch(*args, **kwargs):
            bound, specialization, options = self.bind(*args, **kwargs)
            options, signature, constants, attrs = self.function._pack_args(
                self.backend, kwargs, bound, specialization, options
            )
            source_class = GluonASTSource if self.function.is_gluon() else ASTSource
            source = source_class(self.function, signature, constants, attrs)
            result = triton.compile(source, target=self.target, options=vars(options))
            assert result.asm["cubin"].startswith(b"\x7fELF")
            assert result.metadata.target.arch == self.target.arch
            self.records.append({
                "kernel": self.function.__name__,
                "grid": list(grid),
                "shared_bytes": result.metadata.shared,
                "tmem_columns": result.metadata.tmem_size,
                "cubin_bytes": len(result.asm["cubin"]),
            })

        return compile_launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    spec = spec_from_file_location("op011_seed", args.kernel)
    seed = module_from_spec(spec)
    spec.loader.exec_module(seed)
    gpu_properties = lambda _: {"multiprocessor_count": 148}
    seed.triton = SimpleNamespace(
        next_power_of_2=triton.next_power_of_2,
        cdiv=triton.cdiv,
        runtime=SimpleNamespace(driver=SimpleNamespace(
            active=SimpleNamespace(utils=SimpleNamespace(get_device_properties=gpu_properties)),
        )),
    )
    target = GPUTarget("cuda", 100, 32)
    records = []
    for name in ("_gemv", "_small_mma", "_full_small_mma", "_weight_first", "_persistent"):
        setattr(seed, name, CompileOnly(getattr(seed, name), target, records))
    workloads = [json.loads(line) for line in args.workloads.read_text().splitlines()]
    assert len(workloads) == len({row["uuid"] for row in workloads}) == 43
    for row in workloads:
        m = row["axes"]["M"]
        before = len(records)
        seed.run(Tensor(m, 4096), Tensor(28672, 4096), Tensor(m, 28672))
        assert len(records) == before + 1, f"M={m} should select one launch"
        records[-1]["m"] = m
    print(json.dumps({"arch": "sm100", "triton": triton.__version__, "dispatches": records}, indent=2))


if __name__ == "__main__":
    main()
