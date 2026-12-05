"""Compile concrete Triton launches selected by the operator 015 host dispatch."""

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.tools.tensor_descriptor import TensorDescriptor


DTYPES = {
    "bfloat16": (torch.bfloat16, "bf16"),
    "float32": (torch.float32, "fp32"),
    "int32": (torch.int32, "i32"),
}
TYPE_NAMES = {dtype: name for dtype, name in DTYPES.values()}


def compile_launches(source, card):
    spec = importlib.util.spec_from_file_location("operator_015", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(multi_processor_count=148)),
        empty=torch.empty,
        float32=torch.float32,
    )
    launches = {}
    workload = None

    class Capture:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def call(*args, **options):
                signature = {}
                constants = {}
                for param, arg in zip(self.fn.params, args, strict=True):
                    if param.is_constexpr or arg is None:
                        signature[param.name] = "constexpr"
                        constants[param.name] = arg
                    elif isinstance(arg, TensorDescriptor):
                        bounds = ",".join(map(str, arg.block_shape))
                        signature[param.name] = f"tensordesc<{TYPE_NAMES[arg.base.dtype]}[{bounds}]>"
                    elif isinstance(arg, torch.Tensor):
                        signature[param.name] = f"*{TYPE_NAMES[arg.dtype]}"
                    else:
                        signature[param.name] = "fp32" if isinstance(arg, float) else "i32"
                key = (self.fn.__name__, tuple(signature.items()), tuple(constants.items()), tuple(options.items()))
                if key not in launches:
                    launches[key] = (self.fn, signature, constants, options, [])
                launches[key][-1].append(workload)
            return call

    for name in ("_fused", "_long", "_join"):
        setattr(module, name, Capture(getattr(module, name)))

    problem = json.loads(card.read_text())
    definition = problem["definition"]
    fixed_axes = {name: axis["value"] for name, axis in definition["axes"].items() if axis["type"] == "const"}
    for group in problem["group"]:
        workload = group["name"]
        row = group["workload"]
        axes = fixed_axes | row["axes"]
        args = []
        for name, tensor in (definition["inputs"] | definition["outputs"]).items():
            if tensor["shape"] is None:
                args.append(row["inputs"][name]["value"])
            else:
                shape = [axes[dim] if isinstance(dim, str) else dim for dim in tensor["shape"]]
                args.append(torch.empty(shape, device="meta", dtype=DTYPES[tensor["dtype"]][0]))
        module.run(*args)

    reports = []
    for fn, signature, constants, options, workloads in launches.values():
        src = ASTSource(fn, signature, constexprs=constants)
        try:
            compiled = triton.compile(src, target=GPUTarget("cuda", 100, 32), options=options)
            report = {"ok": True, "bytes": len(compiled.asm["cubin"]), "shared_bytes": compiled.metadata.shared}
        except Exception as exc:
            report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        reports.append(dict(report, kernel=fn.__name__, workloads=workloads, constants=constants))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("card", type=Path)
    args = parser.parse_args()
    reports = compile_launches(args.source, args.card)
    print(json.dumps({"triton": triton.__version__, "compiled": dict(Counter(r["kernel"] for r in reports if r["ok"])),
                      "specializations": reports}, indent=2))
    return int(not all(r["ok"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
