"""Cross-compile the archived operator 010 launch paths using CPU metadata tensors."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, make_backend
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.jit import create_function_from_signature


def compile_launch(jit, source_type, args, options):
    target = GPUTarget("cuda", 100, 32)
    backend = make_backend(target)
    bind = create_function_from_signature(jit.signature, jit.params, backend)
    bound, specialization, kwargs = bind(*args, **options)
    opts, signature, constants, attrs = jit._pack_args(
        backend, kwargs, bound, specialization, None
    )
    source = source_type(jit, signature, constants, attrs)
    compiled = triton.compile(source, target=target, options=vars(opts))
    metadata = compiled.metadata
    bounds = {
        "shared_bytes": metadata.shared,
        "tmem_columns": getattr(metadata, "tmem_size", 0),
        "warps": metadata.num_warps,
    }
    assert "cubin" in compiled.asm, "SM100 cubin missing"
    assert bounds["shared_bytes"] <= 227 * 1024, bounds
    assert bounds["tmem_columns"] <= 512, bounds
    assert bounds["warps"] * 32 <= 1024, bounds
    return bounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("operator_010", args.kernel)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    workloads = [json.loads(row) for row in args.workloads.read_text().splitlines()]
    assert len(workloads) == 43 and len({row["uuid"] for row in workloads}) == 43
    print(json.dumps({"kernel_sha256": hashlib.sha256(args.kernel.read_bytes()).hexdigest(),
                      "triton": triton.__version__, "target": "sm100"}), flush=True)

    for workload in workloads:
        m = workload["axes"]["M"]
        a = torch.empty((m, 4096), dtype=torch.float16, device="meta")
        b = torch.empty((6144, 4096), dtype=torch.float16, device="meta")
        c = torch.empty((m, 6144), dtype=torch.float16, device="meta")
        if m == 1:
            tn, warps = kernel._ROW_CONFIG
            entry = kernel._gemv
            result = compile_launch(entry, ASTSource, (a, b, c, tn), {"num_warps": warps})
        else:
            tm, tn, tk, stages, swap, acc_stages, warps = kernel._persistent_config(m)
            workers = min(triton.cdiv(m, tm) * (6144 // tn), 148)
            entry = kernel._matmul
            launch = (kernel._desc(a, tm, tk), kernel._desc(b, tn, tk),
                      kernel._desc(c, tm, tn), tm, tn, tk, stages, workers, swap, acc_stages)
            result = compile_launch(entry, GluonASTSource, launch, {"num_warps": warps})
        print(json.dumps({"uuid": workload["uuid"], "m": m, "entry": entry.__name__,
                          **result}), flush=True)

    a = torch.empty_strided((15, 4096), (4097, 1), dtype=torch.float16, device="meta")
    b = torch.empty_strided((6144, 4096), (4097, 1), dtype=torch.float16, device="meta")
    c = torch.empty_strided((15, 6144), (6145, 1), dtype=torch.float16, device="meta")
    tm, tn, tk, warps, stages = kernel._STRIDED_CONFIG
    result = compile_launch(
        kernel._strided_gemm, ASTSource,
        (a, b, c, 15, *a.stride(), *b.stride(), *c.stride(), tm, tn, tk),
        {"num_warps": warps, "num_stages": stages},
    )
    print(json.dumps({"entry": "_strided_gemm", "case": "padded row strides", **result}))


if __name__ == "__main__":
    main()
