"""Compile the operator's seed or weight cache-policy experiment without a GPU."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


SPECIALIZATIONS = (
    ("_small", 512, 16),
    ("_small", 1024, 16),
    ("_small", 1792, 16),
    ("_small", 3584, 16),
    ("_medium", None, 8),
    ("_large", None, 4),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--extra-small-span", type=int, action="append", default=[])
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("operator_026", args.source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    configurations = []
    extra = tuple(("_small", span, 16) for span in args.extra_small_span)
    for name, span, warps in (*SPECIALIZATIONS, *extra):
        signature = dict.fromkeys(("X", "W", "Y"), "*bf16")
        constants = {}
        if span is not None:
            signature["SPAN"] = "constexpr"
            constants["SPAN"] = span
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
        source = ASTSource(getattr(module, name), signature, constants, attrs=attrs)
        binary = triton.compile(source, target=GPUTarget("cuda", 100, 32),
                                options={"num_warps": warps})
        ptx = binary.asm["ptx"]
        target = re.search(r"\.target\s+(\S+)", ptx).group(1)
        if target != "sm_100a" or not binary.asm["cubin"]:
            raise RuntimeError(f"{name} span={span}: no SM100a cubin returned")
        configurations.append({
            "kernel": name,
            "span": span,
            "warps": warps,
            "ptx_target": target,
            "shared_bytes": binary.metadata.shared,
            "l1_evict_last_qualifiers": ptx.count("L1::evict_last"),
            "l2_evict_last_qualifiers": ptx.count("L2::evict_last"),
        })
    print(json.dumps({
        "triton": triton.__version__,
        "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
        "verification_scope": "offline compilation and PTX inspection",
        "configurations": configurations,
    }, indent=2))


if __name__ == "__main__":
    main()
