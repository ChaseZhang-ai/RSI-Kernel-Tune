"""Check the 018 PDL experiment's dispatch and SM100 launch synchronization."""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "operator-018-b200-preflight"))
from compile_sm100 import launch_specializations


def compile_routes(module, workloads, enable_pdl):
    with patch.object(module, "_pdl_enabled", return_value=enable_pdl):
        launches = list(launch_specializations(module, workloads))
    results = []
    for fn, signature, constants, options in launches:
        pdl = bool(options.get("launch_pdl"))
        split = fn.__name__ == "_merge" or constants.get("CHUNK", 0) > 0
        if pdl != (split and enable_pdl) or pdl != constants.get("PDL", False):
            raise RuntimeError(f"Unexpected PDL dispatch for {fn.__name__}, {constants}")
        program = triton.compile(
            ASTSource(fn, signature, constants),
            target=GPUTarget("cuda", 100, 32),
            options=options,
        )
        controls = set(re.findall(r"griddepcontrol\.\w+", program.asm["ptx"]))
        expected = {"griddepcontrol.wait"} if pdl else set()
        if pdl and fn.__name__ == "_decode":
            expected.add("griddepcontrol.launch_dependents")
        if controls != expected or not program.asm["cubin"]:
            raise RuntimeError(f"Unexpected SM100 output for {fn.__name__}: {controls}")
        results.append({
            "kernel": fn.__name__,
            "constants": constants,
            "options": options,
            "instructions": sorted(controls),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()
    workloads = [json.loads(line) for line in args.workloads.read_text().splitlines() if line]
    spec = importlib.util.spec_from_file_location("mla018_pdl", args.source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module._HAS_PDL_API, "No compile coverage of PDL without the PDL API"
    with patch.dict("os.environ", {"RSI_D02_PDL": "0"}):
        assert not module._pdl_enabled(torch.device("cuda"))
    with patch.dict("os.environ", {"RSI_D02_PDL": "1"}):
        assert not module._pdl_enabled(torch.device("cpu"))
        with patch.object(module, "_HAS_PDL_API", False):
            assert not module._pdl_enabled(torch.device("cuda"))
    print(json.dumps({
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "triton": triton.__version__,
        "workloads": len(workloads),
        "serial": compile_routes(module, workloads, enable_pdl=False),
        "pdl": compile_routes(module, workloads, enable_pdl=True),
    }, indent=2))


if __name__ == "__main__":
    main()
