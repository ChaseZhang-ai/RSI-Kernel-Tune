"""Compile each distinct contiguous official seed launch without executing on a GPU."""

import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch

from rsi_kernel_tune.triton_check import check_file


class LaunchCapture:
    def __init__(self, kernel, launches):
        self.kernel = kernel
        self.launches = launches

    def __getitem__(self, grid):
        def capture(*args, num_warps, num_stages):
            assert all(dimension > 0 for dimension in grid)
            signature = {}
            constants = {}
            for name, value in zip(self.kernel.arg_names, args, strict=True):
                if isinstance(value, torch.Tensor):
                    signature[name] = {
                        torch.float16: "*fp16",
                        torch.float32: "*fp32",
                    }[value.dtype]
                elif name == "M":
                    signature[name] = "i32"
                else:
                    signature[name] = "constexpr"
                    constants[name] = value
            self.launches.append((self.kernel.__name__, signature, constants,
                                  num_warps, num_stages))

        return capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("workloads", type=Path)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("seed", args.kernel)
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)
    launches = []
    workloads = [json.loads(line) for line in args.workloads.read_text().splitlines()]
    specializations = {}
    with patch.multiple(
        seed,
        _gemm=LaunchCapture(seed._gemm, launches),
        _gemv=LaunchCapture(seed._gemv, launches),
        _sum_partials=LaunchCapture(seed._sum_partials, launches),
    ):
        for workload in workloads:
            m = workload["axes"]["M"]
            a = torch.empty((m, 14336), device="meta", dtype=torch.float16)
            b = torch.empty((4096, 14336), device="meta", dtype=torch.float16)
            c = torch.empty((m, 4096), device="meta", dtype=torch.float16)
            launches.clear()
            seed.run(a, b, c)
            assert launches, m
            for launch in launches:
                key = json.dumps(launch, sort_keys=True)
                specializations.setdefault(key, []).append(m)

    results = []
    for key, sizes in specializations.items():
        kernel, signature, constants, warps, stages = json.loads(key)
        report = check_file(args.kernel, target="sm_100a", kernel=kernel,
                            signature=signature, constexprs=constants,
                            num_warps=warps, num_stages=stages)
        check = next((result for result in report.kernels if result.name == kernel), None)
        results.append({
            "kernel": kernel,
            "m": sizes,
            "signature": signature,
            "constants": constants,
            "num_warps": warps,
            "num_stages": stages,
            "status": check.status if check else "unavailable",
            "detail": check.detail if check else report.error,
        })

    print(json.dumps({"workloads": len(workloads), "specializations": results}, indent=2))
    return 0 if results and all(item["status"] == "ok" for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
