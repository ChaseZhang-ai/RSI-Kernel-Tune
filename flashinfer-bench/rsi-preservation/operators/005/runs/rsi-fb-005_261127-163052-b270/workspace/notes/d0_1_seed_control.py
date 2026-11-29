"""Attribute the seed's priority and peer cases to completed CUDA launches."""

import hashlib
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import leaderboard as card


SEED_SHA = "7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51"
PRIORITY = ("wl7", "wl4", "wl10", "wl3")
PEERS = ("wl6", "wl5", "wl11", "wl12", "wl13", "wl14", "wl15", "wl16")


def main():
    source = ROOT / "kernel.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SEED_SHA:
        raise RuntimeError("kernel.py does not match the official control")
    problem = card.load_problem()
    run = card.load_entry(source, problem["entry"])
    views = {view["_wl_name"]: view for view in card.workload_views(problem)}
    device = torch.device("cuda", torch.cuda.current_device())
    card._apply_b200_memory_cap()
    max_abs = 0.0
    passed = True
    for name in (*PRIORITY, *PEERS):
        view = views[name]
        m = view["workload"]["axes"]["M"]
        expected = "_tma_gemm" if name == "wl3" else "gemm_cluster"
        inputs = card.gen_inputs(view, device)
        outputs = card.allocate_outputs(view, device)
        torch.cuda.synchronize(device)
        print(f"FACT {name} M={m} dispatch={expected} launch=begin", flush=True)
        events = card._profile(lambda: run(*inputs, *outputs))
        kernels = [kernel for kernel, _, _ in events]
        route_ok = len(kernels) == 1 and expected in kernels[0]
        print(f"FACT {name} synchronized route_ok={route_ok} kernels={kernels}", flush=True)

        verdict, _ = card.sol_correctness(view, run, problem["dps"], device)
        if verdict["status"] == "RUNTIME_ERROR":
            raise RuntimeError(f"{name}: {verdict['error']}")
        print(f"FACT {name} judge={verdict['status']} max_abs={verdict['max_abs']} "
              f"matched_ratio={verdict['matched_ratio']}", flush=True)
        errors = [check["max_abs"] for check in verdict["checks"]]
        max_abs = max([max_abs, *errors]) if all(map(math.isfinite, errors)) else math.nan
        passed = passed and route_ok and verdict["pass"]

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_abs}")


if __name__ == "__main__":
    main()
