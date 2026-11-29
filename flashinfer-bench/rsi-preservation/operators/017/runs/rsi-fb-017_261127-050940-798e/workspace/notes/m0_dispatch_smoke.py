"""Observe GPU launch activity from the inherited destination-passing dispatch."""

import random

import torch
import triton

from eval.leaderboard import SOL_SEED, _profile, allocate_outputs, gen_inputs
from eval.leaderboard import load_problem, workload_views
from kernel import run


CASES = {
    "wl0": "_simt_short",
    "wl1": "_single",
    "wl3": "_short",
    "wl4": "_gluon_long",
    "wl16": "_ragged",
    "wl6": "_simt_short",
    "wl10": "_short",
    "wl13": "_single",
}


def main():
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    target = triton.runtime.driver.active.get_current_target()
    print(f"GPU={props.name} capability={props.major}.{props.minor} "
          f"SMs={props.multi_processor_count} Triton={triton.__version__} target={target}",
          flush=True)
    workloads = {view["_wl_name"]: view for view in workload_views(load_problem())}
    passed = True
    for name, expected in CASES.items():
        torch.manual_seed(SOL_SEED)
        random.seed(SOL_SEED)
        workload = workloads[name]
        inputs = gen_inputs(workload, device)
        outputs = allocate_outputs(workload, device)
        print(f"{name} warmup expected={expected} "
              f"q={tuple(inputs[0].shape)} k={tuple(inputs[1].shape)} "
              f"indptr={inputs[3].numel()}", flush=True)
        run(*inputs, *outputs)
        torch.cuda.synchronize(device)

        launches = _profile(lambda: run(*inputs, *outputs))
        kernel_names = [kernel_name for kernel_name, _, _ in launches]
        print(f"{name} kernel_count={len(kernel_names)} kernels={kernel_names}", flush=True)
        passed &= len(kernel_names) == 1 and expected in kernel_names[0]

    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
