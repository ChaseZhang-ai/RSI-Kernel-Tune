"""D0.1 smoke for the exact B200 submission 106242 seed, via the card runner."""

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import torch

import leaderboard as card


SEED_SHA256 = "2686d9d2a4cf13114fd6f47d63c36952398dbeed2ecde12d55e12f742fdfbd00"


def report_resources(name, threads, registers, shared_bytes, extra):
    if not (0 < threads <= 1024 and 0 < registers <= 255 and 0 <= shared_bytes <= 48 * 1024):
        raise RuntimeError(f"{name} exceeds the CTA resource limits")
    registers_per_warp = ((registers * 32 + 255) // 256) * 256
    if registers_per_warp * (threads // 32) > 65536:
        raise RuntimeError(f"{name} exceeds the SM register file")
    print(f"RESOURCE {name} threads={threads} regs={registers} shared_B={shared_bytes} "
          f"{extra}", flush=True)


def report_native(seed, capability):
    driver = seed.driver
    attr = driver.CUfunction_attribute
    context = seed._checked(driver.cuCtxGetCurrent())
    _, one_row, split_row = seed._compile(*capability, int(context))
    for name, function in (("one_row", one_row), ("split_row", split_row)):
        registers, shared, local = (
            seed._checked(driver.cuFuncGetAttribute(attribute, function))
            for attribute in (attr.CU_FUNC_ATTRIBUTE_NUM_REGS,
                              attr.CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                              attr.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)
        )
        report_resources(name, 256, registers, shared, f"local_B_per_thread={local}")


def main():
    clock = os.environ.get("LB_CLOCK_STATE", "")
    if not clock.startswith("locked "):
        raise RuntimeError(f"Smoke requires the locked card runner, got {clock!r}")
    seed_file = Path(__file__).resolve().parents[1] / "kernel.py"
    digest = hashlib.sha256(seed_file.read_bytes()).hexdigest()
    if digest != SEED_SHA256:
        raise RuntimeError(f"Unexpected seed SHA-256 {digest}")

    import kernel as seed

    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    torch.manual_seed(card.SOL_SEED)
    card._apply_b200_memory_cap()
    workloads = card.workload_views(card.load_problem())
    if [view["_wl_name"] for view in workloads] != [f"wl{i}" for i in range(14)]:
        raise RuntimeError("Unexpected workload set")

    print(f"SEED SHA256={digest} clock={clock} cc={capability[0]}.{capability[1]}", flush=True)
    observed = {"wl1": "split_row", "wl7": "one_row", "wl8": "_rmsnorm"}
    completed = []
    triton_kernel = None
    triton_run = seed._rmsnorm.run

    def capture_triton(*args, **kwargs):
        nonlocal triton_kernel
        triton_kernel = triton_run(*args, **kwargs)
        return triton_kernel

    for view in workloads:
        name = view["_wl_name"]
        batch = view["workload"]["axes"]["batch_size"]
        inputs = card.gen_inputs(view, device)
        outputs = card.allocate_outputs(view, device)
        print(f"SMOKE start {name} batch={batch}", flush=True)
        if name in observed:
            def launch():
                seed.run(*inputs, *outputs)

            if name == "wl8":
                with patch.object(seed._rmsnorm, "run", capture_triton):
                    events = card._profile(launch)
            else:
                events = card._profile(launch)
            kernels = [kernel_name for kernel_name, start, end in events if end > start]
            if len(kernels) != 1 or observed[name] not in kernels[0]:
                print(f"SMOKE {name} expected {observed[name]}, observed {kernels}", flush=True)
                print("PROBE FAIL max_diff=n/a", flush=True)
                return
            print(f"SMOKE complete {name} batch={batch} kernel={kernels[0]}", flush=True)
        else:
            seed.run(*inputs, *outputs)
            torch.cuda.synchronize(device)
            print(f"SMOKE complete {name} batch={batch}", flush=True)
        completed.append(name)

    report_native(seed, capability)
    metadata = triton_kernel.metadata
    report_resources("_rmsnorm", metadata.num_warps * 32, triton_kernel.n_regs,
                     metadata.shared, f"spills={getattr(triton_kernel, 'n_spills', 'unavailable')}")
    print(f"SMOKE synchronized {len(completed)}/14 workloads {' '.join(completed)}", flush=True)
    print("PROBE PASS max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
