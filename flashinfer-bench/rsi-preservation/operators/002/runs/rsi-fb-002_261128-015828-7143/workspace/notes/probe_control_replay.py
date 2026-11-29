"""Replay the two failing workloads through the hash-verified coverage control."""

import hashlib
import importlib.util
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CONTROL_HASH = "c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837"
CASES = (
    (107844, "788c4d95-4e75-49c4-bf79-a00594161842"),
    (107464, "9f5150a0-744c-4699-a970-f15b0ea14a38"),
)


def describe(tensors, torch):
    stream = torch.cuda.current_stream(tensors[-1].device)
    fields = [
        (str(t.dtype), tuple(t.shape), t.stride(), t.storage_offset(), t.data_ptr() % 256)
        for t in tensors
    ]
    print(f"stream={stream.cuda_stream} tensors(dtype,shape,stride,offset,ptr_mod_256)={fields}")


def replay(uuid):
    stage = "control hash verification"
    try:
        control_path = ROOT / "prior" / "submission.py"
        if not control_path.exists():
            control_path = ROOT / "kernel.py"
        actual_hash = hashlib.sha256(control_path.read_bytes()).hexdigest()
        if actual_hash != CONTROL_HASH:
            raise ValueError(f"control SHA-256 differs: {actual_hash}")

        stage = "cold import"
        spec = importlib.util.spec_from_file_location("coverage_control", control_path)
        control = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(control)
        print(f"control=106240 hash={actual_hash} cold_import=completed")

        stage = "card input and destination allocation"
        sys.path.insert(0, str(ROOT / "eval"))
        import leaderboard as card
        import torch

        device = torch.device("cuda", torch.cuda.current_device())
        print(f"device={device} name={torch.cuda.get_device_name(device)} "
              f"capability={torch.cuda.get_device_capability(device)}")
        problem = next(v for v in card.workload_views(card.load_problem())
                       if v["workload"]["uuid"] == uuid)
        random.seed(card.SOL_SEED)
        torch.manual_seed(card.SOL_SEED)
        torch.cuda.manual_seed_all(card.SOL_SEED)

        def trace(owner, name, operation):
            original = getattr(owner, name)

            def traced(*args, **kwargs):
                nonlocal stage
                stage = operation
                result = original(*args, **kwargs)
                print(f"{operation}: cuda_status={result[0]}")
                return result

            return patch.object(owner, name, traced)

        def dispatch(*args):
            nonlocal stage
            tensors, (name, threads, parts) = args[:4], args[4:]
            stage = "native dispatch"
            print(f"route={name} grid=({tensors[0].shape[0] * parts},1,1) "
                  f"block=({threads},1,1) pipeline_stages=n/a")
            return launch(*args)

        launch = control._launch_native
        for index in range(card.SOL_ROUNDS):
            stage = f"round {index} input and destination allocation"
            inputs = card.gen_inputs(problem, device)
            outputs = card.allocate_outputs(problem, device)
            tensors = inputs + outputs
            stage = f"round {index} launch"
            if index == 0:
                describe(tensors, torch)
                with (patch.object(control, "_launch_native", dispatch),
                      trace(control.nvrtc, "nvrtcCompileProgram", "NVRTC compile"),
                      trace(control.driver, "cuModuleLoadData", "module load"),
                      trace(control.driver, "cuModuleGetFunction", "function lookup"),
                      trace(control.driver, "cuLaunchKernel", "first launch")):
                    control.run(*tensors)
            else:
                control.run(*tensors)
            stage = f"round {index} synchronization"
            torch.cuda.synchronize(device)
            if index == 0:
                print("first synchronization: completed")

        stage = "shifted buffer allocation"
        shifted = card._Shifted(tensors, 2, card.SOL_SEED)
        shifted.next()
        shifted_args = shifted.next()
        print("shifted timing-buffer sample")
        describe(shifted_args, torch)
        stage = "shifted warm launch"
        with patch.object(control, "_launch_native", dispatch):
            control.run(*shifted_args)
        stage = "shifted warm synchronization"
        torch.cuda.synchronize(device)

        stage = "card timing setup"
        timer, basis = card.choose_timer(problem["suite"])
        stage = f"card timing ({timer})"
        card._time_once(problem["suite"], timer, control.run, inputs, outputs, device,
                        warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED)
        print(f"{problem['_wl_name']} {uuid} launch/sync and card timing completed ({basis})")
        return 0
    except Exception as error:
        print(f"{uuid} stage={stage}: {type(error).__name__}: {error}", flush=True)
        return 1


if __name__ == "__main__":
    if len(sys.argv) == 2:
        sys.exit(replay(sys.argv[1]))
    print("Failed revision archives unavailable under runtime path restrictions; "
          "replay uses coverage control 106240.", flush=True)
    for submission, uuid in CASES:
        print(f"official runtime error {submission}: {uuid}", flush=True)
        status = subprocess.run([sys.executable, "-u", __file__, uuid], check=False)
        if status.returncode:
            print(f"control worker exited {status.returncode} for {uuid}", flush=True)
        print(f"PROBE {'FAIL' if status.returncode else 'PASS'} max_diff=n/a", flush=True)
