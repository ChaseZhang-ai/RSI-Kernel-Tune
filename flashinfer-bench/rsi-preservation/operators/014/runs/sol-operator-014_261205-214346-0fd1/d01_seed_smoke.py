"""Launch the D0.1 seed on every frozen workload, starting with wl22."""

import importlib
import random
import sys
import traceback
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from leaderboard import (
    SOL_SEED,
    call_impl,
    gen_inputs,
    load_entry,
    load_problem,
    workload_views,
)


def load_packaging():
    """Expose the job image's bundled packaging to safetensors if needed."""
    try:
        importlib.import_module("packaging.version")
    except ModuleNotFoundError as exc:
        if exc.name != "packaging":
            raise
        sys.modules["packaging"] = importlib.import_module("pip._vendor.packaging")
        importlib.import_module("packaging.version")


def main():
    load_packaging()
    device = torch.device("cuda")
    run = load_entry(ROOT / "kernel.py", "run")
    views = workload_views(load_problem())
    historical = next(view for view in views if view["_wl_name"] == "wl22")
    ordered = [historical, *(view for view in views if view is not historical)]
    passed = 0
    for view in ordered:
        name = view["_wl_name"]
        stage = "inputs"
        try:
            random.seed(SOL_SEED)
            torch.manual_seed(SOL_SEED)
            inputs = gen_inputs(view, device)
            torch.cuda.synchronize(device)
            stage = "launch"
            call_impl(view, run, inputs, dps=True, device=device, no_grad=True)
        except Exception as exc:
            message = str(exc)
            print(f"{name} {stage} {type(exc).__name__}: {message}", flush=True)
            if view is historical:
                traceback.print_exc()
            if any(error in message.lower() for error in (
                "illegal memory access", "launch failed", "launch_failed",
                "unspecified launch failure", "device-side assert",
            )):
                break
        else:
            passed += 1
            print(f"{name} launch complete", flush=True)
        finally:
            inputs = None
    print(f"Completed {passed}/{len(views)} workloads", flush=True)
    verdict = "PASS" if passed == len(views) else "FAIL"
    print(f"PROBE {verdict} max_diff=n/a", flush=True)


if __name__ == "__main__":
    main()
