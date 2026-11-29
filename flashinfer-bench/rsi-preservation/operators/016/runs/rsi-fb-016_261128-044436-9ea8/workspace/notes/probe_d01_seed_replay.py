"""Replay the B200 short-request failure cases and controls on the seed."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
KERNEL = ROOT / "kernel.py"
SEED = "f44f2ccd344665c47a7f03dd98a2189deef6350610bc79a1f8709d9c32c667d4"
SCOPES = ("wl0", "wl6", "wl10", "wl1", "wl7", "wl11")


def first_call():
    sys.path.insert(0, str(ROOT / "eval"))
    import leaderboard as card
    import torch
    import triton

    problem = card.load_problem()
    scope = card.apply_workload_scope(problem)["rep"]
    card._apply_b200_memory_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(card.SOL_SEED)
    torch.cuda.manual_seed_all(card.SOL_SEED)
    inputs = card.gen_inputs(problem, device)
    outputs = card.allocate_outputs(problem, device)
    q, _, _, qo, ko, scale = inputs
    names = [*problem["definition"]["inputs"], *problem["definition"]["outputs"]]
    tensors = {
        name: {
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "dtype": str(value.dtype),
            "address_mod_16": value.data_ptr() % 16,
            "address_mod_128": value.data_ptr() % 128,
            "storage_offset": value.storage_offset(),
        }
        for name, value in zip(names, inputs + outputs)
        if isinstance(value, torch.Tensor)
    }
    print(json.dumps({
        "scope": scope,
        "uuid": problem["workload"]["uuid"],
        "route": "_one_key" if q.shape[0] == 1 else "_tiny",
        "q_offsets": qo.tolist(),
        "kv_offsets": ko.tolist(),
        "scale": scale,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "default_stream": torch.cuda.current_stream(device) == torch.cuda.default_stream(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "target_sms_override": os.environ.get("FK_TARGET_SMS"),
        "tensors": tensors,
    }), flush=True)
    run = card.load_entry(KERNEL, problem["entry"])
    torch.cuda.synchronize(device)
    run(*inputs, *outputs)
    print("first call returned", flush=True)
    torch.cuda.synchronize(device)
    print("first call synchronized", flush=True)


def read_bench(log):
    _, marker, data = log.rpartition("\n=== JSON ===\n")
    if marker:
        try:
            return json.JSONDecoder().raw_decode(data.lstrip())[0]
        except json.JSONDecodeError:
            pass
    return {}


def run_child(scope, *args):
    env = dict(os.environ, FK_LB_WORKLOAD_SCOPE=scope)
    env.pop("RSI_B300_SMOKE_TIMING", None)
    child = subprocess.run(
        [sys.executable, "-B", *args], cwd=ROOT, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
    )
    return child.returncode, child.stdout


def output_checks(correct):
    return [
        (name, max(check["max_abs"] for check in checks), all(not check["exceeds"] for check in checks))
        for index, name in enumerate(("output", "lse"))
        if (checks := [check for check in correct.get("checks", []) if check["output"] == index])
    ]


def replay(scope):
    launch_rc, launch_log = run_child(scope, str(Path(__file__).resolve()), "--first-call")
    print(launch_log, end="", flush=True)
    launch = "synchronized" if "first call synchronized" in launch_log else (
        "sync-failed" if "first call returned" in launch_log else "call-failed"
    )
    reports = {}
    diagnostics = []
    for mode in ("correctness", "perf"):
        code, log = run_child(scope, "eval/bench.py", "--mode", mode)
        report = read_bench(log)
        correct = report.get("correctness", {})
        reached_timing = mode == "perf" and "[leaderboard] correctness: PASSED" in log
        if code or not correct.get("pass") or (mode == "perf" and not report.get("performance")):
            diagnostics.append(f"{scope} {mode} rc={code} reached_timing={reached_timing} "
                               f"{correct.get('error') or log.strip().splitlines()[-8:]}")
        reports[mode] = correct, output_checks(correct), report.get("performance") or {}

    correct, checks, _ = reports["correctness"]
    perf_correct, perf_checks, perf = reports["perf"]
    timer_info = perf.get("leaderboard", {})
    timer = timer_info.get("timer")
    protocol = timer_info.get("protocol", {})
    device_ms = perf.get("device_median_ms")
    positive_span = isinstance(device_ms, (int, float)) and math.isfinite(device_ms) and device_ms > 0
    activity = "matched" if positive_span and timer in ("cupti", "profiler", "upstream") else "unverified"
    valid = (
        launch_rc == 0 and launch == "synchronized" and correct.get("pass") and perf_correct.get("pass")
        and len(checks) == len(perf_checks) == 2 and activity == "matched" and not diagnostics
    )
    diffs = [value for _, value, _ in checks + perf_checks if math.isfinite(value)]
    print(f"{scope} perf output checks={perf_checks} clock={timer_info.get('clock')}", flush=True)
    summary = (f"{scope} {launch} correctness={correct.get('status')} {checks} "
               f"perf_setup={perf_correct.get('status')} timer={timer} "
               f"warmup={protocol.get('warmup')} calls={protocol.get('iters')} "
               f"activity={activity} device_ms={device_ms}")
    return valid, diffs, summary, diagnostics


def main():
    digest = hashlib.sha256(KERNEL.read_bytes()).hexdigest()
    print(f"B200 107416 wl0 RUNTIME_ERROR and 107836 wl1 RUNTIME_ERROR seed_sha256={digest}", flush=True)
    if digest != SEED:
        raise RuntimeError("D0.1 seed replay requires the source from B200 submission 107416")
    results = [replay(scope) for scope in SCOPES]
    for _, _, summary, diagnostics in results:
        for message in diagnostics:
            print(message)
        print(summary)
    max_diff = max((value for _, diffs, _, _ in results for value in diffs), default="n/a")
    status = "PASS" if all(valid for valid, _, _, _ in results) else "FAIL"
    print(f"PROBE {status} max_diff={max_diff}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--first-call"]:
        first_call()
    else:
        main()
