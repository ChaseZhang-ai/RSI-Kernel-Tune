"""Check synchronized GEMM dispatch and the frozen card's CUPTI timer."""

import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
import leaderboard as card
from prior import submission as seed


DEVICE = torch.device("cuda")
FAILED = "5ead6f71a44e46e2968fe3da8124b6af"
SEED_SHA256 = "60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d"
REGRESSIONS = ("wl1", "wl2", "wl6", "wl8", "wl10", "wl11", "wl28")


def inputs_and_output(view):
    torch.manual_seed(card.SOL_SEED)
    return card.gen_inputs(view, DEVICE), card.allocate_outputs(view, DEVICE)


def synchronized_call(run, view):
    inputs, outputs = inputs_and_output(view)
    args = inputs + outputs
    torch.cuda.synchronize()
    print(f"{view['_wl_name']} M={args[0].shape[0]} "
          f"strides={[t.stride() for t in args]} "
          f"dtype={[str(t.dtype) for t in args]} "
          f"address_mod_256={[t.data_ptr() % 256 for t in args]}", flush=True)
    run(*args)
    torch.cuda.synchronize()
    print(f"{view['_wl_name']} synchronized launch completed", flush=True)
    return args


def kernel_activity(run, calls, expected):
    from cupti import cupti

    with card._cupti_collect(cupti, [cupti.ActivityKind.CONCURRENT_KERNEL]) as records:
        for args in calls:
            run(*args)
            torch.cuda.synchronize()
    records = sorted(records, key=lambda r: r[1])
    names = [name for name, _, _ in records]
    print(f"CUPTI activity {names}", flush=True)
    assert len(records) == len(expected)
    for (name, start, end), symbol in zip(records, expected):
        assert symbol in name and end > start > 0, (name, start, end, symbol)


def check_frozen_timing(run, views):
    timer, basis = card.choose_timer(card.SUITE_SOL)
    assert timer in ("upstream", "cupti") and basis == card.BASIS_CUPTI, (timer, basis)
    for view in views:
        inputs, outputs = inputs_and_output(view)
        name = view["_wl_name"]
        print(f"{name} starting frozen timing with {timer}", flush=True)
        span = card._time_once(
            card.SUITE_SOL, timer, run, inputs, outputs, DEVICE,
            warmup=card.SOL_WARMUP, iters=card.SOL_ITERS, seed=card.SOL_SEED,
        )
        assert math.isfinite(span) and span > 0, (name, span)
        print(f"{name} valid CUPTI span", flush=True)


def worker(stage):
    assert hashlib.sha256(Path(seed.__file__).read_bytes()).hexdigest() == SEED_SHA256
    views = card.workload_views(card.load_problem())
    failed = next(view for view in views if view["workload"]["uuid"] == FAILED)
    control = dict(failed, _wl_name="aligned-control",
                   workload=dict(failed["workload"], axes={"M": 11008}))
    if stage == "seed-launch":
        args = synchronized_call(seed.run, failed)
        kernel_activity(seed.run, [args], ["_matmul"])
    elif stage == "seed-timing":
        check_frozen_timing(seed.run, [failed])
    elif stage == "candidate-launch":
        args = synchronized_call(kernel.run, failed)
        aligned_args = synchronized_call(kernel.run, control)
        kernel_activity(kernel.run, [args, aligned_args], ["_large_partial_rows_gemm", "_matmul"])
        for view in views:
            inputs, outputs = inputs_and_output(view)
            try:
                kernel.run(*inputs, *outputs)
                torch.cuda.synchronize()
            except Exception as exc:
                raise RuntimeError(f"launch or synchronization failed on {view['_wl_name']}") from exc
        print(f"Candidate smoke completed for {len(views)} card workloads", flush=True)
    elif stage == "candidate-timing":
        check_frozen_timing(kernel.run, [failed] + [
            view for view in views if view["_wl_name"] in REGRESSIONS
        ])
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        worker(sys.argv[1])
    else:
        os.environ.setdefault("FK_TARGET_SMS", "148")
        results = {}
        for stage in ("seed-launch", "seed-timing", "candidate-launch", "candidate-timing"):
            result = subprocess.run([sys.executable, "-B", __file__, stage], check=False)
            results[stage] = result.returncode == 0
        print(f"Stage results {results}", flush=True)
        passed = results["candidate-launch"] and results["candidate-timing"]
        print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff=n/a")
