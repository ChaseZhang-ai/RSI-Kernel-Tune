"""Qualify the D0.1 specialization on the B200 coverage regressions."""

import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

import torch

from d0_1_route_smoke import (
    DEVICE,
    SEED_SHA256,
    card,
    check_frozen_timing,
    inputs_and_output,
    kernel,
    kernel_activity,
    seed,
    synchronized_call,
)


# Submission 106684 (0.4687, 28/29) missed wl26. Submission 107809
# (0.389599, 27/29) missed wl6 and wl26. The other controls come from
# submissions 107723 and 107747.
REPAIR_CASES = {"wl6", "wl26"}
CASES = {
    "wl1": (1, "ff70a7abf26848aba6424c7571f777d4", "_gemv"),
    "wl2": (34, "f4513ae887ae4d42946dcf6630671c22", "_matmul"),
    "wl6": (15813, "0d81c8cba4e0419d930c49f025bf248a", "_matmul"),
    "wl8": (64, "23b29a3363644b318e28b625442e6c07", "_matmul"),
    "wl10": (952, "1a8ac05e5c784f87849356996308c0a4", "_matmul"),
    "wl11": (172, "77447ed3b33945febc56a7bb29df6c96", "_matmul"),
    "wl26": (11006, "5ead6f71a44e46e2968fe3da8124b6af", "_matmul"),
    "wl28": (128, "477715ab00314b1f85c0b660e32f00e0", "_matmul"),
}
KERNEL_SHA256 = "da22630156ba20892e03e695989563b14031c67522653620997a09b5012d7959"
CARD_STRIDES = ((4096, 1), (4096, 1), (2048, 1))


def selected_views(views):
    selected = {view["_wl_name"]: view for view in views if view["_wl_name"] in CASES}
    assert selected.keys() == CASES.keys()
    for name, (rows, uuid, _) in CASES.items():
        workload = selected[name]["workload"]
        assert workload["uuid"] == uuid and workload["axes"]["M"] == rows
    return selected


def check_launch_and_route(run, views, selected, candidate):
    failed = selected["wl26"]
    aligned = dict(
        failed,
        _wl_name="aligned-control",
        workload=dict(failed["workload"], axes={"M": 11008}),
    )
    calls = []
    expected = []
    for name, view in [*selected.items(), ("aligned-control", aligned)]:
        args = synchronized_call(run, view)
        assert tuple(t.stride() for t in args) == CARD_STRIDES
        assert all(t.dtype == torch.float16 and t.data_ptr() % 16 == 0 for t in args)
        symbol = CASES[name][2] if name in CASES else "_matmul"
        if candidate and name in REPAIR_CASES:
            symbol = "_large_partial_rows_gemm"
        print(f"{name} expected activity {symbol}", flush=True)
        calls.append(args)
        expected.append(symbol)
    kernel_activity(run, calls, expected)

    if candidate:
        for view in views:
            if view["_wl_name"] not in selected:
                synchronized_call(run, view)
        print(f"Whole-card smoke completed for {len(views)} workloads", flush=True)


def check_numerics(run, selected, candidate):
    max_diff = 0.0
    passed = True
    for name, view in selected.items():
        inputs, outputs = inputs_and_output(view)
        a, b = inputs
        (c,) = outputs
        c.fill_(float("nan"))
        run(a, b, c)
        torch.cuda.synchronize()
        reference = torch.mm(a, b.T)
        stats, exceeds = card.sol_error_stats(c, reference, card.sol_tolerance(view))
        error = stats["max_abs"]
        case_passed = not exceeds and math.isfinite(error)
        max_diff = max(max_diff, error) if math.isfinite(error) else float("inf")
        passed &= case_passed
        print(f"{name} numerical {'PASS' if case_passed else 'FAIL'} {stats}", flush=True)
    if candidate:
        print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}", flush=True)
    return passed


def worker(implementation, stage):
    assert hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest() == KERNEL_SHA256
    assert hashlib.sha256(Path(seed.__file__).read_bytes()).hexdigest() == SEED_SHA256
    candidate = implementation == "candidate"
    run = kernel.run if candidate else seed.run
    views = card.workload_views(card.load_problem())
    selected = selected_views(views)
    if stage == "launch":
        check_launch_and_route(run, views, selected, candidate)
    elif stage == "timing":
        check_frozen_timing(run, selected.values())
    elif stage == "numerics":
        return check_numerics(run, selected, candidate)
    else:
        raise ValueError(stage)
    return True


if __name__ == "__main__":
    if len(sys.argv) == 3:
        sys.exit(0 if worker(*sys.argv[1:]) else 1)
    os.environ.setdefault("FK_TARGET_SMS", "148")
    candidate_passed = True
    for implementation in ("seed", "candidate"):
        for stage in ("launch", "timing", "numerics"):
            print(f"Starting {implementation} {stage}", flush=True)
            result = subprocess.run([sys.executable, "-B", __file__, implementation, stage])
            print(f"{implementation} {stage} exit={result.returncode}", flush=True)
            if implementation == "candidate":
                candidate_passed &= result.returncode == 0
    print(f"PROBE {'PASS' if candidate_passed else 'FAIL'} max_diff=n/a")
