"""Verify the row-tail candidate with the large-row dispatch exception."""

import hashlib
import inspect
import math
import os

import torch

from row_tail_dispatch import ROOT, kernel, launch_and_observe, leaderboard


ROW_TAIL_PREDICATE = "or m in (112, 120, 248)"
COMBINED_PREDICATE = "or m in (112, 120, 248, 8192)"
EXPECTED_GRIDS = {112: (4, 96), 120: (4, 96), 248: (8, 96), 8192: (256, 96)}
SENTINEL = 13.0
GUARD_ROWS = 32


def combined_run():
    source = (ROOT / "kernel.py").read_text()
    assert source.count(ROW_TAIL_PREDICATE) == 1
    candidate = source.replace(ROW_TAIL_PREDICATE, COMBINED_PREDICATE)
    sha = hashlib.sha256(candidate.encode()).hexdigest()
    run = inspect.getsource(kernel.run).replace(ROW_TAIL_PREDICATE, COMBINED_PREDICATE)
    globals_for_run = vars(kernel).copy()
    exec(compile(run, "<combined dispatch>", "exec"), globals_for_run)
    return globals_for_run["run"], sha


def expected_launch(m, sms):
    if m in EXPECTED_GRIDS:
        return "_strided_gemm", EXPECTED_GRIDS[m]
    if m == 1:
        return "_gemv", (1536,)
    tm, tn, *_ = kernel._persistent_config(m)
    return "_matmul", (min(sms, ((m + tm - 1) // tm) * (6144 // tn)),)


def launch(run, a, b, c):
    launches = launch_and_observe(run, a, b, c)
    return [(compiled.name, grid) for compiled, grid in launches], launches


def record_footprints(launches, seen):
    for compiled, _ in launches:
        meta = compiled.metadata
        seen.add((compiled.name, meta.shared, compiled.n_regs,
                  meta.num_warps, meta.tmem_size or 0))


def smoke(run, workloads, sms):
    footprints = set()
    ok = True
    for workload in workloads:
        a, b = leaderboard.gen_inputs(workload, "cuda")
        c, = leaderboard.allocate_outputs(workload, "cuda")
        m = a.shape[0]
        expected = [expected_launch(m, sms)]
        print(f"{workload['_wl_name']} M={m} launch expected={expected}", flush=True)
        actual, launches = launch(run, a, b, c)
        record_footprints(launches, footprints)
        print(f"{workload['_wl_name']} M={m} synchronized {actual}", flush=True)
        ok &= actual == expected
        if m == 8192:
            control, _ = launch(kernel.run, a, b, c)
            print(f"M={m} row-tail control synchronized {control}", flush=True)
            ok &= control == [("_matmul", (sms,))]

    a = torch.empty((17, 4097), dtype=torch.float16, device="cuda")[:, :-1]
    b = torch.empty((6144, 4097), dtype=torch.float16, device="cuda")[:, :-1]
    c = torch.empty((17, 6145), dtype=torch.float16, device="cuda")[:, :-1]
    a.zero_()
    b.zero_()
    actual, launches = launch(run, a, b, c)
    record_footprints(launches, footprints)
    print(f"strided synchronized {actual}, strides={a.stride(), b.stride(), c.stride()}")
    ok &= actual == [("_strided_gemm", (1, 96))]
    empty, _ = launch(run, a[:0], b, c[:0])
    print(f"empty synchronized {empty}")
    ok &= empty == []

    for name, shared, regs, warps, tmem in sorted(footprints):
        print(f"{name} shared={shared} regs={regs} warps={warps} tmem_cols={tmem}")
        registers_per_cta = ((regs + 7) // 8) * 8 * 32 * warps
        ok &= (0 <= shared <= 227 * 1024 and 0 <= tmem <= 512
               and 0 <= regs <= 255 and registers_per_cta <= 65536
               and 1 <= warps <= 32)
    print(f"Combined dispatch and synchronized launches for {len(workloads)} card workloads "
          "plus one strided call and one empty call")
    print(f"{'PROBE PASS' if ok else 'PROBE FAIL'} max_diff=n/a", flush=True)


def check_masked_outputs(run, workloads):
    guards_ok = True
    outputs_ok = True
    max_diff = 0.0
    for workload in workloads:
        m = workload["workload"]["axes"]["M"]
        if m not in EXPECTED_GRIDS:
            continue
        a, b = leaderboard.gen_inputs(workload, "cuda")
        storage = torch.full((m + 2 * GUARD_ROWS, b.shape[0]), SENTINEL,
                             dtype=a.dtype, device=a.device)
        c = storage[GUARD_ROWS:-GUARD_ROWS]
        launch_and_observe(run, a, b, c)
        guards_ok &= bool((storage[:GUARD_ROWS] == SENTINEL).all().item())
        guards_ok &= bool((storage[-GUARD_ROWS:] == SENTINEL).all().item())
        stats, exceeds = leaderboard.sol_error_stats(
            c, a @ b.T, leaderboard.sol_tolerance(workload)
        )
        outputs_ok &= not exceeds
        abs_error = stats["max_abs"]
        max_diff = max(max_diff, abs_error) if math.isfinite(abs_error) else math.inf
        print(f"{workload['_wl_name']} M={m} matched={stats['matched_ratio']:.6f} "
              f"max_abs={stats['max_abs']}")
    print("Masked destination guard rows")
    print(f"{'PROBE PASS' if guards_ok else 'PROBE FAIL'} max_diff=n/a")
    print("Masked logical outputs against card tolerance")
    print(f"{'PROBE PASS' if outputs_ok else 'PROBE FAIL'} max_diff={max_diff}")


def main():
    target_sms = min(148, int(os.environ.get("FK_TARGET_SMS", "148")))
    os.environ["FK_TARGET_SMS"] = str(target_sms)
    sms = min(max(1, target_sms), torch.cuda.get_device_properties(0).multi_processor_count)
    torch.manual_seed(leaderboard.SOL_SEED)
    run, sha = combined_run()
    workloads = leaderboard.workload_views(leaderboard.load_problem())
    assert len(workloads) == 43
    print(f"combined sha256={sha} sms_cap={sms}", flush=True)
    smoke(run, workloads, sms)
    check_masked_outputs(run, workloads)
    print(f"combined sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
