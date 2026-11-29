"""Replay the segmented operand-ring change against the frozen GEMM workloads."""

import hashlib
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import kernel
from leaderboard import (
    SOL_SEED,
    _apply_b200_memory_cap,
    apply_workload_scope,
    gen_inputs,
    load_problem,
    sol_error_stats,
    sol_tolerance,
)


class SegmentedLaunch:
    def __init__(self, jit_kernel):
        self.jit_kernel = jit_kernel
        self.calls = []

    def __getitem__(self, grid):
        launch = self.jit_kernel[grid]

        def record(*args, **kwargs):
            params = dict(zip(self.jit_kernel.arg_names, args))
            compiled = launch(*args, **kwargs)
            self.calls.append((grid, params, compiled))

        return record


def replay(scope, stages, *, control=False):
    problem = load_problem(ROOT / "eval/leaderboard/problem.json")
    apply_workload_scope(problem, {"FK_LB_WORKLOAD_SCOPE": scope})
    uuid = problem["workload"]["uuid"]
    torch.manual_seed(SOL_SEED)
    a, b = gen_inputs(problem, "cuda")
    m, k = a.shape
    n = b.shape[0]
    guarded = torch.full((m + 2, n), float("nan"), dtype=a.dtype, device=a.device)
    c = guarded[1:-1]
    layout = [(tuple(t.shape), t.stride(), str(t.dtype), t.data_ptr() & -t.data_ptr())
              for t in (a, b, c)]
    print(f"{scope} {uuid} control={control} A/B/C shape,stride,dtype,alignment={layout}", flush=True)

    capture = SegmentedLaunch(kernel._matmul)
    stage_override = {True: 4} if control else {}
    with patch.object(kernel, "_matmul", capture), patch.dict(kernel._SEGMENTED_STAGES_BY_ROW_TAIL, stage_override):
        kernel.run(a, b, c)
        torch.cuda.synchronize()

    if len(capture.calls) != 1:
        print(f"{scope} expected one segmented launch, observed {len(capture.calls)}", flush=True)
        return False, None, None

    grid, params, compiled = capture.calls[0]
    metadata = compiled.metadata
    shared = metadata.shared
    tmem = metadata.tmem_size
    ttgir = compiled.asm["ttgir"]
    observed_stages = params["STAGES"]
    print(f"{scope} _matmul synchronized grid={grid} block={32 * metadata.num_warps} "
          f"stages={observed_stages} smem_dynamic={shared} opt_in={shared > 48 * 1024} "
          f"tmem_cols={tmem} regs={compiled.n_regs} spills={compiled.n_spills}", flush=True)

    worker_limit = min(torch.cuda.get_device_properties(a.device).multi_processor_count,
                       int(os.environ["FK_TARGET_SMS"]))
    launch_ok = (
        grid == (min((m + 127) // 128 * (n // 256), worker_limit),)
        and (m, n, k) == (problem["workload"]["axes"]["M"], 4096, 4096)
        and (params["TM"], params["TN"], params["TK"], params["EPI"]) == (128, 256, 64, 32)
        and not params["SWAP"] and params["ACC_STAGES"] == 2
        and params["GROUP"] == (4 if m > 1024 else 1)
        and observed_stages == stages and metadata.num_warps == 8 and metadata.num_ctas == 1
        and tmem == 512
        and shared + 1024 <= 227 * 1024 and compiled.n_regs <= 255 and compiled.n_spills == 0
        and all(f"{stages}x{extent}x64xf16" in ttgir for extent in (128, 256))
        and "2x128x256xf32" in ttgir and "tcgen05.mma.cta_group::1.kind::f16" in compiled.asm["ptx"]
    )

    guards_ok = bool(torch.isnan(guarded[0]).all() and torch.isnan(guarded[-1]).all())
    fully_written = bool(torch.isfinite(c).all())
    if not guards_ok or not fully_written:
        print(f"{scope} guards_ok={guards_ok} fully_written={fully_written}", flush=True)
        return False, None, shared

    ref = a @ b.T
    tol = sol_tolerance(problem)
    stats, exceeds = sol_error_stats(c, ref, tol)
    last_rows = m % 128 or 128
    final_stats, final_exceeds = sol_error_stats(c[-last_rows:], ref[-last_rows:], tol)
    print(f"{scope} launch_ok={launch_ok} guards_ok={guards_ok} fully_written={fully_written} "
          f"matched_ratio={stats['matched_ratio']} final_rows={last_rows} "
          f"final_matched_ratio={final_stats['matched_ratio']}", flush=True)
    return launch_ok and not exceeds and not final_exceeds, stats["max_abs"], shared


def main():
    os.environ.setdefault("FK_TARGET_SMS", "148")
    os.environ.setdefault("RSI_B200_MEMORY_CAP_BYTES", "180000000000")
    _apply_b200_memory_cap()
    source = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
    print(f"source_sha256={source} target={torch.cuda.get_device_capability()}", flush=True)

    results = [replay("wl39", 3), replay("wl39", 4, control=True),
               replay("wl37", 3), replay("wl41", 3), replay("wl40", 4)]
    candidate_smem, control_smem = results[0][2], results[1][2]
    reduced = candidate_smem is not None and control_smem is not None and candidate_smem < control_smem
    passed = reduced and all(result[0] for result in results)
    max_diff = max((result[1] for result in results if result[1] is not None), default="n/a")
    print(f"PROBE {'PASS' if passed else 'FAIL'} max_diff={max_diff}", flush=True)


if __name__ == "__main__":
    main()
