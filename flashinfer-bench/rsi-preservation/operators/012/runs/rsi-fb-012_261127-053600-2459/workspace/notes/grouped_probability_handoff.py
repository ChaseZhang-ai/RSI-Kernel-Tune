"""Attribute wl0's shared probability store on the card's clock-locked runner."""

import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WF_STORE = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"
WF_LOAD = "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"
LONG_SB = "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
SOURCE_ACTUAL = "memory_l1_wavefronts_shared"
SOURCE_IDEAL = "memory_l1_wavefronts_shared_ideal"


def launch_profile_window():
    import torch

    sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
    from leaderboard import SOL_SEED, allocate_outputs, gen_inputs, load_problem, workload_views
    from kernel import run

    cases = {w["_wl_name"]: w for w in workload_views(load_problem())}
    torch.manual_seed(SOL_SEED)
    random.seed(SOL_SEED)
    cases = [cases[name] for name in ("wl0", "wl8", "wl9")]
    arguments = [gen_inputs(w, "cuda") + allocate_outputs(w, "cuda") for w in cases]
    for name, args in zip(("wl0", "wl8", "wl9"), arguments):
        run(*args)
        torch.cuda.synchronize()
        print(f"{name} grouped-direct launch completed")
    for _ in range(2):
        run(*arguments[0])
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for _ in range(3):
        run(*arguments[0])
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def load_ncu_report(ncu, report_path):
    install_dir = Path(ncu).resolve().parent
    paths = [install_dir / "extras" / "python", install_dir.parent / "extras" / "python"]
    paths.extend(sorted(Path("/opt/nvidia/nsight-compute").glob("*/extras/python"), reverse=True))
    paths.extend(sorted(install_dir.parent.glob("nsight-compute-*/extras/python"), reverse=True))
    sys.path[:0] = [str(path) for path in paths if path.is_dir()]
    import ncu_report

    return ncu_report.load_report(str(report_path))


def pc_values(action, name):
    metric = action.metric_by_name(name)
    pcs = metric.correlation_ids()
    return {pcs.as_uint64(i): metric.as_uint64(i) for i in range(metric.num_instances())}


def read_handoff(report):
    records = []
    for range_index in range(report.num_ranges()):
        profile_range = report.range_by_idx(range_index)
        for action_index in range(profile_range.num_actions()):
            action = profile_range.action_by_idx(action_index)
            actual = pc_values(action, SOURCE_ACTUAL)
            ideal = pc_values(action, SOURCE_IDEAL)
            # At wl0 the x2 matrix store lands P. The x4 matrix stores follow
            # the value MMA and belong to the output layout conversion.
            (pc,) = [pc for pc, waves in actual.items() if waves and
                     re.search(r"\bSTSM\.16\.M88\.2\b", action.sass_by_pc(pc) or "")]
            recorded = [action.metric_by_name(m).as_double() for m in (WF_STORE, WF_LOAD, LONG_SB)]
            records.append((*recorded, actual[pc], ideal[pc]))
            print(f"wl0 probability SASS pc={pc:#x} {action.sass_by_pc(pc).strip()}")
    if len(records) != 3:
        raise RuntimeError(f"expected 3 grouped launches in the NCU window, got {len(records)}")
    store, load, long_sb, p_actual, p_ideal = map(statistics.median, zip(*records))
    print(f"wl0 median shared wavefronts store={store:g} load={load:g} total={store + load:g}; "
          f"probability STSM actual={p_actual} ideal={p_ideal}, B via UTCHMMA descriptor; "
          f"long scoreboard={long_sb:g}")
    return 0 < store + load <= 4464 and 0 < p_actual == p_ideal <= 64


def profile():
    if not os.environ.get("LB_CLOCK_STATE", "").startswith("locked "):
        raise RuntimeError("requires the card's clock-locked runner")
    ncu = shutil.which("ncu")
    if ncu is None:
        raise RuntimeError("ncu is required")
    with tempfile.TemporaryDirectory(prefix="grouped-probability-", dir=ROOT / "notes") as scratch:
        env = dict(os.environ, TMPDIR=scratch, TRITON_CACHE_DIR=scratch, PYTHONDONTWRITEBYTECODE="1")
        report_prefix = Path(scratch) / "handoff"
        subprocess.run(
            [ncu, "--clock-control", "none", "--profile-from-start", "off",
             "--kernel-name", "regex:_single_row", "--launch-count", "3",
             "--section", "SourceCounters", "--metrics", ",".join((WF_STORE, WF_LOAD, LONG_SB)),
             "--export", str(report_prefix), sys.executable, "-B", __file__, "--launch"],
            env=env, check=True,
        )
        return read_handoff(load_ncu_report(ncu, report_prefix.with_suffix(".ncu-rep")))


if __name__ == "__main__":
    if sys.argv[1:] == ["--launch"]:
        launch_profile_window()
    else:
        print(f"PROBE {'PASS' if profile() else 'FAIL'} max_diff=n/a")
