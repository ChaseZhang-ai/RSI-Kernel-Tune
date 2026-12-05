#!/bin/bash
# 016_gqa_ragged_prefill_causal_h32_kv4_d128 (sol-execbench leaderboard card) — GPU job entry point
#
# Tasks:
#   correctness  the suite's correctness protocol on the student kernel
#   perf | all   correctness, then the suite's timing (paired with the in-job reference)
#   cardref      card self-test: the in-job reference judged and timed as the kernel
#   ref          the in-job reference alone on the suite's clock ([loop] ref_cmd)
#   ncu          NCU key-metrics CSV of the kernel (driver parses it)
#   cmd <CMD>    run an arbitrary command

set -euo pipefail

# An image that carries the board's own evaluation environment (a node set up for
# SOL-ExecBench keeps it at /opt/sol: its python, torch, CUTLASS headers) runs in it.
SOL_ENV="${SOL_ENV:-/opt/sol/env.sh}"
if [ -f "$SOL_ENV" ]; then set +u; source "$SOL_ENV"; set -u; fi
export PATH=/usr/local/cuda/bin:${PATH}
WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$WORKSPACE"
export PYTHONPATH="$WORKSPACE:$WORKSPACE/eval:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUTE_DSL_ARCH="${CUTE_DSL_ARCH:-sm_100a}"

# Clocks. SOL-ExecBench's board locks B200 at SM 1500 / memory 3996 MHz and times T_b and T_SOL there.
# A clock lock is GPU state, not process state: it outlives the job that set it and
# slows every later tenant of this GPU. So every entry first clears whatever an
# earlier job left (a killed container runs no trap), locks only what this card asks
# for, checks that it took, and clears it again on the way out — the EXIT trap also
# fires on a failed task and on a timeout kill. LB_CLOCK_STATE tells bench.py what
# the readings were taken under (the eval JSON's leaderboard.clock).
LB_NVIDIA_SMI="${LB_NVIDIA_SMI:-nvidia-smi}"
LB_SM_CLOCK_MHZ="${LB_SM_CLOCK_MHZ-1500}"
LB_MEM_CLOCK_MHZ="${LB_MEM_CLOCK_MHZ-3996}"
LB_REQUIRE_CLOCK_LOCK="${LB_REQUIRE_CLOCK_LOCK:-1}"
LB_CLOCK_SETTLE_S="${LB_CLOCK_SETTLE_S:-3}"
LB_CLOCK_TOL_MHZ="${LB_CLOCK_TOL_MHZ:-50}"
# Only this job's GPU: a lock and a reset act on every GPU nvidia-smi is not told to skip
# (it does not read CUDA_VISIBLE_DEVICES), and a multi-GPU machine may be timing another
# run on the next GPU.
lb_smi() {
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        "$LB_NVIDIA_SMI" -i "$CUDA_VISIBLE_DEVICES" "$@"
    else
        "$LB_NVIDIA_SMI" "$@"
    fi
}
lb_clocks_reset() {
    lb_smi -rgc > /dev/null 2>&1 || true
    lb_smi -rmc > /dev/null 2>&1 || true
}
lb_clocks_read() {
    lb_smi --query-gpu=clocks.current.graphics,clocks.current.memory \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd ';' - || true
}
lb_clocks_reset
LB_CLOCK_STATE="unlocked"
if [ -n "$LB_SM_CLOCK_MHZ" ]; then
    trap lb_clocks_reset EXIT
    if lb_smi -lgc "$LB_SM_CLOCK_MHZ,$LB_SM_CLOCK_MHZ" > /dev/null 2>&1 && \
       { [ -z "$LB_MEM_CLOCK_MHZ" ] || \
          lb_smi -lmc "$LB_MEM_CLOCK_MHZ,$LB_MEM_CLOCK_MHZ" > /dev/null 2>&1; }; then
        sleep "$LB_CLOCK_SETTLE_S"
        LB_CLOCK_READ="$(lb_clocks_read)"
        # every GPU's "<graphics>,<memory>" within the tolerance of what was asked
        if [ -n "$LB_CLOCK_READ" ] && awk -F'[,;]' -v sm="$LB_SM_CLOCK_MHZ" \
                -v mem="$LB_MEM_CLOCK_MHZ" -v tol="$LB_CLOCK_TOL_MHZ" '
                { if (NF < 2 || NF % 2) exit 1
                   for (i = 1; i < NF; i += 2) {
                       d = $i - sm; if (d < 0) d = -d; if (d > tol) exit 1
                       if (mem != "") { d = $(i + 1) - mem; if (d < 0) d = -d; if (d > tol) exit 1 }
                   } }' <<< "$LB_CLOCK_READ"; then
            LB_CLOCK_STATE="locked sm=$LB_SM_CLOCK_MHZ mem=${LB_MEM_CLOCK_MHZ:-free} (read $LB_CLOCK_READ)"
        else
            LB_CLOCK_STATE="lock not held (asked sm=$LB_SM_CLOCK_MHZ mem=${LB_MEM_CLOCK_MHZ:-free}, read ${LB_CLOCK_READ:-nothing})"
            lb_clocks_reset
        fi
    else
        LB_CLOCK_STATE="lock refused (nvidia-smi -lgc / -lmc failed)"
        lb_clocks_reset
    fi
fi
export LB_CLOCK_STATE

# The board's clock is CUPTI read with cupti-python; without it eval/leaderboard.py falls
# back to torch.profiler, whose per-op instrumentation reads multi-kernel calls long.
# Best effort, bounded; bake cupti-python into the image to skip it.
if [ "${LB_INSTALL_CUPTI:-1}" = "1" ] && ! python3 -c "import cupti" 2>/dev/null; then
    timeout 180 python3 -m pip install -q cupti-python > /dev/null 2>&1 \
        || echo "[gpu_entry.sh] cupti-python not installable — timer falls back to torch.profiler"
fi

# The SOL image's fbtriton wheel ships launch.h as triton/runtime/launch.h, while its NVIDIA
# driver looks only in backends/nvidia/ (and a source-tree path): every Triton kernel — a
# Triton reference's or student's — then dies with "launch.h not found". Put a copy where
# the driver looks (idempotent; the same fix the SOL nodes' bootstrap applies).
TRITON_DIR="$(python3 -c 'import os, triton; print(os.path.dirname(triton.__file__))' 2>/dev/null || true)"
if [ -n "$TRITON_DIR" ] && [ -f "$TRITON_DIR/runtime/launch.h" ] \
        && [ ! -f "$TRITON_DIR/backends/nvidia/launch.h" ] && [ -d "$TRITON_DIR/backends/nvidia" ]; then
    cp "$TRITON_DIR/runtime/launch.h" "$TRITON_DIR/backends/nvidia/launch.h" 2>/dev/null \
        && echo "[gpu_entry.sh] patched triton: backends/nvidia/launch.h (fbtriton wheel layout)"
fi

echo "=== gpu_entry.sh (016_gqa_ragged_prefill_causal_h32_kv4_d128, sol-execbench) ==="
echo "  task:      ${1:-help}"
echo "  hostname:  $(hostname)"
echo "  date:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "  GPU:       $(lb_smi --query-gpu=name,clocks.sm,clocks.mem,clocks.max.sm --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  clocks:    $LB_CLOCK_STATE"
# A lock that did not take: what the driver reports about the GPU right after (event
# reasons, the clock it settled at, power, temperature) — the evidence for the node.
if [ -n "$LB_SM_CLOCK_MHZ" ] && [ "${LB_CLOCK_STATE%% *}" != "locked" ]; then
    echo "  clockdiag: $(lb_smi --query-gpu=clocks_event_reasons.active,clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,pstate --format=csv,noheader 2>/dev/null || echo 'N/A')"
fi
echo "  PyTorch:   $(python3 -c 'import torch; print(f"{torch.__version__} CUDA={torch.version.cuda}")' 2>/dev/null || echo 'N/A')"
echo "  timer:     FK_LB_TIMER=${FK_LB_TIMER:-auto}  cupti-python: $(python3 -c 'import cupti; print("yes")' 2>/dev/null || echo no)"
echo ""

TASK="${1:-help}"
shift || true
TASK_TIMEOUT="${TASK_TIMEOUT:-1800}"
NCU_TIMEOUT="${NCU_TIMEOUT:-600}"

# A card whose readings are only comparable to the board's under its lock does not
# time without it: an unlocked reading is faster than the board's, and a target or
# score derived from the board's numbers would pass a kernel the board does not. Nor
# does it run anything else on a node where the lock was asked for and did not hold:
# a probe's, a pricing tool's or NCU's reading there is just as far off the board's
# clock, so every task but help is refused; the loop reports such a job as not run
# and resubmits it.
# (LB_SM_CLOCK_MHZ="" asks for no lock: then only the timing tasks are refused.)
LB_REFUSE=0
if [ "$LB_REQUIRE_CLOCK_LOCK" = "1" ] && [ "${LB_CLOCK_STATE%% *}" != "locked" ]; then
    case "$TASK" in
        help) ;;
        perf|all|cardref|ref) LB_REFUSE=1 ;;
        *) [ "$LB_CLOCK_STATE" = "unlocked" ] || LB_REFUSE=1 ;;
    esac
fi
if [ "$LB_REFUSE" = "1" ]; then
    # This project reads the REFUSED line (submit/jobs.py CLOCK_LOCK_REFUSED_MARKER):
    # keep its wording and keep it at the start of the line.
    echo "[gpu_entry.sh] REFUSED: this card times under the board's clock lock, and" \
         "it did not hold here ($LB_CLOCK_STATE). LB_REQUIRE_CLOCK_LOCK=0 times anyway" \
         "(the readings are then not comparable to the board's)."
    exit 3
fi

run_with_timeout() {
    echo "[gpu_entry.sh] timeout=${TASK_TIMEOUT}s"
    set +e
    timeout --signal=KILL "$TASK_TIMEOUT" "$@"
    local rc=$?
    set -e
    if [ $rc -eq 137 ]; then
        echo "[gpu_entry.sh] KILLED: task exceeded ${TASK_TIMEOUT}s timeout (likely kernel deadlock)"
        exit 137
    fi
    return $rc
}

ncu_bounded() {
    set +e
    timeout --signal=KILL "$NCU_TIMEOUT" "$@"
    local rc=$?
    set -e
    [ $rc -ne 0 ] && echo "[gpu_entry.sh] NCU exited rc=$rc — continuing without a profile"
    return 0
}

# Must match KEY_METRICS in src/rsi_kernel_tune/inner/ncu.py.
NCU_METRICS="gpu__time_active.sum,launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_elapsed,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,launch__shared_mem_per_block_static,launch__shared_mem_per_block_dynamic"

case "$TASK" in
    correctness) run_with_timeout python3 eval/bench.py --mode correctness ;;
    perf|all)    run_with_timeout python3 eval/bench.py --mode all ;;
    cardref)     run_with_timeout python3 eval/bench.py --mode all --impl ref ;;
    ref)         run_with_timeout python3 eval/bench.py --mode ref ;;
    calibrate)   run_with_timeout python3 eval/bench.py --mode calibrate ;;
    ncu)
        ncu_bounded ncu --csv --target-processes all --profile-from-start off \
            --launch-count 24 --kill yes --metrics "$NCU_METRICS" python3 eval/ncu_run.py
        ;;
    cmd)         run_with_timeout bash -c "$*" ;;
    help|*)
        sed -n '2,9p' "$0"
        exit 1
        ;;
esac

echo ""
echo "[gpu_entry.sh] task=$TASK finished"
