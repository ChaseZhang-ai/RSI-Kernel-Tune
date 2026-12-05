"""NCU target for 016_gqa_ragged_prefill_causal_h32_kv4_d128: the student's calls on one input set, inside the
profiler window (input construction and JIT warm-up stay outside it)."""

from leaderboard import ncu_window

if __name__ == "__main__":
    ncu_window()
