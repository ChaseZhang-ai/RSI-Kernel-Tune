# 025_rmsnorm_h4096 Blind B200 Optimization Log

Target: Beat Rank #1 on SOL-ExecBench v1.1 B200 (`kernel_id=234`):
- Rank #1: `QiMeng-KernelAgent` (`submission_id=112413`), `sol_score = 0.850042`, `latency_ms = 0.005235`, `fast_1 = 14/14`, `avg_speedup = 2.843`
- Previous best verified 14/14 RSI submission: `submission_id=107711`, `sol_score = 0.720692`

## Summary Table

| Gen | Variant | Sub ID | Correct | Timed | SOL Score | Geomean (µs) | Avg Speedup | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 0 | `v0` (repo baseline) | 122541 | False | 13/14 | 0.702766 (~0.759 est) | 6.279 | 2.1773 | B=10827 CUPTI drop; Large `wide_row` strong (37.55 µs / 0.810 SOL at B=14509) |
| 1 | `v1` (Cluster-DSM + Pers256) | 122650 | True | 14/14 | 0.667660 | 8.399 | 1.7720 | Cluster barriers +0.5 µs on Small; `L2::evict_first` store + persistent hurt Large (48.7 µs) |
| 1 | `v2` (PDL+XOR + PersDBuf128) | 122649 | False | 12/14 | 0.620613 | 5.545 | 2.1870 | **Best Small 1–79** (2.554–3.136 µs); Large `evict_first` store + persistent regressed (44.4 µs) |
| 1 | `v3` (PrefCTA + Rev256) | 122648 | **True** | **14/14** | **0.725478** | 7.452 | 1.9974 | **New verified 14/14 best** (>0.720692); promoted to `submission.py` |

## Key B200 Hardware Findings (Gen 0 → Gen 1)
1. **L2 Write-Absorption (`st.global.L1::no_allocate.L2::evict_last.v8.u32`) is Critical on Large Batches**:
   - For `B = 8804..14509`, output `y` is 72–119 MB, fitting inside B200's ~126 MB L2 cache.
   - Pairing `ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32` (streaming `x`) with `st.global.L1::no_allocate.L2::evict_last.v8.u32` (keep `y` in L2) gave Gen 0 `wide_row` `37.55 µs` (`0.810` SOL) at `B=14509`, whereas switching stores to `L2::evict_first` regressed all three Gen 1 large kernels to `41.17–48.70 µs` (`0.602–0.728` SOL).
2. **Non-Persistent 1-CTA/Row Beats Persistent Loops on Large Batches**:
   - Persistent kernels (`gen1_v1` 48.70 µs, `gen1_v2` 44.43 µs) underperformed non-persistent 1-CTA/row (`gen0` 37.55 µs, `gen1_v3` 41.17 µs).
3. **PDL + High-P XOR-Rotated 256-Bit Wins Small Batches (B=1..79)**:
   - `gen1_v2` beat Gen 0 on every small workload `B=1..79` (`B=1: 2.554 µs`, `B=7: 2.752 µs`, `B=16: 2.879 µs`, `B=34: 2.944 µs`).
   - Cluster DSM (`gen1_v1`) and Dedicated Prefetch CTA (`gen1_v3`) both regressed on Small 9 and are pruned as dead ends.
