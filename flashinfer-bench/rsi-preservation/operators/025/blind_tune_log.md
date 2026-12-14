# 025_rmsnorm_h4096 Blind B200 Optimization Log

Target: Beat Rank #1 on SOL-ExecBench v1.1 B200 (`kernel_id=234`):
- Rank #1: `QiMeng-KernelAgent` (`submission_id=112413`), `sol_score = 0.850042`, `latency_ms = 0.005235`, `fast_1 = 14/14`, `avg_speedup = 2.843`
- Previous best verified 14/14 RSI submission: `submission_id=107711`, `sol_score = 0.720692`

## Summary Table

| Gen | Variant | Sub ID | Correct | Timed | SOL Score | Geomean (µs) | Avg Speedup | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 0 | `v0` (repo baseline) | 122541 | False | 13/14 | 0.702766 (~0.759 est) | 6.279 | 2.1773 | B=10827 CUPTI drop; Large `wide_row` 37.55 µs (0.810 SOL at B=14509) |
| 1 | `v1` (Cluster-DSM + Pers256) | 122650 | True | 14/14 | 0.667660 | 8.399 | 1.7720 | Cluster barriers +0.5 µs on Small; `evict_first` store + persistent hurt Large (48.7 µs) |
| 1 | `v2` (PDL+XOR + PersDBuf128) | 122649 | False | 12/14 | 0.620613 | 5.545 | 2.1870 | **Best Small 1–64** (2.554–3.072 µs); Large `evict_first` store + persistent regressed (44.4 µs) |
| 1 | `v3` (PrefCTA + Rev256) | 122648 | True | 14/14 | 0.725478 | 7.452 | 1.9974 | Verified 14/14 best (>0.720692) |
| 2 | `v3b` (PDL128 + pair_wide_row) | 122684 | False | 13/14 | 0.692759 | 7.602 | 2.0628 | B=63 CUPTI drop; **Best B=79** (3.087 µs); `pair_wide_row` 39.35 µs (slower than 1-row/CTA) |
| 2 | `v1` (PDL256 + `wide_row_v2`) | 122667 | **True** | **14/14** | **0.757309** | 7.443 | 1.9997 | **NEW VERIFIED 14/14 BEST (+0.032 SOL)!** Large 5 `wide_row_v2` crushed Gen 0: **23.30–35.77 µs (0.820–0.857 SOL, mean 0.840 SOL, up to 6.64 TB/s!)** |

## Per-Workload Breakdown of New Best (`gen2_v1`, `sub 122667`, `0.757309` SOL)
- **Large 5 (`wide_row_v2`, mean SOL = `0.8403`)**:
  - `B=8804`: `23.296 µs` (`0.8200` SOL, vs Gen 0 `24.665 µs`, **-5.6%**)
  - `B=10827`: `27.667 µs` (`0.8368` SOL)
  - `B=11832`: `29.888 µs` (`0.8439` SOL, vs Gen 0 `31.521 µs`, **-5.2%**)
  - `B=14418`: `35.988 µs` (`0.8440` SOL, vs Gen 0 `37.426 µs`, **-3.8%**)
  - `B=14509`: `35.774 µs` (`0.8569` SOL, vs Gen 0 `37.552 µs`, **-4.7%**)
- **Small 9 (`pdl_xor_v2`)**: `3.170–3.743 µs` (`0.702–0.752` SOL) — regressed ~0.5 µs vs `gen1_v2` (`2.554–3.552 µs`); diagnosing and fixing in Gen 3!

## Key B200 Hardware Findings
1. **L2 Write-Absorption (`st.global.L1::no_allocate.L2::evict_last.v8.u32`) + Early `w` + `fma.rn.f32x2` + `rsqrt.approx.ftz.f32` + `+1024` Bulk Prefetch (`wide_row_v2`)**:
   - Pushed Large 5 from `37.55 µs` (`0.810` SOL) → **`35.77 µs` (`0.857` SOL, 6.64 TB/s)**!
2. **Non-Persistent 1-Row/CTA Beats Persistent & 2-Rows/CTA on Large Batches**:
   - `wide_row_v2` (1 row/CTA, 35.77 µs) > `pair_wide_row` (2 rows/CTA, 39.35 µs) > `persistent_dbuf_128` (44.43 µs) > `persistent_stream_256` (48.70 µs).
3. **Small 9 Regression Diagnosis**:
   - `gen1_v2` (`2.554–3.136 µs`) vs `gen2_v1` (`3.170–3.520 µs`): investigating exact cause (`P=16` vs `P=8`, `L2::evict_last` on small `x` vs `L2::128B`, `ws[8]` vs `s[32]`, or `__launch_bounds__(256, 8)`).
