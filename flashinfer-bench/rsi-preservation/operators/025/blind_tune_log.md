# 025_rmsnorm_h4096 Blind B200 Optimization Log

Target: Beat Rank #1 on SOL-ExecBench v1.1 B200 (`kernel_id=234`):
- Rank #1: `QiMeng-KernelAgent` (`submission_id=112413`), `sol_score = 0.850042`, `latency_ms = 0.005235`, `fast_1 = 14/14`, `avg_speedup = 2.843`
- Previous best verified 14/14 RSI submission: `submission_id=107711`, `sol_score = 0.720692`

## Summary Table

| Gen | Variant | Sub ID | Correct | Timed | SOL Score | Geomean (µs) | Avg Speedup | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 0 | `v0` (repo baseline) | 122541 | False | 13/14 | 0.702766 (~0.759 est) | 6.279 | 2.1773 | Large `wide_row` 37.55 µs (0.810 SOL at B=14509) |
| 1 | `v1` (Cluster-DSM + Pers256) | 122650 | True | 14/14 | 0.667660 | 8.399 | 1.7720 | Cluster barriers +0.5 µs; `evict_first` store + persistent hurt Large |
| 1 | `v2` (PDL+XOR + PersDBuf128) | 122649 | False | 12/14 | 0.620613 | 5.545 | 2.1870 | Best Small B=1,7,63 (`2.554, 2.752, 3.033 µs`) |
| 1 | `v3` (PrefCTA + Rev256) | 122648 | True | 14/14 | 0.725478 | 7.452 | 1.9974 | Verified 14/14 best (>0.720692) |
| 2 | `v1` (PDL256 + `wide_row_v2`) | 122667 | True | 14/14 | 0.757309 | 7.443 | 1.9997 | Verified 14/14 best; Large 5 `0.840` SOL (`35.77 µs` at B=14509) |
| 2 | `v2` (ClusterHint + `wide_row_256`) | 122670 | False | 12/14 | 0.647431 | 7.088 | 2.0557 | `wide_row_256` 36.61 µs (slower than 128-thr `wide_row_bf16`) |
| 2 | `v3b` (PDL128 + `pair_wide_row`) | 122684 | False | 13/14 | 0.692759 | 7.602 | 2.0628 | Best B=79 (`3.087 µs`); 2-rows/CTA 39.35 µs slower |
| 3 | `v1` (PDL256 + `wide_row_v3`) | 122709 | False | 10/14 | 0.544401 | 6.066 | 2.1827 | Proved `minBlocks=8` beats `minBlocks=6` on Large |
| 3 | `v3b` (`xor_512` + `wide_row_bf16`) | 122719 | False | 12/14 | 0.668073 | 6.545 | 2.1942 | Best B=15,34 (`2.848, 2.928 µs`); Large 5 `0.860` SOL (`35.23 µs` at B=14509) |
| 4 | `v2` (TMA Bulk + `wide_row_bf16_rev`) | 122733 | True | 14/14 | 0.742571 | 7.771 | 1.9153 | Pruned TMA 1D Bulk (`3.36–4.03 µs`) and reverse+`createpolicy` (`36.51 µs`) |
| 5 | `v2` (PDL1024 + `wide_row_bf16` `+768`) | 122768 | False | 12/14 | 0.654681 | 6.778 | 2.1193 | Pruned 1024-thr (`2.69–3.77 µs`); `+768` pref slower (`36.48 µs`) |
| 5 | `v3` (PDL256 + `wide_row_bf16` `+1280`) | 122769 | **True** | **14/14** | **0.784824** | **6.896** | **2.1583** | **NEW VERIFIED 14/14 BEST (+0.0275 SOL)!** Large 5 mean **`0.8779` SOL** (`B=14509: 34.48 µs / 0.8948 SOL`, 6.89 TB/s!) |

## Per-Workload Breakdown of New Best (`gen5_v3`, `sub 122769`, `0.784824` SOL)
- **Large 5 (`wide_row_bf16` with `x`-first + `+1280` 8KB prefetch, mean SOL = `0.8779`)**:
  - `B=8804`: `22.336 µs` (`0.8561` SOL, **-9.4% vs Gen 0**)
  - `B=10827`: `26.592 µs` (`0.8736` SOL, **6.67 TB/s**)
  - `B=11832`: `28.703 µs` (`0.8829` SOL, **-8.9% vs Gen 0**)
  - `B=14418`: `34.662 µs` (`0.8821` SOL, **-7.4% vs Gen 0**)
  - `B=14509`: `34.480 µs` (`0.8948` SOL, **6.89 TB/s, -8.2% vs Gen 0!**)
- **Small 9**: `2.624–3.232 µs` (`B=1..79`), `3.935 µs` (`B=170`, `dual_wg_170` regressed vs `3.526 µs` → pruning `dual_wg_170`).

## Key B200 Hardware Findings
1. **Prefetch Distance Scaling on `wide_row_bf16` (128-thr, `__launch_bounds__(128, 8)`, `x`-first, `fma.rn.f32.bf16`, `L2::evict_first` load + `L2::evict_last` store)**:
   - `+768`: `36.484 µs` (`0.8375` SOL) → `+1024`: `35.232 µs` (`0.8724` SOL) → **`+1280`: `34.480 µs` (`0.8948` SOL)**!
   - Still improving monotonically — Gen 6 will sweep `+1536`, `+1792`, `+2048`!
2. **Pruned Dead Ends**: Cluster DSM, Dedicated Prefetch CTA, Persistent loops, 2-rows/CTA, TMA 1D Bulk DMA, 1024-thr Small, `dual_wg_170`, `createpolicy` on Large.
