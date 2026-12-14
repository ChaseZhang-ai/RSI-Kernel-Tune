# 025_rmsnorm_h4096 Blind B200 Optimization Log

Target: Beat Rank #1 on SOL-ExecBench v1.1 B200 (`kernel_id=234`):
- Rank #1: `QiMeng-KernelAgent` (`submission_id=112413`), `sol_score = 0.850042`, `latency_ms = 0.005235`, `fast_1 = 14/14`, `avg_speedup = 2.843`
- Previous best verified 14/14 RSI submission: `submission_id=107711`, `sol_score = 0.720692`

## Summary Table

| Gen | Variant | Sub ID | Correct | Timed | SOL Score | Geomean (µs) | Avg Speedup | Notes |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 0 | `v0` (repo baseline) | 122541 | False | 13/14 | 0.702766 (~0.759 est) | 6.279 | 2.1773 | Large `wide_row` 37.55 µs (0.810 SOL at B=14509) |
| 1 | `v3` (PrefCTA + Rev256) | 122648 | True | 14/14 | 0.725478 | 7.452 | 1.9974 | First verified 14/14 improvement (>0.720692) |
| 2 | `v1` (PDL256 + `wide_row_v2`) | 122667 | True | 14/14 | 0.757309 | 7.443 | 1.9997 | Large 5 jumped to `0.840` SOL (`35.77 µs` at B=14509) |
| 3 | `v2` (PDL OFF 256T + `wide_row_256`) | 122707 | True | 14/14 | 0.757672 | 6.849 | 2.1730 | **PROVED PDL OFF beats PDL ON by -0.15 to -0.29 µs on ALL 9 small workloads!** |
| 3 | `v3b` (`xor_512` + `wide_row_bf16`) | 122719 | False | 12/14 | 0.668073 | 6.545 | 2.1942 | Large 5 `wide_row_bf16` jumped to `0.860` SOL (`35.23 µs` at B=14509) |
| 4 | `v2` (TMA Bulk + `wide_row_bf16_rev`) | 122733 | True | 14/14 | 0.742571 | 7.771 | 1.9153 | Pruned TMA 1D Bulk & reverse+`createpolicy` |
| 5 | `v3` (PDL256 + `wide_row_bf16 +1280`) | 122769 | True | 14/14 | 0.784824 | 6.896 | 2.1583 | Large 5 jumped to `0.8779` mean SOL (`34.48 µs / 0.8948` at B=14509) |
| 6 | `v3` (`gen5_v3` + fast-math + `P=2` B=170 + `+2048`) | 122790 | **True** | **14/14** | **0.797276** | **6.534** | **2.2780** | **NEW VERIFIED 14/14 BEST (+0.0125 SOL)!** `B=170` dropped `3.526 → 3.232 µs`; `B=7,15,63,14418` all new PRs! |

## Per-Workload Breakdown of New Best (`gen6_v3`, `sub 122790`, `0.797276` SOL)
- **Small 9** (`0.7534` mean SOL, STILL with PDL ON — turning PDL OFF in Gen 7 adds another `-0.15..0.25 µs`!):
  - `B=1: 2.656 µs (0.7883)`, `B=7: 2.688 µs (0.7584)`, `B=15: 2.750 µs (0.7535)`, `B=16: 2.753 µs (0.7533)`, `B=34: 2.816 µs (0.7528)`, `B=63: 2.912 µs (0.7451)`, `B=64: 2.947 µs (0.7424)`, `B=79: 2.976 µs (0.7462)`, **`B=170: 3.232 µs (0.7402)`**
- **Large 5** (`0.8763` mean SOL, `PREF = +2048`):
  - `B=8804: 22.447 µs (0.8518)`, `B=10827: 26.724 µs (0.8689)`, `B=11832: 28.827 µs (0.8786)`, **`B=14418: 34.401 µs (0.8900)`**, `B=14509: 34.558 µs (0.8924)`

## Key B200 Hardware Findings
1. **PDL OFF Beats PDL ON on Single-Kernel Calls (`gen3_v2` vs `gen3_v1`)**: Removing PDL saved `0.15–0.29 µs` across all 9 small workloads because `griddepcontrol.wait` stalls inside the CUPTI timed span waiting for the preceding L2-flush kernel.
2. **NVRTC `-ftz=true -prec-div=false -prec-sqrt=false` + `P=2` on `B=170`**: Cut `B=170` from `3.526 µs` → `3.232 µs` (`-8.3%`, `+0.0225` SOL) and improved `B=7..79` by `0.10–0.25 µs`.
3. **Large 5 Prefetch Sweet Spot**: `+1280` (`0.8779` mean SOL) and `+2048` (`0.8763` mean SOL, `B=14418` PR `34.401 µs`) both clear the 1,184-CTA B200 resident wavefront (`148 SM × 8 CTA/SM`); checking `+1536` (`gen6_v1`) next.
