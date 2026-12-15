# 009_gemm_n5120_k2048 Blind B200 Tuning Log

- **Operator**: `009_gemm_n5120_k2048` (`kernel_id=218`, BF16 GEMM `C = A @ B.T`, `N=5120`, `K=2048`, 25 workloads `M ∈ [1, 16294]`)
- **Target**: Beat SOL-ExecBench B200 Rank #1 (`Creatify Lab`, `sol_score=0.564838`, `avg_speedup=1.1388x`, `25/25 fast_1`, `latency_ms=0.017584`)
- **Repo Baseline (`official-feedback.json`)**: `best_full_b200_sol = 0.395232`

---

## Milestone 1: `gen6_v2` (Submission `123649`) — First Full-Pass Improvement (`0.395232` → `0.406682`)

- **Date**: 2026-12-15
- **Submission ID**: `123649` (`is_correct=true`, `is_disqualified=false`, `25/25` workloads passed)
- **Score**: `sol_score = 0.406682` (+0.011450 over repo baseline `0.395232`), `latency_ms = 0.023912`
- **Architecture**: Hybrid NVRTC CUDA (`M <= 32`) + CuTe DSL 4.4.2 `CtaGroup.TWO` (`M >= 33`)
  - `M == 1`: NVRTC `gv<1, 4, 8>` (7.21 us, `1.215x`)
  - `M == 2`: NVRTC `gv<2, 4, 4>` (8.13 us, `1.067x`)
  - `3 <= M <= 8`: NVRTC `gc<8, 80, 2, 16, 1>` (8.10–8.16 us, `1.071–1.073x`)
  - `9 <= M <= 16`: NVRTC `gc<16, 80, 2, 16, 0>` (8.61 us, `1.081x`)
  - `17 <= M <= 32`: NVRTC `gc<32, 40, 1, 16, 0>` (9.80–10.69 us, `0.904–0.965x`)
  - `33 <= M <= 192`: CuTe DSL `CtaGroup.TWO` `(256, 128)/(2, 1)` (14.58–14.81 us, `0.613–0.777x`)
  - `193 <= M <= 1535`: CuTe DSL `CtaGroup.TWO` `(256, 160)/(2, 1)` (17.38–29.44 us, `0.703–0.814x`)
  - `M >= 1536`: CuTe DSL `CtaGroup.TWO` `(256, 256)/(2, 2)` (163.49–290.62 us, `0.768–0.799x`)

### Per-Workload Breakdown (`123649`)

| M | Latency (us) | Baseline (us) | Speedup | SOL Score |
|---:|---:|---:|---:|---:|
| 1 | 7.21 | 8.77 | 1.215x | 0.5793 |
| 2 | 8.13 | 8.67 | 1.067x | 0.5257 |
| 4 | 8.16 | 8.74 | 1.071x | 0.5270 |
| 5 | 8.13 | 8.72 | 1.073x | 0.5278 |
| 6 | 8.16 | 8.74 | 1.071x | 0.5269 |
| 8 | 8.10 | 8.67 | 1.071x | 0.5272 |
| 16 | 8.61 | 9.31 | 1.081x | 0.5303 |
| 17 | 9.80 | 9.46 | 0.965x | 0.4865 |
| 25 | 10.43 | 9.50 | 0.911x | 0.4657 |
| 32 | 10.69 | 9.66 | 0.904x | 0.4634 |
| 34 | 14.62 | 9.22 | 0.630x | 0.3449 |
| 63 | 14.58 | 8.93 | 0.613x | 0.3349 |
| 64 | 14.62 | 9.06 | 0.619x | 0.3389 |
| 93 | 14.66 | 10.27 | 0.701x | 0.3804 |
| 128 | 14.77 | 9.58 | 0.649x | 0.3540 |
| 172 | 14.81 | 11.50 | 0.777x | 0.4154 |
| 289 | 18.53 | 13.02 | 0.703x | 0.3861 |
| 492 | 17.38 | 14.14 | 0.814x | 0.4164 |
| 952 | 29.44 | 21.33 | 0.724x | 0.3549 |
| 8828 | 163.49 | 130.58 | 0.799x | 0.3148 |
| 11006 | 198.35 | 156.10 | 0.787x | 0.2863 |
| 12251 | 220.26 | 171.20 | 0.777x | 0.2709 |
| 12853 | 233.86 | 182.26 | 0.779x | 0.2808 |
| 14915 | 262.65 | 207.55 | 0.790x | 0.2778 |
| 16294 | 290.62 | 223.09 | 0.768x | 0.2508 |

### Key Lessons Learned (Gen 1–Gen 7)
1. **CUPTI reliability**: Plain `cuLaunchKernel` eliminated all random CUPTI activity misses on `M <= 32` (whereas `cuLaunchKernelEx` caused intermittent misses on `gen3_v2`/`gen4_v2`).
2. **CuTe DSL 4.4.2 pitfalls**:
   - `@cute.kernel` / `@cute.jit` methods must use `self` (not `s`) and avoid SSA variable reuse across branches.
   - `CtaGroup.TWO` with `mma_tiler_mn[0] = 128` (`cta_tile_m = 64`) uses a split 64-datapath TMEM layout incompatible with 128-row epilogues (`gen7_v2` `123695` failed numerically on `M=34..172`). Always keep `cta_tile_m == 128` (`mt[0]=128` for `CtaGroup.ONE`, `mt[0]=256` for `CtaGroup.TWO`).
   - `gen7_v1` (`123718`, `0.376529`) confirmed `(256, 128)/(2, 2)` is strictly worse than `(256, 256)/(2, 2)` on large `M` (`0.68x` vs `0.79x`), because halving `MMA_N` doubles epilogue/barrier overhead and underutilizes TMEM (`256/512` cols).
3. **Remaining Bottlenecks for Gen 8+**:
   - `M=17..32`: `gc<32,40,1,16,0>` spills registers (`512` threads); dropping to `W=8` (`256` threads) eliminates spills.
   - `M=34..172`: `2-CTA (256, 128)` has ~5us excess overhead (14.6 us vs 8.9–9.6 us baseline). Needs 1-CTA `PG` or single-wave CUDA MMA `gc<64,...>`.
   - `M=289..952`: Needs 1-CTA `(128,128)` / `(128,160)` to fit in 1 wave without 2-CTA M-tile waste.
   - `M=8828..16294`: Remove redundant `cute.prefetch`, hardcode static `K/64 = 32` loop, use `-O3` + `min_blocks_per_mp=1`, and add `GROUP=8` L2 swizzling.
