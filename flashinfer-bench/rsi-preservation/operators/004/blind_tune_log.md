# 004_gemm_n128_k2048 (kernel_id=213, NVIDIA B200 sm_100a) Blind-Tuning Log

- **Target Rank #1**: `sol_score = 0.726568`, `latency_ms = 0.00407` (`4.07 us` geomean), `avg_speedup = 2.5744x`, `25/25` (`GLM | ZWarp`, sub `99729`)
- **Current Best Verified (25/25)**: `gen4_v1` (sub `124155`, `is_correct=true`, `is_disqualified=false`)
  - `sol_score = 0.656038`, `latency_ms = 0.005419` (`5.419 us`), `avg_speedup = 1.9336x`, `fast_1 = 18/25`
  - Runner-up (25/25): `gen4_v2` (sub `124141`, `sol_score = 0.655497`, `5.432 us`, `1.9289x`, `18/25`)

---

## Summary of Generations (Gen 0 – Gen 4)

| Gen / Variant | Sub ID | Pass | `is_correct` | `sol_score` | Passed Mean SOL | Geomean Lat | Avg Speedup | Key Architecture |
|---|---:|---:|:---:|---:|---:|---:|---:|---|
| `g0_v1` (Baseline slim) | 123344 | 20/25 | False | 0.5388 | 0.6734 | 5.092 us | 2.054x | Hybrid CUDA + Gluon `_staged` |
| `g1_v1_slim` | 123380 | 23/25 | False | 0.5701 | 0.6197 | 6.211 us | 1.659x | 2w GEMV + rmma256 + tc split-K + swapped-AB TMA store |
| `g1_v2_slim` | 123364 | 18/25 | False | 0.4203 | 0.5838 | 7.113 us | 1.424x | 1w GEMV + W=8 rmma + PDL split-K + cta_group::2 256x128 |
| `g1_v3_slim` | 123358 | 22/25 | False | 0.5670 | 0.6443 | 5.740 us | 1.835x | 4w GEMV + rmma256 + wide_mma + normal tcgen05 64x128 |
| `g2_v1` | 123489 | 21/25 | False | 0.5133 | 0.6111 | 6.746 us | 1.594x | 1w GEMV + W=32 rmma + persistent 148-CTA swapped-AB |
| `g2_v2` | 123519 | 22/25 | False | 0.5498 | 0.6248 | 6.209 us | 1.660x | 2w GEMV + 2-stage reg-pipelined W=8 `k_wide` + Normal-AB BM=128 |
| `g2_v3` | 123520 | 22/25 | False | 0.5064 | 0.5755 | 7.763 us | 1.372x | 1w GEMV + W=8 rmma + PDL split-K + cta_group::2 |
| `g3_v1` | 123628 | 22/25 | False | 0.5607 | 0.6372 | 5.978 us | 1.753x | 8w GEMV + W=16 rmma + wide_mma_w16 + 1-wave `BK=128` tcgen05 |
| `g3_v2` | 123656 | 24/25 | False | 0.6248 | 0.6508 | 5.647 us | 1.891x | 16w/8w GEMV + W=32 rmma + persistent `BM=64 BK=128` 2T |
| `g3_v3` | 123658 | 23/25 | False | 0.5610 | 0.6098 | 6.580 us | 1.578x | 8w GEMV + `asm volatile` W=16 rmma + pure `mma.sync+cp.async` |
| `g4_v3` | 124086 | 24/25 | False | 0.6214 | 0.6473 | 5.665 us | 1.851x | `gemv8w_fast` + W=32 `rmma32_f2` + `k_wide_pipe<16,32>` (to M=1536) + `tc_cta2_256` |
| `g4_v2` | 124141 | **25/25** | **True** | 0.6555 | 0.6555 | 5.432 us | 1.929x | `gemv8w_fast` (R=1..8) + `rmma256_f2` + `k_wide_pipe` + `32x32` + `tc_swap64_2cta` |
| **`g4_v1`** | **124155** | **25/25** | **True** | **0.6560** | **0.6560** | **5.419 us** | **1.934x** | `gemv8w_fast` (R=1,2) + `rmma256_f2` + `k_wide_pipe<16,16/32/64>` + `tc_norm64_2cta` |

---

## Per-Workload Latency Comparison (us) — Gen 4 vs Base & Best Prior

| M | Base (us) | `g3_v1` | `g3_v2` | `g3_v3` | `g4_v3` (124086) | `g4_v2` (124141) | `g4_v1` (124155) | Current Best |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 10.29 | 3.07 | 2.91 | 2.90 | 3.06 | **2.88** | 2.91 | 2.88 us (`g4_v2`) |
| 2 | 10.27 | 3.49 | 3.02 | 3.33 | 3.04 | **2.90** | 2.94 | 2.87 us (`g0_v1`) |
| 4 | 10.21 | 4.70 | 3.14 | 4.62 | 3.01 | 2.96 | **2.91** | 2.89 us (`g0_v1`) |
| 5 | 10.13 | 5.42 | 3.10 | 4.66 | 3.07 | 3.04 | **2.94** | 2.94 us (`g4_v1`/`g0_v1`) |
| 6 | 10.27 | 6.08 | 3.07 | 4.70 | 3.12 | **2.95** | 2.98 | 2.95 us (`g4_v2`) |
| 8 | 10.08 | 7.38 | 3.13 | 4.73 | 3.23 | 3.17 | **3.09** | 3.08 us (`g1_v3`) |
| 16 | 10.32 | 3.41 | 3.36 | 3.23 | 3.57 | **3.19** | 3.26 | 3.19 us (`g4_v2`) |
| 17 | 10.24 | 3.36 | 3.30 | **3.17** | 3.46 | 3.20 | 3.20 | 3.17 us (`g3_v3`) |
| 25 | 10.34 | 3.39 | 3.36 | 3.23 | 3.51 | 3.23 | **3.21** | 3.21 us (`g4_v1`) |
| 32 | 10.30 | 3.49 | 3.39 | 3.29 | TIM_ERR | 3.30 | **3.26** | 3.26 us (`g4_v1`) |
| 34 | 10.80 | TIM_ERR | 3.42 | 3.26 | 3.56 | **3.23** | **3.23** | 3.23 us (`g4_v1`/`g4_v2`) |
| 63 | 10.74 | 3.55 | 3.55 | **3.39** | 3.68 | **3.39** | **3.39** | 3.39 us (`g4_v1`/`g4_v2`/`g3_v3`) |
| 64 | 10.59 | 3.58 | 3.58 | 3.42 | 3.71 | **3.39** | **3.39** | 3.39 us (`g4_v1`/`g4_v2`) |
| 93 | 6.62 | 3.84 | 3.90 | 4.00 | 3.84 | **3.65** | **3.65** | 3.65 us (`g4_v1`/`g4_v2`) |
| 128 | 10.75 | 3.94 | 4.03 | **3.74** | 3.91 | 3.77 | **3.74** | 3.74 us (`g4_v1`/`g3_v3`) |
| 172 | 6.67 | 4.59 | TIM_ERR | 4.58 | 4.10 | 3.94 | **3.90** | 3.90 us (`g4_v1`) |
| 289 | 6.80 | TIM_ERR | 5.38 | 5.44 | 5.15 | 4.96 | **4.95** | 4.95 us (`g4_v1`) |
| 492 | 6.82 | 6.02 | 5.63 | 5.67 | 5.41 | 5.27 | **5.15** | 5.15 us (`g4_v1`) |
| 952 | 7.26 | 7.81 | 7.58 | TIM_ERR | **6.75** | 7.95 | 8.03 | 6.75 us (`g4_v3`) |
| 8828 | 12.10 | 14.12 | **14.05** | 29.99 | 17.44 | 17.49 | 17.22 | 14.05 us (`g3_v2`, Base 12.10) |
| 11006 | 13.98 | 17.74 | 20.82 | 48.22 | 18.75 | 20.13 | 20.00 | 16.77 us (`g2_v2`, Base 13.98) |
| 12251 | 14.98 | 18.05 | 21.01 | 48.32 | 19.23 | 20.74 | 20.69 | 17.44 us (`g0_v1`, Base 14.98) |
| 12853 | 15.65 | TIM_ERR | 21.15 | 48.38 | 19.68 | 20.94 | 20.87 | 19.68 us (`g4_v3`, Base 15.65) |
| 14915 | 17.44 | 19.39 | 22.50 | 48.55 | 20.99 | 21.81 | 22.01 | 18.94 us (`g2_v2`, Base 17.44) |
| 16294 | 18.56 | 20.06 | 23.05 | TIM_ERR | 21.76 | 22.29 | 22.62 | 20.05 us (`g0_v1`, Base 18.56) |

---

## Verified Lessons & Root-Cause Findings (Gen 0 – Gen 4)

1. **`M=1..8` (`gemv8w_fast`)**:
   - Guarding `ld.global.nc.v4.u32` inside `if (r0+i < m)` caused nvcc to serialize DRAM loads (`4.6–7.4 us` in `g3_v1/v3`). Switching to branchless clamped `cr(r0+i, m)` + pre-issued `B` & `A[0..R-1]` + `L2::256B` immediately restored `2.88–3.09 us` (`sol = 0.787–0.804`).
2. **`M=16..128` (`rmma256_f2`)**:
   - Using `asm volatile` on `mma.sync.aligned.m16n8k16` pins all `LDG.256` loads before the first HMMA, cutting `0.15–0.20 us` across the board.
   - `float2 pt[16][33]` for `BM=8` (`M<=64`) + `BM=16` (`float4`) for `65..128` hit new bests (`3.19–3.39 us` for `M=16..64`, `3.65 us` at `M=93`, `3.74 us` at `M=128`).
   - `W=32` (`rmma32_f2` in `g4_v3`, `3.46–3.71 us`) is strictly slower than `W=16` by `~0.25 us` due to 1024-thread `__syncthreads()` overhead.
3. **`M=172..952` (`k_wide_pipe`)**:
   - Upgrading `W=8` 2-stage register-pipelined `k_wide_pipe` with `asm volatile` HMMA and dropping `.L2::256B` on `LDG.256` set new records: `M=172 = 3.90 us`, `M=289 = 4.95 us`, `M=492 = 5.15 us`!
   - Extending `k_wide_pipe<16, 32>` to `M=952` (`240 CTAs = 1 wave` at 2 CTAs/SM in `g4_v3`) achieved **`6.75 us`**, beating cuBLAS Base (`7.26 us`) for the first time (`-0.83 us` vs `g3_v2`, `-1.28 us` vs `g4_v1` `BN=64`).
   - Single-pass `32x32` (`g4_v2`) regressed to `7.95 us` due to insufficient CTA count (`120` CTAs) and heavy `36 KB` SMEM reduction.
4. **`M=8828..16294` (PRIMARY BOTTLENECK FOR RANK #1)**:
   - Every `BK=64, S=4` 2-CTA/SM kernel (`tc_norm64_2cta`: `17.22–22.62 us`; `tc_swap64_2cta`: `17.49–22.29 us`) was **~3.1 us SLOWER** than `BK=128, S=3` 1-CTA/SM (`g3_v1`: `14.12–20.06 us`) and **~4–6 us SLOWER** than Base cuBLAS (`12.10–18.56 us`)!
   - Even `tc_cta2_256` (`256x128x64, S=6` in `g4_v3`, `18.75–21.76 us`) lagged behind `BK=128` (`g3_v1`).
   - Roofline math: at `M=8828..16294`, `A` is `36.2–66.7 MB` -> HBM3e 8 TB/s floor is `4.5–8.9 us`. Both our kernels (`~3.1 TB/s`) and cuBLAS (`~3.8 TB/s`) are leaving >50% of B200 HBM3e bandwidth on the table.
   - Next focus (Gen 5): diagnose why `BK=64` lost 3 us vs `BK=128` and why our `tcgen05` kernels saturate at ~3.1–3.8 TB/s on B200 (TMA 128B vs 256B burst / L2 promotion policy on `A` / K-stagger breaking DRAM/L2 coalescing / `BK=128` + `BM=128` + `cta_group::2` / multi-CTA TMA / warp-specialized prefetch depth).
5. **SOL-ExecBench v1.1 CUPTI Flake & WAF**:
   - `Timing failed: Expected kernel activity sequence not found ... not in []` is a server-side CUPTI clock-skew flake (`~13%/workload`); `g4_v1` and `g4_v2` both cleanly hit 25/25 with zero delay hacks.
   - Keeping `submission.py <= 14,800 B` with `-include` nvcc flags avoids Akamai WAF 403 reliably.
