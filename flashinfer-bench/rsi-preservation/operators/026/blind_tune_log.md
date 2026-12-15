# `026_rmsnorm_h7168` (`kernel_id=235`) Blind-Tune Log (NVIDIA B200, sm100)

## Rank #1 Target
- **Holder**: `QiMeng-KernelAgent` (`submission_id=112557`)
- **Score**: `sol_score = 0.881929`, `latency_ms = 0.005192`, `avg_speedup = 3.9467` (8/8 workloads)

## Repo Progression
| Date (UTC) | Gen / Variant | Submission ID | `is_correct` | `sol_score` | Geomean (`µs`) | Notes |
|---|---|---:|---|---:|---:|---|
| Baseline | Triton `106239` | 106239 | `true` (8/8) | `0.778375` | — | Starting repo `submission.py` |
| 2026-12-14 | `gen3_v3c` | 123513 | `true` (8/8) | `0.780778` | `7.726` | First 8/8 NVRTC improvement over repo baseline (`+0.002403`) |
| 2026-12-15 | `gen4_v3` | 123712 | `true` (8/8) | `0.798120` | `6.893` | Beat campaign best `0.788612`; `B=7` 2.624 µs, `B=18` 2.720 µs |
| 2026-12-15 | `gen5_v1` | 124048 | `true` (8/8) | `0.805308` | `6.628` | `+0.007188`; `B=64` 2.991 µs, `B=32` 2.800 µs |
| 2026-12-15 | `gen6_v2` | 124110 | `true` (8/8) | `0.808145` | `6.814` | `B=539` NEW BEST `5.568 µs` (`0.7719` SOL, `med_448_p1_clean`) |
| 2026-12-15 | `gen6_v3` | 124109 | `true` (8/8) | **`0.815058`** | **`6.557`** | New all-time best (`+0.009750`); `B=7` 2.593 µs, `B=64` 2.944 µs, `pipe2_224_rev` 54.50/64.90 µs |

## Per-Workload B200 Telemetry (Gen 4 – Gen 5)
| Workload `B` | `gen4_v1` (123643) | `gen4_v2` (123688) | `gen4_v3` (123712) | `gen5_v1` (124048) | `gen5_v2` (124030) | Best Observed (`µs` / SOL) |
|---:|---:|---:|---:|---:|---:|---|
| `1` | **2.384** | 2.560 | 2.432 | 2.432 | 2.785 | **2.384** / 0.8715 |
| `7` | 2.752 | — | **2.624** | 2.660 | — | **2.624** / 0.8512 |
| `18` | — | 2.896 | **2.720** | 2.767 | 2.880 | **2.720** / 0.8367 |
| `32` | 3.200 | 2.944 | 2.944 | **2.800** | 2.912 | **2.800** / 0.8326 |
| `64` | 3.350 | 3.072 | 3.264 | **2.991** | 3.104 | **2.991** / 0.8250 |
| `539` | 7.919 | 7.024 | 8.259 | 6.400 | 5.824 | **5.728** / 0.7631 (`gen2_v2`) |
| `11949` | 56.033 | 68.208 | 55.691 | 57.199 | **54.019** | **54.019** / 0.8010 |
| `14521` | — | 81.232 | 66.463 | 67.839 | **64.159** | **64.159** / 0.8122 |

## Per-Workload B200 Telemetry (Gen 1 – Gen 3)
| Workload `B` | `gen2_v1` (122758) | `gen2_v2` (122764/67) | `gen2_v3` (122752) | `gen3_v1` (123377/403) | `gen3_v2` (123395) | `gen3_v3c` (123513) | Best Observed (`µs` / SOL) |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | 2.448 | **2.384** | 2.720 | 2.816 | 3.392 | 3.089 | **2.384** / 0.8715 |
| `7` | 2.784 | **2.657** | 2.784 | 2.716 | 3.520 | 3.584 | **2.657** / 0.8493 |
| `18` | — | 2.976 | — | **2.940** | 3.456 | 3.244 | **2.940** / 0.8233 |
| `32` | 2.934 | **2.800** | 2.912 | 3.008 | 3.520 | 3.461 | **2.800** / 0.8326 |
| `64` | **3.104** | 3.264 | **3.104** | 3.168 | 3.632 | 3.651 | **3.104** / 0.8182 |
| `539` | — | **5.728** | 5.888 | 5.920 | 5.903 | 7.586 | **5.728** / 0.7631 |
| `11949` | **54.752** | 55.148 | 60.031 | 55.680 | 80.287 | 55.445 | **54.752** / 0.7881 |
| `14521` | — | **65.936** | 71.791 | 66.291 | 96.287 | 66.530 | **65.936** / 0.7846 |

## Key B200 (`sm100`) Engineering Takeaways (Gen 1 – Gen 3)
1. **PTX Legalization (`sm_100`)**: `.L2::evict_first` is valid ONLY on 256-bit (`.v8.u32` / `.v4.u64`) loads/stores, NEVER on 128-bit `.v4.u32` (ptxas error in `123482`).
2. **CTA Reduction**: Replacing 1-`LDS.128` + warp-shuffle `rcta` with multi-`asm volatile("ld.shared.v4.f32")` loops (`gen3_v2`, `gen3_v3c`) adds `+0.5–1.0 µs` on small batches due to serialized `LDS.128 -> FADD` chains.
3. **Small Batches (`B = 1..64`)**: `Parts > 1` CTA replication + GPC cluster + `PDL=1` beats `Parts=1` (`2.38–2.80 µs` vs `3.24–3.65 µs`).
4. **Medium (`B = 539`)**: Large cluster (`cl=7` on `448t` in `123513`) causes severe wave fragmentation (`7.586 µs` vs `5.728 µs`). Single-wave `128t Parts=1` and `224t Parts=2 cl=2` are tested in Gen 4.
5. **Large (`B = 11949, 14521`)**: Plain `cuLaunchKernel` (`PDL=0`) + `FHFMA` (`fma.rn.f32.bf16`) + `L2::128B` beats `PDL=1` + `fma.rn.f32x2` + `L2::256B` by `0.6–0.9 µs`. Persistent `448t` (`gen4_v2`: `68.2 / 81.2 µs`) eliminated spills vs `gen3_v2` (`80.3 / 96.3 µs`) but remains ~14 µs slower than 1-row/CTA (`54.75 / 65.94 µs`).
6. **Gen 4 Takeaways (`123688` `gen4_v2`, `123712` `gen4_v3`)**:
   - Wide GPC cluster (`cl=8`, `Parts=4`, `448t`, dual `x+w` prefetch, 1-`LDS` `rcta`) achieved new all-time bests on **`B=7` (`2.624 µs` / `0.8512`)**, **`B=18` (`2.720 µs` / `0.8367`)**, and **`B=64` (`3.072 µs` / `0.8201`)**.
   - `__launch_bounds__(224, 8)` on `med_224_p2` (`gen4_v3`) forced a 32-reg cap and spilled registers (`B=539: 8.259 µs` vs `5.728 µs` without `lb=8`).
   - `cl=7` on `B=539` (`gen3_v3c: 7.586 µs`, `gen4_v2: 7.024 µs`) is consistently harmful.
7. **Gen 5 Breakthrough Takeaways (`124048` `gen5_v1`, `124030` `gen5_v2`)**:
   - **Large (`B=11949, 14521`)**: Removing `L2::evict_first` from stores (`st.global.L1::no_allocate.v8.b32`) + removing `.L2::128B` from streaming `x` loads + 4-op `norm_word_mixed` + `rsqrt.approx.ftz.f32` + `-ftz=true -prec-div=false -prec-sqrt=false` in `large_224_clean` (`gen5_v2`) smashed all previous records: **`B=11949: 54.019 µs (0.8010 SOL)`** (`-0.733 µs`) and **`B=14521: 64.159 µs (0.8122 SOL)`** (`-1.777 µs`, `+0.0276` SOL!).
   - **`pipe2_448_rev` (`gen5_v1`)** was `+3.2–3.7 µs` slower than 1-row `large_224_clean` (`57.20 / 67.84 µs` vs `54.02 / 64.16 µs`), confirming 2-row 448t register/barrier overhead hurts HBM3e throughput vs lean 1-row `224t`.
   - **Medium (`B=539`)**: Deduplicating pre-wait `x`/`w` prefetch recovered `med_224_p1_clean` to `5.824 µs` (`0.7579`) vs `med_128_clean` `6.400 µs` (`0.7283`) and Gen 4's `7.0–8.3 µs`.
   - **Small (`B=1..64`)**: Wide GPC cluster (`sm=49152`) strictly beats cluster-free (`cl=1, sm=0`) across all small batches (`B=1`: `2.432` vs `2.785 µs`, `B=64`: **`2.991 µs` / `0.8250` NEW BEST** vs `3.104 µs`).
8. **Gen 6 Takeaways (`124109` `gen6_v3`, `124110` `gen6_v2`, `124115` `gen6_v1`)**:
   - **Small (`B=1..64`)**: Pure `224t` wide-cluster + exit `PDL_L` (`gen6_v3`) set new records on **`B=7` (`2.593 µs` / `0.8530`)** and **`B=64` (`2.944 µs` / `0.8279`)**; post-`rcta` `PDL_L` (`gen6_v1`) set new records on **`B=18` (`2.704 µs` / `0.8377`)** and **`B=32` (`2.767 µs` / `0.8345`)**. Meanwhile `small896_p1` (`grid=B`, `gen6_v2`) regressed `B=18/32/64` to `3.17–3.39 µs`, proving `Parts > 1` wide-cluster is strictly superior.
   - **Medium (`B=539`)**: **`med_448_p1_clean`** (`448t`, 1-wave at 4 CTAs/SM, `cl=1, sm=0, PDL=1`, `gen6_v2`) set a **new all-time best `5.568 µs` (`0.7719` SOL)**, beating `med_224_p1_clean` (`5.824 µs`), `med_pipe2_448` (`6.543 µs`), and `med_224_p2_nocluster` (`6.800 µs`).
   - **Large (`B=11949, 14521`)**: `pipe2_224_rev` (`54.495 / 64.895 µs`) beat `large_448_clean` (`55.424 / 66.008 µs`) and `pipe4_448_rev` (`77.360 µs`, register spill), while 1-row `large_224_clean` (`54.019 / 64.159 µs`) remains the fastest large kernel.
