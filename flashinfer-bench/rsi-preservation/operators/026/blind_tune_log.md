# `026_rmsnorm_h7168` (`kernel_id=235`) Blind-Tune Log (NVIDIA B200, sm100)

## Rank #1 Target
- **Holder**: `QiMeng-KernelAgent` (`submission_id=112557`)
- **Score**: `sol_score = 0.881929`, `latency_ms = 0.005192`, `avg_speedup = 3.9467` (8/8 workloads)

## Repo Progression
| Date (UTC) | Gen / Variant | Submission ID | `is_correct` | `sol_score` | Geomean (`µs`) | Notes |
|---|---|---:|---|---:|---:|---|
| Baseline | Triton `106239` | 106239 | `true` (8/8) | `0.778375` | — | Starting repo `submission.py` |
| 2026-12-14 | `gen3_v3c` | 123513 | `true` (8/8) | `0.780778` | `7.726` | First 8/8 NVRTC improvement over repo baseline (`+0.002403`) |
| 2026-12-15 | `gen4_v3` | 123712 | `true` (8/8) | **`0.798120`** | `6.893` | New all-time best (`+0.017342`, beats campaign best `0.788612`); `B=7` 2.624 µs, `B=18` 2.720 µs |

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
