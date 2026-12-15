# Blind-Tuning Log — `019_mla_paged_prefill_causal_h16_ckv512_kpe64_ps1` (B200 / sm100)

- **Kernel ID**: `228`
- **Target**: Rank #1 (`mlp_enjoyer`: `sol_score = 0.992937`, geomean `latency_ms = 0.015986`, 38/38)
- **Previous Repo Baseline (`c18c0fe`)**: `sol_score = 0.970082`, 38/38
- **Current Verified Best (`gen6_v3`, `submission_id=124151`)**: **`sol_score = 0.979353`**, geomean `latency_ms = 0.038612` (`38.61 µs`), `is_correct=true`, `is_disqualified=false`, **38/38 PASSED** (`+0.009271` over baseline, `+0.001083` over `gen6_v2`).

---

## 1. Iteration History

| Gen / Variant | Sub ID | Correct | `sol_score` | Geomean (`µs`) | Passed | Key Architectural Changes & Findings |
|---|---:|---|---:|---:|---|---|
| Baseline `c18c0fe` | — | True | `0.970082` | — | 38/38 | Pure Triton seed |
| `gen0_v1` | `122828` | True | `0.937620` | `88.85` | 38/38 | Early Triton baseline |
| `gen2_v1` | `123373` | False | `0.943253` | `49.08` | 37/38 | Pure Triton regime-tuned (1 CUPTI flake) |
| `gen4_v1` | `123696` | False | `0.953149` (37-avg `0.978910`) | `34.68` | 37/38 | Cross-iter `BN=64, ST=2` Gluon Wide (`tot>=512`, `MARGIN=8.0`) + Split-KV `SP=2` PDL medium + `DIR=1` short (1 CUPTI flake) |
| `gen4_v2` | `123669` | False | `0.953804` (37-avg `0.979582`) | `34.43` | 37/38 | Cross-iter `BN=64, ST=2` Gluon Wide (`tot>=256`, `MARGIN=8.0`) + Split-KV `SP=2` PDL medium + `DIR=1` short (1 CUPTI flake on `q=6053`) |
| `gen5_v2r` | `124010` | True | `0.976036` | `43.47` | 38/38 | Same-iter `BN=64, ST=2` Gluon Wide (`tot>=128`) + `DIR=1 BN=64 w=8` short + `_short_1h` + unsplit `BM=32` medium |
| `gen5_v1b` | `124016` | False | `0.952742` (37-avg `0.978491`) | `39.07` | 37/38 | Unsplit `SP=1 BM=16 BN=64` medium won `64<K<=192` (`9.07–13.94 µs`, -10..24%) |
| `gen5_v3b` | `124026` | False | `0.929144` (36-avg `0.980763`) | `34.64` | 36/38 | Cross-iter `BN=32, ST=4` Gluon Wide beat `gen4_v2` on `wl25` (`7996 µs` vs `8050 µs`) and beat same-iter by 9%! |
| `gen6_v2` | `124096` | True | `0.978270` | `40.95` | 38/38 | Critical-path-hidden `_g_soft` (`wl25` `-6.3%`, `wl37` `-7.2%`) + `BK=2 evict_first` gather + `bf16`-resident `_short_1h` (`5.95 µs` on `K=5`) |
| **`gen6_v3`** | **`124151`** | **True** | **`0.979353`** | **`38.61`** | **38/38** | **New verified 38/38 best**: Cross-iter `BN=32, ST=4` + Critical-path-hidden `_gs` (`+1–3%` across all wide wls; confirms 1-CTA `BM=64` hits hard `~8.0 ms` floor on `wl25`, motivating Gen 7 2-CTA `BM=128` CUDA C++) |

---

## 2. Empirical B200 (sm100) Findings (`gen4_v2` vs `gen5_v2r` Per-Workload Analysis)

Direct head-to-head B200 measurements across 37 common workloads revealed **5 decisive hardware/compiler truths**:

1. **`DIR=1, BM=16, BN=64, num_warps=8` is a massive win on `32 < K <= 64` (-17% to -20%)**:
   - Halving registers/thread (from `w=4` ~224 regs/thread to `w=8` ~112 regs/thread) eliminated spilling:
     - `q=29, K=34`: `10.70 -> 8.74 µs` (`+0.0041`)
     - `q=33, K=34`: `10.61 -> 8.83 µs` (`+0.0036`)
     - `q=43, K=46`: `11.23 -> 9.06 µs` (`+0.0045`)
     - `q=58, K=60`: `11.71 -> 9.42 µs` (`+0.0047`)
2. **Lowering Gluon Wide `tcgen05` threshold to `tot >= 192` is a massive win (-11% to -29%)**:
   - `q=199, K=203`: `26.98 -> 24.13 µs` (`+0.0054`)
   - `q=287, K=288`: `34.91 -> 28.54 µs` (`+0.0114`)
   - `q=376, K=381`: `43.95 -> 31.90 µs` (`+0.0197`)
   - `q=473, K=491`: `47.14 -> 33.63 µs` (`+0.0057`)
   - However, at `q=138, B=4, K=151`, Gluon was slightly slower (`17.86 -> 20.77 µs`), establishing `tot >= 192` as the optimal crossover.
3. **Elementwise 1-head `_short_1h` ONLY beats Tensor Core `tl.dot` (`_prefill DIR=1`) at `K <= 8`**:
   - At `K <= 8` (`BN=8, w=2`): `q=3, K=5` improved `6.50 -> 6.26 µs`; `q=5, K=7` improved `6.66 -> 6.43 µs`.
   - At `K >= 12` (`BN=16/32` or `LOOP=True`): `_short_1h` was **1.3× to 3.9× slower** than `tl.dot` (`q=10 K=12`: `6.64 -> 12.16 µs`; `q=26 K=32`: `8.03 -> 31.10 µs`; `q=1 K=34`: `11.01 -> 22.29 µs`). On B200, Tensor Core `tl.dot` dominates fp32 elementwise FMA for all `K > 8`.
4. **Cross-iteration `QK[i]`/`soft[i-1]` overlap beats same-iteration `BN=64, ST=2` by 8–12%**:
   - `wl25 (q=16384)`: `8049.58 µs` (`gen4_v2` cross-iter) vs `8819.08 µs` (`gen5_v2` same-iter, `+9.6%` slower).
   - `wl37 (q=10870)`: `1997.39 µs` vs `2245.75 µs` (`+12.4%` slower).
   - `wl20 (q=3024)`: `299.70 µs` vs `335.13 µs` (`+11.8%` slower).
   - Serializing `_g_soft` between `QK[i]` and `PV[i]` on the critical path costs more than `ST=2` TMA serialization! Cross-iteration `BN=32, ST=4` (`gen5_v3b`, `gen6_v3`) or cross-iter `BN=64` with critical-path-hidden `_g_soft` is the right direction.
5. **Split-KV `SP=2` + PDL `_merge` beats unsplit `BM=32, BN=64` on Medium (`64 < K <= 192`) by 18–33%**:
   - `q=52, K=67`: `11.81 -> 13.95 µs`; `q=69, K=90`: `11.79 -> 14.34 µs`; `q=96, K=98`: `15.50 -> 19.94 µs`; `q=123, K=185`: `15.49 -> 20.53 µs`.
   - `bf16 par` on `SP=32` (`q=22, K=17759`) was also 13% slower (`41.58 -> 47.01 µs`) than `fp32 par`.
6. **Triton/Gluon JIT & Akamai WAF Rules**:
   - Never bind `-float("inf")` or `float("nan")` to module-level Python globals used inside `@triton.jit`/`@gluon.jit`; always inline them.
   - Never alias `gl.load`/`gl.arange` to module-level short names inside `@gluon.jit`.
   - Keep `submission.py <= 15,300` bytes and avoid `#include <...>`, `os.environ`, `--use_fast_math`.
