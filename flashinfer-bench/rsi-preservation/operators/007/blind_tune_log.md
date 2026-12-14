# `007_gemm_n4096_k4096` Blind-Tune Log (NVIDIA B200 `sm_100a`)

- **Kernel ID**: `216` (`007_gemm_n4096_k4096`, FP16 `A[M, 4096] @ B[4096, 4096]^T -> C[M, 4096]`, FP32 acc)
- **Rank #1 Target**: `ForgeKernel` (`#67783`), `sol_score = 0.624955`, `latency_ms = 0.012207` (`12.207 us`), `fast_1 = 40/43`, `avg_speedup = 1.3595x`

## Experiment Log

| Gen / Variant | Sub ID | Status | Timed | `is_correct` | `sol_score` | Geomean Latency | Key Observations |
|---|---|---|---|---|---|---|---|
| Baseline (`007`) | `#122683` | COMPLETED | 40/43 | `False` | `0.391445` | `20.654 us` | Missed `M=4, 35, 256` (CUPTI `not in []`); `M=1` `10.53 us`, `2..16` `12.9-13.1 us`, `70..128` `17.4-17.7 us`, `136..256` `20.8-21.3 us`, `8192` `209.02 us`. |
| `gen1_v4` | `#122714` | COMPLETED | 33/43 | `False` | `0.250246` | `28.848 us` | Pure Triton+Gluon 2-kernel Split-K: `M=1` ptxas error (`.cg`+`evict_first`), 9 Split-K workloads dropped CUPTI sequence (`2-kernel` hazard), Gluon `TN=128` regressed `M>256`. |
| `gen1_v6` | `#122735` | COMPLETED | 36/43 | `False` | `0.232613` | `33.231 us` | Pure Triton+Gluon single-kernel: 7 workloads dropped CUPTI `not in []` (`TensorDescriptor.from_tensor` host churn); `BN=32` too narrow for `tcgen05` (`30-39 us`). |
| **`gen1_v7`** | **`#122776`** | **COMPLETED** | **43/43** | **`True`** | **`0.316083`** | **`30.814 us`** | **First 43/43 full-coverage pass (`is_correct=True, is_disqualified=False`)!** NVRTC 256-bit GEMV (`M=1` `10.24 us`, `1.478x`, `sol=0.6552`), NVRTC Cluster-DSMEM Split-K (`2..8` `11.9-12.1 us`, `15..32` `13.2-14.7 us`), but `35..128` regressed (`22.6-37.1 us`) due to per-warp full-tile register pressure, `136..256` Triton `BN=32` (`39.8-40.1 us`), and `M>256` Gluon (`39.8/72.7/94.2/212.7 us`). |

## Verified B200 Hardware & Harness Lessons

1. **CUPTI Reliability**: Strictly 1 kernel launch per `run()` with C-level dispatch (`NVRTC` `cuLaunchKernel`/`cuLaunchKernelEx` or pre-compiled `CuTe DSL`) eliminates multi-kernel CUPTI sequence drops and minimizes `not in []` drops.
2. **Akamai WAF Constraints**: Keep `submission.py <= 14,500 bytes` (hard cliff near `15,300 B`); avoid `#include <...>`, `os.environ`, `--use_fast_math`, `--`, and `/* ... */`.
3. **Regime Targets to Beat Rank #1 (`12.207 us` geomean)**:
   - `M=1`: `< 7 us` (streaming 256-bit GEMV, `33.55 MB / 8 TB/s = 4.2 us` floor)
   - `M=2..64`: `7-10 us` (lean NVRTC Cluster-DSMEM or `tcgen05` Split-K without register spill)
   - `M=70..256`: `8-12 us` (`tcgen05` `CtaGroup.ONE`/`TWO` single-kernel Cluster-DSMEM Split-K)
   - `M=972, 2053, 2379, 8192`: `26 / 48 / 56 / 154 us` (`CuTe DSL CtaGroup.TWO (256, 256, 64)` `(2,2,1)` multicast persistent)
