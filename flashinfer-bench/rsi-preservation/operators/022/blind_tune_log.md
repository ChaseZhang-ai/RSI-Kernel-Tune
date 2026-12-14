# `022_rmsnorm_h512` Blind-Tune Experiment Log (NVIDIA B200 v1.1, `kernel_id=231`)

**Target**: Rank #1 on SOL-ExecBench B200 (`QiMeng-KernelAgent`, `submission_id=112437`, `sol_score=0.761979`, `latency_ms=0.002399`, `8/8` timed, `avg_speedup=2.4995x`).

## Baseline History
- `106855` (`8433d9cf`, Triton): `0.495198` SOL (`8/8` timed, previous full-coverage best)
- `106596` (`42cf95e2`, Gluon hybrid): `0.510111` SOL (`6/8` timed; 2 workloads missing CUPTI timing activity)

## Gen 1 — Pure-NVRTC CUDA Architecture Exploration (`M0 + M1/M2`)

Replaced Triton/Gluon completely with header-free NVRTC CUDA (`cuda.bindings.driver, nvrtc`) + pure-CUDA `fallback_strided`, eliminating `triton` import overhead and Gluon/fbtriton runtime failures.

| Variant | Submission ID | Correct / Timed | Geomean (ms) | SOL Score | B=1 (µs) | B=7 (µs) | B=18 (µs) | B=32 (µs) | B=64 (µs) | B=539 (µs) | B=11949 (µs) | B=14521 (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen1_v1` | `122678` | `true` (`8/8`) | `0.003649` | `0.646647` | 2.768 | 2.720 | 2.901 | 2.880 | 2.912 | 3.152 | 6.886 | 7.904 |
| **`gen1_v2`** | **`122676`** | **`true` (`8/8`)** | **`0.003552`** | **`0.654216`** | **2.624** | **2.624** | 2.816 | **2.784** | 2.831 | **3.104** | 6.912 | 7.732 |
| `gen1_v3` | `122680` | `false` (`6/8`) | `0.003828` | `0.505052` | *err* | 2.864 | **2.720** | 2.791 | **2.736** | *err* | **6.848** | **7.730** |

### Gen 1 Findings & B200 Hardware Takeaways
1. **Pure NVRTC CUDA works reliably on B200 (`0.495198` -> `0.654216`, +0.159 SOL)**: `gen1_v2` passed all 8 workloads cleanly and improved every regime.
2. **Small batches (`B <= 64`)**:
   - `gen1_v2` (`small_2warp_mixed`, 64 threads, `v4.u32`, `22` regs) beat `gen1_v1` (`small_1warp`, 32 threads, `v8.u32`, `34` regs) on all 5 small workloads (`2.624` vs `2.768` at `B=1`), showing that splitting across 2 SMSPs with 128-bit loads outweighs zero-barrier overhead, and `fma.rn.f32.bf16` zero-widening is faster than integer widening.
   - `gen1_v3` (`small_4warp`, 128 threads, `v2.u32`) beat `v2` at `B=18` (`2.720` vs `2.816`) and `B=64` (`2.736` vs `2.831`), though slower at `B=7` (`2.864` vs `2.624`). `v3` hit transient CUPTI activity misses (`Expected kernel activity sequence not found ... not in []`) on `B=1` (iter 0) and `B=539` (iter 48).
3. **Large batches (`B=11949, 14521`)**:
   - `gen1_v3` (`large_direct_2row_prefetch` with `cp.async.bulk.prefetch.L2.global`) achieved the fastest times (`6.848 / 7.730 µs`), beating `v1`'s `cur/nxt` pipeline (`6.886 / 7.904 µs`) and `v2`'s 64-warp persistent kernel (`6.912 / 7.732 µs`).
4. **Remaining gap to Rank #1 (`2.399 µs` geomean, `0.761979` SOL)**:
   - Even combining Gen 1 per-workload winners gives ~`3.49 µs` geomean, still ~`1.1 µs` slower than Rank #1. Next generation must target radical reductions in both small-batch cold-L2 latency (`2.62 µs -> <2.0 µs`) and large-batch HBM efficiency (`6.85/7.73 µs -> <5.5/6.2 µs`).
