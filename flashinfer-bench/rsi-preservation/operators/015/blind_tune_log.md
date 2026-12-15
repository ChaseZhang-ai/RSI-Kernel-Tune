# Blind-Tune Optimization Log — `015_gqa_paged_prefill_causal_h32_kv8_d128_ps1` (B200 sm100, kernel_id=224)

## Target & Current Best
- **Rank #1 Target**: `submission_id=77831` (`LoongSage @ baidu-baige`), `sol_score = 0.992423`, `latency_ms = 0.003516` (`3.516 us` geomean), `38/38`, `avg_speedup = 155.51x`.
- **Previous Repo Baseline (`official-feedback.json`)**: Triton implementation; no full 38/38 B200 pass (`best_full_b200_sol = null`; best incomplete `106734`: 37/38, `sol_score = 0.955312`).
- **New Verified Best (`gen6_v1`, `submission_id=124004`)**:
  - `is_correct = True`, `is_disqualified = False`, **`38/38` workloads passed**
  - **`sol_score = 0.972856`**, `latency_ms = 0.012192` (`12.192 us` geomean)

---

## Experiment History & B200 Results

| Gen / Variant | Sub ID | Backend / Build | Correct | Timed | `sol_score` | Geomean (us) | Key Findings |
|---|---|---|---|---:|---:|---:|---|
| `gen4_v1` | `123594` | `nvcc --shared` (static cudart) | 38/38 | 25/38 | 0.641405 | 11.08 | 13 CUPTI `not in []` drops from static `libcudart_static.a` |
| `gen4_v2` | `123596` | `nvcc --shared` (static cudart) | 38/38 | 35/38 | 0.894438 | 13.17 | 1D TMA zero-fill + 4-row HMMA + PDL split-KV; 3 CUPTI drops |
| `gen5_v1` | `123708` | `torch.utils.cpp_extension.load_inline` | 0/38 | 0/38 | 0.000000 | - | GPU server blocks `load_inline` ("Native extension build/load helpers are not permitted") |
| **`gen6_v1`** | **`124004`** | **`nvcc --shared -cudart=shared`** | **38/38** | **38/38** | **0.972856** | **12.19** | **First full 38/38 pass!** `-cudart=shared` + rpath fixed CUPTI drops; low-reg (`<=128`) Q-reload HMMA + 8-warp `wl1` (`11.84 -> 8.58 us`) |
| `gen6_v2` | `123993` | `nvcc --shared` (static cudart) | 38/38 | 36/38 | 0.924725 | 11.56 | 2 CUPTI drops (no `-cudart=shared`). Huge wins: `wl37` `155.79 -> 58.82 us` (2.65x via 32-split atomic 2-row SIMT), `wl16` (`tq=16384`) `35.17 -> 26.59 us` (`L2::evict_first` > TMA), tiny workloads `5.4 -> 3.9–4.3 us` |
| `gen7_v3` | `124065` | Pure Triton (`@triton.jit`) | 37/38 | 34/38 | pending | pending | 3 CUPTI drops on `_fused`, Triton tuple-unpack syntax error on `wl37` |
| `gen7_v2` | `124116` | `nvcc --shared -cudart=shared` (PDL 2-kernel) | 38/38 | 36/38 | pending (`05:30Z`) | pending | 0 CUPTI drops on all single-kernel paths + `wl37`; 2 CUPTI sequence drops on 2-kernel PDL `zk+ak` |
| `gen7_v1` | `124146` | `nvcc --shared -cudart=shared` (single-launch, 0 spills) | 38/38 | 37/38 | pending (`05:40Z`) | pending | 38/38 correct, 37/38 timed (1 random CUPTI drop on `tq=42, nkv=3`) |

---

## Per-Workload B200 Comparison (`gen4_v2` vs `gen6_v1` vs `gen6_v2`)

| Workload Bucket | Representative Workloads | `gen4_v2` (`123596`) | `gen6_v1` (`124004`, 38/38) | `gen6_v2` (`123993`, 36/38) | Key Takeaway |
|---|---|---:|---:|---:|---|
| Tiny `nr=1, nkv<=4` | `tq=30/34, nkv=1`; `tq=16, nkv=3`; `tq=5, nkv=2` | 4.16–5.34 us | 4.21–5.47 us | **3.92–4.22 us** | Eliminating TMA smem zero + sync saves ~1.2 us on tiny workloads |
| Tiny `nr>1, nkv=7..13` | `tq=202, nkv=7`; `tq=134, nkv=10`; `tq=70, nkv=13` | 7.71–8.22 us | 7.94–8.91 us | **4.54–5.89 us** | `gen6_v1` routed `nkv>4` to heavy HMMA; `gen6_v2` tiny SIMT is ~1.7x faster |
| `wl01` (`tq=1, nkv=34`) | `nr=1, tq=1, nkv=34` | 11.84 us | **8.58 us** | 9.33 us | Dedicated 8-warp `wl1_k` saves ~3.3 us vs 4-row HMMA |
| Large empty-dominated | `tq=16384, nkv=3` (`136 MB`) | 35.02 us | 35.17 us | **26.59 us** | `L2::evict_first` 256-bit `STG` beats 1D TMA bulk store by 32% (`5.04` vs `3.83 TB/s`) |
| Large multi-req (`tq>5000`) | `tq=13515, nr=28`; `tq=10749, nr=52`; `tq=8298, nr=41` | 30.48 / 34.42 / 30.77 us | 30.83 / 30.27 / **25.12 us** | **28.57 / 29.54** / 29.24 us | Still occupancy-starved (need 32–64 warps/SM empty fill + 0-smem `fast_k`) |
| Long-KV `wl37` | `nr=17, tq=3478, nkv=2560` | 184.18 us | 155.79 us | **58.82 us** | `gen6_v1` only split `act<=64` & used `BQ=4` HMMA; `gen6_v2` 32-split 2-row SIMT was 2.65x faster; Gen 7 `BQ=16, BN=64` Split-M HMMA targets `<30 us` |

---

## Key B200 Hardware & Platform Rules Distilled
1. **CUPTI Reliability (`-cudart=shared` + Single-Launch)**:
   - `nvcc --shared` without `-cudart=shared` statically links `libcudart_static.a`, creating an isolated CUDA runtime that causes frequent CUPTI `Expected kernel activity sequence not found ... not in []` failures.
   - Compiling with `nvcc --shared -cudart=shared -Xlinker=-rpath,<cuda_lib64>` shares PyTorch's `libcudart.so` and achieved **38/38** on `124004` and **37/38** on `124146`.
   - 2-kernel PDL (`zk + ak` overlapping) can trigger CUPTI sequence mismatches (`['zk', 'ak'] not in ['ak']`), so single-launch fused kernels are strongly preferred for 38/38 reliability.
2. **Workload Structure Invariant**:
   - On 36/38 workloads (all except `wl01` `tq=1, nkv=34` and `wl37` `nkv=2560`), average KV length per request is `nkv / nr <= 3.6`. Routing multi-request short-KV workloads to HMMA starves occupancy for empty-row zero-fill.
3. **Empty-Fill Bandwidth**:
   - 1D TMA bulk store in `gen6_v1` capped at `~3.8 TB/s` (`35.17 us` on `136 MB`), whereas `st.global.L1::evict_first.L2::cache_hint.v8.b32` with `createpolicy.fractional.L2::evict_first.b64` reached `5.04 TB/s` (`26.59 us`) even at limited CTA count. Full-grid low-register (`<=64` regs, 8 CTAs/SM) vectorized stores target `>7.5 TB/s` (`~17 us` on `136 MB`).
4. **WAF & Build Constraints**:
   - `torch.utils.cpp_extension.load_inline` is blocked on the GPU server.
   - Keep `submission.py <= 15,000` bytes (under 15,300 B Akamai WAF ceiling), zero `#include <...>`, zero `os.environ`/`os.getenv`, zero `--use_fast_math`.
