# Blind-Tune Optimization Log: `021_rmsnorm_h128` (`kernel_id=230`, NVIDIA B200 `sm_100`)

## Target & Current Best
- **Rank #1 Target (ForgeKernel, sub `65331`)**: `sol_score = 0.768526`, geomean `latency_ms = 0.003267` (`3.267 us`), `fast_1 = 14/14`, `avg_speedup = 2.336x`.
- **Checked-in Baseline (Gen 0, sub `122671`)**: `sol_score = 0.653674`, geomean `latency_ms = 0.004641` (`4.641 us`), `fast_1 = 13/14`, `avg_speedup = 1.6443x`.
- **Current Best (Gen 8B `gen8b_gluon_hybrid_v8`, sub `124025`)**: **`sol_score = 0.663512` (`+0.009838`)**, geomean **`latency_ms = 0.004502` (`4.502 us`)**, `fast_1 = 13/14`, **`avg_speedup = 1.6950x`**, `is_correct = true`, `is_disqualified = false`.

---

## Gen 8B (`124025`, `gen8b_gluon_hybrid_v8`) — New Best (`0.663512`)

### Core Architectural Changes vs. Gen 0 Baseline (`122671`)
1. **Preserved Gluon zero-CUPTI-flake launcher & `warps >= 2` invariant**:
   - Kept `@gluon.jit(do_not_specialize=["batch"])` for `B <= 4096` with `eviction_policy="evict_last"` on weight loads (`W`) and deduplicated mid-batch layout (`rows=8, warps=2, vector=16` for `512 < B <= 4096` instead of `warps=4` which duplicated work across warps).
   - Strictly maintained `num_warps >= 2` on every Gluon launch (root cause of Gen 3/4 Gluon failures `122777`/`123370` was `num_warps=1`).
2. **256-bit `v8.u32` Packed Inline-PTX Streaming Kernel (`_packed`) for `B > 4096`**:
   - Adapted `022_rmsnorm_h512`'s B200-verified `gl.inline_asm_elementwise` `v8.u32` layout (`ROWS=32, WARPS=4, RPT=2`, `BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])`), reusing `W` (loaded via `ld.global.nc.L1::evict_last.v8.u32`) across 2 rows per thread.
   - Upgraded inner sum-of-squares accumulation to mixed-precision **`fma.rn.f32.bf16`** (`FHFMA`) with dual accumulators (`s0, s1`) to eliminate BF16->FP32 unpack instructions before FMA.
   - Added compile-time `FULL` (`batch % 32 == 0`) specialization to eliminate per-row store predication on aligned shapes.
3. **L2-Aware Store Eviction Split at `B = 131072`**:
   - For `4096 < B <= 131072` (`B = 49532` = 25.4 MB, `B = 65016` = 33.3 MB — both fit inside B200's 126 MB L2), used standard write-back `st.global.v8.u32` so outputs stay in L2 without triggering premature dirty writebacks during the timed kernel.
   - For `B > 131072` (`B = 396256` = 202.9 MB, `B = 520128` = 266.3 MB — exceed L2), used `st.global.L1::evict_first.v8.u32` paired with `ld.global.nc.L1::no_allocate.v8.u32` on `X`.
4. **Full Integrity & Edge-Case Safety**:
   - Added `F.rms_norm` fallback for `batch == 0`, non-2D, non-BF16, non-CUDA, or non-contiguous tensors, and `_rmsnorm` fallback when `(ptr_or & 31) != 0` or `batch` is not 32B-aligned.

### Per-Workload Comparison: Gen 0 (`122671`) vs. Gen 8B (`124025`)

| `batch_size` | Ref (`us`) | Gen 0 (`us`) | Gen 8B (`us`) | Delta (`us`) | Gen 8B Speedup | Gen 8B `sol_score` |
|---:|---:|---:|---:|---:|---:|---:|
| `4` | 3.680 | 2.320 | **2.256** | -0.064 | 1.6312x | 0.638629 |
| `24` | 3.712 | 2.336 | 2.368 | +0.032 | 1.5676x | 0.627273 |
| `32` | 3.712 | 2.336 | **2.336** | 0.000 | 1.5890x | 0.631098 |
| `136` | 3.840 | 2.646 | **2.608** | -0.038 | 1.4722x | 0.609031 |
| `192` | 3.712 | 2.688 | **2.624** | -0.064 | 1.4146x | 0.598266 |
| `256` | 3.648 | 2.799 | **2.672** | -0.127 | 1.3653x | 0.588406 |
| `316` | 3.648 | 2.834 | **2.688** | -0.146 | 1.3571x | 0.586705 |
| `1088` | 4.129 | 2.960 | 2.976 | +0.016 | 1.3873x | 0.594398 |
| `2048` | 4.977 | 3.040 | 3.088 | +0.048 | 1.6116x | 0.633661 |
| `2528` | 6.128 | 3.079 | 3.169 | +0.090 | 1.9336x | 0.682702 |
| `49532` | 24.064 | 7.632 | **6.928** | **-0.704** | **3.4734x** | **0.863174** |
| `65016` | 24.864 | 9.952 | **8.131** | **-1.821** | **3.0579x** | **0.854588** |
| `396256` | 32.736 | 33.440 | **33.056** | **-0.384** | 0.9903x | 0.486658 |
| `520128` | 95.697 | 42.754 | **42.241** | **-0.513** | **2.2655x** | **0.894585** |
| **Geomean** | — | **4.641** | **4.502** | **-0.139** | **1.6950x** | **0.663512** |

---

## Key Empirical B200 (`sm_100`) & Harness Lessons (Gen 0–8)
1. **Gluon/Triton Launcher vs. `cuda.bindings.driver` CUPTI Reliability**:
   - On `external-prod-b200-modal-1`, Triton/Gluon launches achieved **5/5 (100%) zero CUPTI activity drops** (`122671`, `122694`, `122725`, `122728`, `124025`), whereas raw NVRTC (`cuLaunchKernel`) and CuTe DSL (`cute.compile`) frequently suffered stochastic `Expected kernel activity sequence not found ... not in []` drops.
   - Furthermore, Gluon (`2.256 us` on `B=4`) beat NVRTC (`2.74–3.07 us`) by `0.5–0.8 us` on small batches.
2. **PDL Hurts Under Unsynchronized L2 Flush**:
   - `123393` (PDL) regressed vs. `123604` (no PDL) (`5.222 us` vs. `5.059 us`) because CTAs started early during the harness's L2 flush and stalled on `ACQBULK`, inflating CUPTI kernel duration.
3. **L2-Resident vs. HBM-Streaming Store Policy Split (`B = 131072` Boundary)**:
   - On B200 (126 MB L2), `49532` (25.4 MB) and `65016` (33.3 MB) benefit massively from standard L2 write-back stores (`6.928 us` / `8.131 us`, +0.7–1.8 us faster than baseline and +0.5–0.9 us faster than evicting stores).
   - Above 126 MB (`396256`, `520128`), streaming `L1::no_allocate` loads + `L1::evict_first` stores improved bandwidth to `6.14–6.30 TB/s`.
4. **Remaining Gaps to Rank #1 (`0.768526`, `3.267 us`)**:
   - `B = 396256` is only `0.32 us` away from beating ref (`32.736 us`) and unlocking `fast_1 = 14/14`! Adding `L2::cache_hint` (`createpolicy.fractional.L2::evict_first.b64`), higher ILP (`RPT=4`), and inline PTX `rsqrt.approx.ftz.f32` should push HBM bandwidth toward `6.8–7.2 TB/s`.
   - `B = 1088, 2048, 2528` regressed slightly in Gen 8B because they stayed on `_rmsnorm` instead of `_packed` (`v8.u32` + `FHFMA`). Moving `B > 512` (or `B > 256`) to a tuned `_packed` kernel (`RPT=1`, `ROWS=16`, `WARPS=2/4`) should cut `1088–2528` well below `2.8 us`.
   - `B = 4..316` (`2.26–2.69 us`) still dominates 50% of the geomean; reducing instruction count / warp overhead / using `rsqrt.approx.ftz.f32` + packed `FHFMA` inside Gluon is the key lever toward `< 2.0 us`.
