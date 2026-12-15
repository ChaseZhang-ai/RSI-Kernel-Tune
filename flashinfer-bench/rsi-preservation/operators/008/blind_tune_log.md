# Blind-Tuning Log: `008_gemm_n4096_k14336` (`kernel_id=217`, NVIDIA B200 SM100)

## Rank #1 Target vs Verified Progress

| Milestone | Submission ID | Correct / Timed | `sol_score` | Geomean Latency | `fast_1` | Avg Speedup | Key Architecture |
|---|---|---:|---:|---:|---:|---:|---|
| Previous Best Verified | `107453` | `True` (43/43) | `0.303160` | — | — | — | Preserved baseline (`4b96bdc2`) |
| **Gen 8 V3 (New Best Verified)** | **`124152`** | **`True` (43/43, 0 drops)** | **`0.397450`** | **`64.26 µs`** | **`10/43`** | **`0.7294×`** | Zero-cluster `LDG.256 + mma.sync` (`M=1..128`) + 1-Wave `CARVEOUT=100` Wide-N `256×256` `ST=6` `SK=4` `tcgen05` (`M=129..256`) + Persistent `256×256` 2SM (`M>256`) |
| Rank #1 Target (`Golden Bridge`) | `77722` | `True` (43/43) | `0.714780` | `30.39 µs` | `43/43` | `1.5423×` | Target to beat |

---

## Gen 8 V3 (`124152`) Per-Workload B200 Measurements

| M Regime | Workloads | Measured Latency (µs) | Baseline `T_b` (µs) | Speedup vs `T_b` | Kernel Path |
|---|---:|---:|---:|---:|---|
| `M=1` | 1 | `29.57` | `35.52` | `1.201×` | `g32`: Interleaved `NR=2` `LDG.256` GEMV (`grid=2048`) |
| `M=2, 4, 7, 8` | 4 | `29.81–31.50` | `33.46–35.49` | **`1.062–1.191×`** | `k8`: Zero-cluster `BN=16, SK=4` `LDG.256 + mma.sync` (**0.0 µs `M=2,4` cliff!**) |
| `M=15, 16` | 2 | `42.86–42.93` | `33.50–33.90` | `0.780–0.791×` | `k16`: `BN=16, SK=4` `LDG.256 + mma.sync` |
| `M=24, 32` | 2 | `88.03–89.92` | `33.71–33.82` | `0.375–0.384×` | `k32`: `BN=16, SK=4` (regression — too much work per CTA / register pressure) |
| `M=35..64` | 5 | `56.93–63.99` | `36.13–36.58` | `0.565–0.635×` | `k64`: 256-thr `BN=32, SK=4` `LDG.256 + mma.sync` |
| `M=70..128` | 9 | `89.02–109.47` | `37.19–42.02` | `0.362–0.443×` | `k128`: 256-thr `BN=32, SK=4` (compute/register-bound — `tcgen05` wins decisively here) |
| **`M=136..256`** | **16** | **`47.33–48.30`** | `40.46–52.02` | **`0.840–1.090×`** | **`c4`: 1-Wave `CARVEOUT=100` Wide-N `256×256` `ST=6` `SK=4` `tcgen05`** (beats `T_b` on `M=192,200,232,240,248`; **-30 µs** vs `gen6_v1`, **-47 µs** vs `gen5_v3`!) |
| `M=972, 2053, 2379` | 3 | `106.81 / 200.65 / 231.87` | `99.47 / 173.55 / 221.62` | `0.865–0.956×` | `tl` (`M=972, 2053`), `torch.matmul` (`M=2379`) |
| **`M=8192`** | **1** | **`644.46`** | `672.37` | **`1.043×`** | **`tl`: Persistent 2SM `256×256` `tcgen05` (`CARVEOUT=100`, `L2_256B`)** |

---

## Key B200 (SM100) Hardware & Tuning Lessons Learned (Gens 5–8)

1. **TMA `M <= 4` OOB Serialization Cliff (+7 to +21.5 µs)**:
   - Encoding `tmA` with `boxDim=(64, 128), SWIZZLE_128B, OOB_FILL_ZERO` when `M <= 4` causes `+10.8 µs/wave` serialization across 128–296 CTAs (`gen6_v1`: `62.78 µs` at `M=2` vs `41.50 µs` at `M=7`; `gen6_v2`: `75.58 µs` vs `53.90 µs`).
   - Replacing TMA with zero-cluster `LDG.256 + mma.sync` for `M=2..8` completely eliminates the cliff (`29.81–31.50 µs` flat, `1.06–1.19×` faster than `T_b`).
2. **Mandatory `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100` on SM100**:
   - Without explicitly setting `CARVEOUT = 100` (`CU_SHAREDMEM_CARVEOUT_MAX_SHARED`), SM100 defaults to a `100 KiB` carveout and silently drops `98–99 KiB` dynamic-SMEM kernels from `2 CTAs/SM` down to `1 CTA/SM` (forcing 2 full waves: `gen6_v2` `53.9 µs = 2×27 µs`, `84.0 µs = 2×42 µs`).
3. **Wide-N `BN=256` + `CARVEOUT=100` + Coalesced 256-bit Guarded FP32 `WS` + TMA `L2_256B` + `.L2::cache_hint`**:
   - Narrow `BN=64/128` doubled `A` TMA traffic to `235 MB` (`2× B`), and uncoalesced `WS` (`256/512 B` lane stride in `gen6_v1`) caused a `+0.112 µs/row` linear latency penalty.
   - Switching `M=136..256` to Wide-N `256×256` 2SM `tcgen05` (`ST=6`, `CARVEOUT=100`, `L2_256B` at `cuTensorMapEncodeTiled` arg 11 / `oobFill=0` at arg 12, `evict_first` on `B` / `evict_last` on `A`, coalesced `st.global.v8.b32` / `ld.global.cg.v8.b32` `WS` with `m0 + row < M` dead-row guard) cut `M=136..256` from `77–95 µs` down to **`47.33–48.30 µs`**.
4. **`LDG.256 + mma.sync` vs `tcgen05` Crossover**:
   - `LDG.256 + mma.sync` wins decisively at `M=1..8` (`29.6–31.5 µs`, `1.06–1.20×`), but `BN=16` / `256`-thread `BN=32` `mma.sync` degrades sharply at `M >= 15` (`42.9 -> 109.5 µs`) due to register/compute saturation.
   - Next step: Inspect `gen8_v1` (`124161`) and `gen8_v2` (`124164`) Wide-N `tcgen05` timings for `M=33..256`, combine the fastest `M=1..8` (`LDG.256`), `M=15..128`, `M=136..256`, and `M>256` (`tl_hsk`) paths, and push `M=1..256` below `25 µs` to overtake Rank #1 (`0.71478`).
5. **Local `nvcc -arch=sm_100a --ptxas-options=-v` Pre-Flight Verification**:
   - Extracting `_CUDA` via `ast.parse` and compiling locally with `nvcc -arch=sm_100a -std=c++17 -cubin --ptxas-options=-v` guarantees 0 syntax/PTX errors, 0 register spills, and exact register-to-occupancy verification before every submission.
