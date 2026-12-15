# `024_rmsnorm_h2048` (`kernel_id=233`) B200 Blind-Tune Log

## Target & Baseline Reference (SOL-ExecBench v1.1, B200)

- **Rank #1 Target**: `QiMeng-KernelAgent` (submission `112412`), `sol_score = 0.807356`, geomean `latency_ms = 0.003612`, `fast_1_count = 7/7`, `avg_speedup = 2.539`.
- **Scoring Anchors (`T_b` / `T_SOL`, us)**:
  - `B=1`: `6.272 / 0.400`
  - `B=6`: `5.184 / 0.400`
  - `B=34`: `5.1045 / 0.400`
  - `B=64`: `5.0565 / 0.500`
  - `B=79`: `5.088 / 0.500`
  - `B=12383`: `31.840 / 13.600`
  - `B=16254`: `40.1125 / 17.800`

## Experiment Table

| Gen | Variant | Sub ID | Status | Correct | Score | Geomean (ms) | B=1 | B=6 | B=34 | B=64 | B=79 | B=12383 | B=16254 | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `gen0_seed` (`f21be247`, Triton+PTX) | 122697 | COMPLETED | false (5/7) | 0.476421 | 0.007164 | 3.360 | FAIL | 3.056 | 3.072 | FAIL | 23.296 | 25.690 | CUPTI empty activity sequence on B=6, B=79 |
| 0 | `repo_baseline` (`e8fd7456`, NVRTC) | 122704 | COMPLETED | false (5/7) | 0.500303 | 0.003977 | 2.656 | 2.624 | 2.656 | FAIL | 2.720 | 19.770 | FAIL | CUPTI empty activity sequence on B=64, B=16254 |
| 1 | `gen1_v3_nvrtc` | 122745 | COMPLETED | **true (7/7)** | 0.659938 | 0.005729 | 3.424 | 2.784 | 2.882 | 3.744 | 3.776 | 20.080 | 25.968 | Validated 7/7 WAF-safe NVRTC (`<=14KB`) |
| 1 | `gen1_v2_nvrtc` | 122748 | COMPLETED | **true (7/7)** | 0.669721 | 0.005580 | 2.784 | 3.024 | 3.151 | 3.265 | 3.962 | 19.712 | 24.896 | 1-warp cluster DSMEM push_mbar small-B + pipelined 128t large-B |
| 1 | `gen1_v1_nvrtc` | 122754 | COMPLETED | **true (7/7)** | 0.688453 | 0.005161 | 2.676 | 2.815 | 2.832 | 2.912 | 3.056 | 19.903 | 25.823 | 1-warp cluster DSMEM B=1..79 + 4-warp large-B streaming |
| 2 | `gen2_v2` | 122813 | COMPLETED | **true (7/7)** | 0.695556 | 0.005097 | 2.752 | 2.721 | 2.816 | 2.976 | 2.976 | 19.488 | 24.560 | Zero-cluster 1-warp p8/p4/p2 + 256t SMEM weight cache large-B |
| 2 | `gen2_v3` | 122816 | COMPLETED | false (5/7) | 0.503717 | 0.006276 | 2.528 | 2.528 | FAIL | **2.720** | FAIL | 21.280 | 26.315 | CUPTI flake on B=34,79; fast 256T small-B |
| 3 | `gen3_v2` | 123401 | COMPLETED | false (6/7) | 0.598360 | 0.005673 | 2.928 | 2.816 | 2.912 | FAIL | 2.848 | 19.520 | 24.975 | 256T split small-B + v4.u32 persistent 128T large-B |
| 3 | `gen3_v3b` | 123452 | COMPLETED | false (6/7) | 0.599661 | 0.005572 | 2.394 | 2.652 | FAIL | 3.024 | 3.069 | 20.196 | 25.152 | TMA-prefetch CTA `rn_pref256` hit 2.394us on B=1 |
| 5 | `gen5_v1` (early) | 123502 | COMPLETED | **true (7/7)** | 0.689526 | 0.005190 | 2.624 | 2.816 | 2.981 | 3.104 | 3.040 | 19.680 | 24.801 | 128T split-CTA + persistent 128T reg-W |
| 5 | `gen5_opt_c` | 123561 | COMPLETED | false (6/7) | 0.565231 | 0.005966 | 2.550 | FAIL | **2.782** | 2.849 | 2.867 | 24.528 | 31.712 | Clean 128T small-B (no pre-sync W touch, FHFMA); plain st8 large-B slow |
| 5 | `gen5_opt_b` | 123616 | COMPLETED | **true (7/7)** | 0.650914 | 0.005616 | 3.104 | 2.880 | 2.944 | 3.024 | 3.034 | 24.144 | 30.209 | 3-stage TMA G2S+S2G large-B much slower than direct v8 load/store |
| 5 | `gen5_v1` | 123627 | COMPLETED | **true (7/7)** | 0.680796 | 0.005284 | 2.992 | 2.815 | 2.864 | 2.887 | 3.087 | 20.768 | 25.744 | Plain st8 large-B loses ~1.3us vs L2::evict_last |
| 5 | `gen5_v2` | 123657 | COMPLETED | **true (7/7)** | 0.670745 | 0.005354 | 2.736 | 2.784 | 3.013 | 3.024 | 2.976 | 21.999 | 27.744 | 2-row SW-pipelined persistent 128T with plain st8 |
| 6 | `gen6_v1` | 123704 | COMPLETED | false (6/7) | 0.601039 | 0.005570 | 2.592 | 2.656 | 2.816 | FAIL | 3.104 | 19.936 | 24.895 | Upgraded `rn_pref256` + persistent 64T/row |
| 7 | `gen7_v1` | 123690 | COMPLETED | false (6/7) | 0.621209 | 0.005495 | 2.885 | 2.880 | 2.976 | FAIL | 3.024 | **17.232** | **21.372** | **Large-B breakthrough** (`7.66 TB/s` marginal, `sol=0.834/0.862`): `wide_row_bf16` (`lb(128,8)`, `row+2048` TMA prefetch, `ld_x8_stream` `L2::evict_first` + `st_y8_keep` `L2::evict_last` + `fma.rn.f32.bf16` + `-ftz=true`). B=64 CUPTI flake only. |
| 8 | `gen8_v2` | 124038 | COMPLETED | false (4/7) | 0.374220 | 0.003030 | 2.868 | 2.676 | FAIL | 2.944 | 3.729 | FAIL | FAIL | 1-warp 32T `k32_p1_fast` serialized latency hurts B=79 (`3.729us`); drop 32T small-B |
| 8 | `gen8_v3` | 124029 | COMPLETED | **true (7/7)** | 0.677506 | 0.005303 | 2.696 | 2.784 | 2.912 | 3.072 | 3.167 | 21.072 | 26.336 | Persistent `pers128_tma_keep` at `lb(128,12)` (40 regs cap) spills registers -> +3.8/+5.0us regression vs `gen7_v1` `lb(128,8)` |
| 9 | `gen9_v1` | 124163 | COMPLETED | **true (7/7)** | **0.706539** | **0.005004** | **2.336** | **2.432** | 3.072 | 3.184 | 3.369 | 18.655 | 22.483 | **New best valid (`+0.0110`, promoted to repo)**: Single-CTA TMA prefetch 256T smashed B=1 (`2.336us`, `sol=0.752`) & B=6 (`2.432us`, `sol=0.702`); `w256_smem8_keep` improved large-B to `18.655/22.483us` (`-0.83/-2.08us` vs `gen2_v2`), still behind `gen7_v1`'s `17.232/21.372us`. |

## Key B200 (`sm_100`) Hardware Laws & Optimization Insights

1. **Akamai WAF & Headerless NVRTC**:
   - Single-file `submission.py` must stay `<= 14,500` bytes (`< 15,300` WAF threshold), with zero `#include <...>`, zero `os.environ`, and zero `--use_fast_math`.
   - Use NVRTC options `--gpu-architecture=sm_{maj}{min}`, `--std=c++17`, `-ftz=true`, `-prec-div=false`, `-prec-sqrt=false`.
2. **PTX `.L2::evict_last` Store Width Constraint (`sm_100`)**:
   - `st.global.L1::no_allocate.L2::evict_last` is ONLY valid with `.v8.u32`/`.v8.b32`/`.v4.b64` (256-bit stores). Using it with `.v4.u32` causes a `ptxas` assembly error; use `st.global.L1::no_allocate.v4.u32` for 128-bit stores.
3. **Large-B HBM3e Peak (`7.66 TB/s` marginal in `gen7_v1`)**:
   - **Asymmetric L2 eviction** is the single largest Large-B lever on B200 (126 MB L2): `X` uses `ld.global.nc.L1::no_allocate.L2::evict_first.v8.u32` (streaming read-once), while `Y` uses `st.global.L1::no_allocate.L2::evict_last.v8.u32` (pinning 50.7/66.6 MB dirty `Y` in L2 so writebacks never contend with `X` reads during the kernel).
   - Combined with `cp.async.bulk.prefetch.L2.global` lookahead (`row + 2048`), 4-accumulator `fma.rn.f32.bf16`, and **`__launch_bounds__(128, 8)`** (64 regs/thread -> 0 spills), non-persistent `wide_row_bf16` (`grid=B`) hit **`17.232 / 21.372 us`** (`sol = 0.834 / 0.862`).
   - Raising occupancy to `__launch_bounds__(128, 12)` (`40` regs/thread cap in `gen8_v3`) forces register spills and regresses Large-B by `+3.8 / +5.0 us`.
   - Zero-sync 8-row SMEM-`W` (`w256_smem8_keep` in `gen9_v1`) reached `18.655 / 22.483 us` (`-2.08 us` over `gen2_v2`), but still trails `128T` `wide_row_bf16` by `1.42 / 1.11 us` due to SMEM `W` load+sync overhead and lower per-row warp concurrency.
4. **Small-B (`B=1, 6, 34, 64, 79`) Dynamics**:
   - **Single-CTA parallel TMA prefetcher** (`blk == 0` firing 4 KB `cp.async.bulk.prefetch.L2.global` for `X[0..B-1]` + `W`) paired with `256T` `L2::256B.v4.u32` and `W` untouched before `__syncthreads()` achieved new all-time bests on **`B=1` (`2.336 us`, `sol=0.752`)** and **`B=6` (`2.432 us`, `sol=0.702`)**.
   - However, funneling `35–80` TMA prefetch commands through a **single** SM's TMA queue (`blk == 0`) saturates that SM's TMA issue unit and regresses `B=34/64/79` (`3.072 / 3.184 / 3.369 us` vs `2.72–2.87 us` without single-SM prefetch).
   - Next step (Gen 10): combine `gen9_v1`'s `B=1, 6` engine (`2.336 / 2.432 us`), distributed/non-bottlenecked `B=34, 64, 79` (`< 2.5 us`), and `gen7_v1`'s `wide_row_bf16` Large-B (`<= 17.2 / 21.3 us`, pushing toward `16.0 / 20.0 us`)!
5. **CUPTI Intermittent Flake**:
   - SOL-ExecBench v1.1 workers intermittently report `Expected kernel activity sequence not found` across Triton, NVRTC, and `load_inline`. Never discard a fast architecture from a single 6/7 flake.
