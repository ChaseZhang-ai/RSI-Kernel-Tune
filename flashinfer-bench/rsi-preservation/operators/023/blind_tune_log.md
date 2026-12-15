# Blind Tuning Log: `023_rmsnorm_h1536` (kernel_id=232, NVIDIA B200 v1.1)

## Target
- **Leaderboard Rank #1**: Submission `78344` ("Golden Bridge") — `sol_score=0.891365`, `latency_ms=0.003177`, `avg_speedup=5.0153`, `8/8`.
- **Starting Repo Baseline**: Submission `106230` — `sol_score=0.829062`, `8/8`.

## Generation 1 Results

| Candidate | Sub ID | Status | SOL Score | Geo Latency (ms) | Avg Speedup | bs=1 (us) | bs=7 (us) | bs=18 (us) | bs=32 (us) | bs=64 (us) | bs=539 (us) | bs=11949 (us) | bs=14521 (us) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 106230 | COMPLETED | 0.829062 | — | — | — | — | — | — | — | — | — | — |
| `gen1_v1` | 122771 | COMPLETED | 0.812875 | 0.004814 | 3.3091x | 3.072 | 3.008 | 3.216 | 3.239 | 3.216 | 3.568 | **14.953** | **17.472** |
| `gen1_v2` | 122755 | RUNTIME_ERROR | — | — | — | — | — | — | — | — | — | — | — |
| `gen1_v3` | 122774 | COMPLETED | 0.830380 | 0.004340 | 3.6713x | **2.304** | **2.435** | **2.624** | **2.752** | 2.912 | 3.521 | 16.192 | 18.700 |
| `gen3_v1` | 123386 | RUNTIME_ERROR | — | — | — | — | — | — | — | — | — | — | — |
| `gen3_v3` | 123397 | RUNTIME_ERROR | — | — | — | — | — | — | — | — | — | — | — |
| `gen3_v3b` | 123544 | COMPLETED | 0.836675 | 0.004305 | 3.7011x | 2.720 | 2.704 | 2.806 | 2.752 | 2.848 | 3.360 | **13.567** | **15.983** |
| `gen3_v1b` | 123573 | COMPLETED | 0.842936 | 0.004129 | 3.8588x | 2.511 | 2.464 | 2.497 | 2.670 | 2.688 | **3.184** | 14.304 | 16.720 |
| `gen3_v2b` | 123607 | COMPLETED | 0.815842 | 0.004741 | 3.3601x | 3.104 | 2.961 | 3.008 | 3.040 | 3.040 | 3.776 | 14.880 | 17.792 |
| `gen4_v1b` | 124020 | COMPLETED | 0.841404 | **0.004088** | **3.8970x** | **2.288** | **2.208** | **2.400** | **2.498** | 2.615 | 3.328 | 15.864 | 18.656 |
| `gen4_v2b` | 123998 | COMPLETED | 0.823847 | 0.004505 | 3.5366x | 2.704 | 2.784 | 2.848 | 2.847 | 2.912 | 3.201 | 15.936 | 18.704 |
| `gen4_v3b` | 123999 | **NEW BEST** | **0.843503** | 0.004133 | 3.8546x | 2.299 | 2.272 | 2.527 | 2.528 | **2.592** | 4.547 | 13.645 | **15.873** |

### Key Takeaways from Gen 1–4
- **`gen4_v3b` (`123999`) sets a new best `0.843503`** (`8/8`, `bs=64`: **2.592 us**, `bs=14521`: **15.873 us** / SOL **0.9246**), even while carrying a `-0.0085` SOL regression on `bs=539` (`4.547 us` from PDL early-prefetch L2 queue flooding).
- **Gen 4 orthogonal A/B findings (decisive)**:
  1. **Small (`bs=1..64`)**: Forward-skip pinned `split2_96_fp` + `120 KiB` SMEM 1-CTA/SM spread (`gen4_v1b`) smashed all 5 small-batch records (**`2.288 / 2.208 / 2.400 / 2.498 / 2.615 us`**), beating `gen3_v1b`'s loop-pin by **73–256 ns** across the board!
  2. **Cluster DSMEM `push_mbar` (`gen4_v2b`) lost by 400–500 ns** (`2.70–2.91 us`) on `bs=1..64`: hardware cluster launch + `barrier.cluster` + `st.async.shared::cluster` + `mbar_try_wait` overhead outweighs eliminating redundant `x` reads at `H=1536` (3 KiB/row).
  3. **PDL + early `prefetch.global.L2(x,w)` (`gen4_v3b`)**: slightly slower than non-PDL `gen4_v1b` on `bs=7, 18, 32` (`+64, +127, +30 ns`), slightly faster on `bs=64` (`-23 ns`), and **catastrophic on `bs=539`** (`+1.36 us` due to 539 CTAs × 48 prefetches flooding L2).
  4. **Medium (`bs=539`)**: `row192_lp` (`3.184 us` in `gen3_v1b`) and `row192_fp` (`3.201 us` in `gen4_v2b`) both decisively beat `row96` (`3.360 us`) and `row192_pdl` (`4.547 us`).
  5. **Large (`bs=11949, 14521`)**: Max-occupancy 1-row-per-CTA `row96_stream_maxocc` (`13.567 / 15.873 us`, SOL `0.9188 / 0.9246`, 60 warps/SM) **crushed** both `persist96_swpipe` (`15.864 / 18.656 us`, `+2.3–2.7 us`) and `chunk4_96_swpipe` (`15.936 / 18.704 us`, `+2.4–2.8 us`)! Holding `w` + `x_cur` + `x_nxt` simultaneously in registers (`>= 48` regs/thread) halves occupancy on B200 and destroys HBM3e latency hiding.
  6. **TMA bulk DMA (`gen3_v2b`, `123607`)**: `0.815842` (`2.96–3.10 us` small, `3.78 us` med, `14.88 / 17.79 us` large) — SMEM roundtrip + mbarrier overhead loses everywhere at `H=1536`.
- **PTX rule reinforced**: `.L2::evict_first` on `sm_100` is ONLY valid on 256-bit (`.v8.b32`/`.v4.b64`) loads/stores, never on `.v4.b32` or `.u32`.
- **Gap to Rank #1 (`0.891365`, `3.177 us`)**: Simply stitching our already-proven winners (`gen4_v1b` small + `gen3_v1b` med + `gen4_v3b` large) reaches **`~0.858–0.862`** SOL (~`3.75 us` geo). Breaking through to **`> 0.891365`** requires cutting `bs=1..64` from `2.2–2.6 us` → **`~1.5–1.9 us`**, `bs=539` from `3.18 us` → **`~2.3–2.6 us`**, and `bs=11949/14521` from `13.6/15.9 us` → **`~11.8/13.8 us`**.
