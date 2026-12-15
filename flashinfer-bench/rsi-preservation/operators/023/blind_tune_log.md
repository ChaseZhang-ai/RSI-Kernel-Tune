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
| `gen3_v1b` | 123573 | **NEW BEST** | **0.842936** | **0.004129** | **3.8588x** | 2.511 | 2.464 | **2.497** | **2.670** | **2.688** | **3.184** | 14.304 | 16.720 |

### Key Takeaways from Gen 1–3
- `gen1_v3` beats the starting repo baseline (`0.830380` vs `0.829062`), primarily via a massive 0.6–0.8 us latency drop on small batches (`bs=1..64`: 2.304–2.912 us vs `gen1_v1`'s 3.072–3.239 us).
- `gen3_v3b` (`123544`) reached `0.836675` via a large-batch breakthrough (`row96_stream_maxocc`, 60 warps/SM):
  - `bs=11949`: **13.567 us** (SOL **0.9188**), `bs=14521`: **15.983 us** (SOL **0.9226**).
- `gen3_v1b` (`123573`) sets a **new best `0.842936`** (`+0.006261` over `gen3_v3b`, geo latency `4.129 us`, `3.8588x`):
  - `split2_96_lp` decisively beat `split3_32_lp` on `bs=1, 7, 18` (`2.511 / 2.464 / 2.497 us` vs `2.720 / 2.704 / 2.806 us`).
  - `row192_lp` (192T) decisively beat `row96_lp` (96T) on `bs=32, 64, 539` (`2.670 / 2.688 / 3.184 us`, all new records, `bs=539` SOL **0.8489**).
  - Meanwhile `gen3_v3b`'s `row96_stream_maxocc` beat `gen3_v1b`'s `pipe2_96_rev` by `~0.74 us` on `bs=11949/14521`.
- Note on PTX syntax: `ld`/`st` with `.L2::evict_first` on sm100 requires `.v8.b32`/`.v4.b64` (not `.v8.u32`).
- **Clear path to Rank #1 (`0.891365`, geo latency `3.177 us`)**: Gen 4 combines `split2_96` / SM100 Cluster DSMEM `push_mbar` + Method B forward-skip pin + `100–128 KiB` SMEM 1-CTA/SM spread + PDL with early `prefetch.global.L2` + `row192` (`bs=539`) + `row96_stream_maxocc` / persistent SW-pipe (`bs>1024`) + NVRTC `--ftz=true --prec-div=false --prec-sqrt=false`.
