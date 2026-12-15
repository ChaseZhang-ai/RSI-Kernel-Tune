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
| `gen3_v3b` | 123544 | **NEW BEST** | **0.836675** | **0.004305** | **3.7011x** | 2.720 | 2.704 | 2.806 | 2.752 | **2.848** | **3.360** | **13.567** | **15.983** |

### Key Takeaways from Gen 1–3
- `gen1_v3` beats the starting repo baseline (`0.830380` vs `0.829062`), primarily via a massive 0.6–0.8 us latency drop on small batches (`bs=1..64`: 2.304–2.912 us vs `gen1_v1`'s 3.072–3.239 us).
- `gen3_v3b` (`123544`) sets a **new best `0.836675`** (`+0.006295` over `gen1_v3`), driven by a massive large-batch breakthrough:
  - `bs=11949`: **13.567 us** (SOL **0.9188**, down from `gen1_v1` 14.953 us and `gen1_v3` 16.192 us)
  - `bs=14521`: **15.983 us** (SOL **0.9226**, down from `gen1_v1` 17.472 us and `gen1_v3` 18.700 us)
  - `bs=539`: **3.360 us** (SOL **0.8395**, down from `gen1_v3` 3.521 us)
  - `bs=64`: **2.848 us** (down from `gen1_v3` 2.912 us)
- Note on PTX syntax: `ld`/`st` with `.L2::evict_first` on sm100 requires `.v8.b32`/`.v4.b64` (not `.v8.u32`), which broke `gen3_v1`/`gen3_v3` and was fixed in `gen3_v3b`/`gen3_v1b`/`gen3_v2b`.
- **Primary bottleneck to Rank #1 (`0.891365`, geo latency `3.177 us`)**: Large batches (`bs=11949/14521`) already exceed 0.918–0.923 SOL, while small batches (`bs=1, 7, 18, 32, 64` = 5/8 of score) sit at `2.70–2.85 us` (SOL `0.799–0.805`) and `bs=539` sits at `3.360 us` (SOL `0.8395`). Simply hybridizing `gen1_v3`'s small-batch path with `gen3_v3b`'s large-batch path already pushes SOL > 0.85, and crushing `bs=1..64` down toward `~1.4–1.8 us` + `bs=539` toward `~2.3–2.6 us` is the direct path past Rank #1.
