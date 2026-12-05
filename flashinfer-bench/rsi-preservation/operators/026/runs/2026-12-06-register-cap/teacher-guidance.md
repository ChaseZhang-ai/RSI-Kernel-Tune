## Next test

Apply Triton’s `maxnreg=64` launch option only to the existing four-warp, one-row CTA kernel for batches **11,949 and 14,521**. Keep the seven 1024-column segments, launch grid, cache policy, statistic, and epilogue fixed. This tests whether a smaller register allocation lets more of the existing CTAs reside on each SM. It is independent of the queued large-load eviction hint and small-batch replication changes.

The **72 registers per thread at 128 threads** were measured on GB300. First inspect the compiled B200 seed and capped candidate for register allocation, spills, and the resulting CTA residency bound. If B200 also uses 72 registers per thread, a cap of 64 cuts the per-thread allocation by at least eight registers. The experiment’s mechanism requires the capped allocation to permit **at least one more resident CTA per SM** after accounting for the other launch resources. Reject the candidate if it spills or the residency bound stays flat. GB300’s under-0.3% cold L2 hit rate does not establish the B200 bottleneck.

Use a **5% reduction in paired B200 CUPTI medians on both large workloads** as the promotion target. From the supplied seed, that means about **54.0 µs** at batch 11,949 and **64.0 µs** at batch 14,521. Reject if either improvement falls short on repeat runs, any workload fails correctness, or an untouched workload reproducibly regresses.

## Fallback

For batch **539** only, change the existing padded medium kernel’s `num_warps` from **8 to 16**. Keep the row tile, grid, cache policy, and computation fixed. This tests whether spreading the full-row work across more lanes shortens the statistic-to-output path enough to offset the extra warp coordination. The GB300 result that four warps lost to eight motivates testing launch width, but leaves the B200 result at sixteen open. Target a repeatable **5% reduction**, from about **6.2 to 5.9 µs**. Reject on compilation failure, a missed timing target, any correctness failure, or a reproducible regression elsewhere.

## Score budget

Today’s fifth-place threshold is **0.871410 official B200 v1.1**. The exact standalone seed, archived as **#106239**, scored **0.778375 officially**, a gap of **0.093035**. The campaign’s official best, **0.788612**, is **0.082798** short. The measured seed’s **0.7974** is native local SOL, so use it for paired screening and use official v1.1 evaluation to establish leaderboard progress.

The local ceilings below assume an equally weighted mean over eight workloads, set the isolated regime to SOL 1.0, and hold the other workloads at their measured seed values. They are arithmetic headroom bounds.

| Local regime | Batches | Seed regime mean | Maximum gain in all-eight mean |
|---|---|---:|---:|
| Small | 1, 7, 18, 32, 64 | 0.8246 | +0.1096 |
| Medium | 539 | 0.7387 | +0.0327 |
| Large | 11,949 and 14,521 | 0.7587 | +0.0603 |

Small has the most aggregate headroom across five scored workloads. Medium and large together have **+0.0930** of local headroom, and realizing all of it would require all three workloads to reach SOL 1.0. That makes the two-workload register test a candidate for one part of a cumulative path. If either queued trial wins, measure the combined candidate against the updated baseline before crediting any cumulative gain.

Run each candidate as standalone Triton Python through the existing destination API. Preserve BF16 inputs and output, real activation and weight values, the full-row FP32 statistic, and `1e-6` epsilon. Run the same correctness checks and paired CUPTI kernel-span timing on **all eight** workloads for seed and candidate, alternating run order at the supplied locked B200 clocks. Base promotion on the full eight-workload result.
