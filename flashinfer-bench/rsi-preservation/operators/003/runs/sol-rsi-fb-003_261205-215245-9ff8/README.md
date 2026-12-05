# Shared B200 seed replay

The native Forge run uses separate Codex teacher and student sessions at requested model `gpt-6.2-sol`, medium effort. Its comparison is the exact archived #106583 seed and uses the frozen card for all eight workloads.

The first locked B200 control job, 1796479100, passed 8/8 and recorded 0.6809 mean SOL in the local evaluator. Batch 539 scored 0.5158 and was the weakest workload. The aggregate CUPTI kernel span was 7.6 µs. Jobs 1796479304 and 1796479569 also passed 8/8 at mean local SOL 0.6807 and 0.6805. Forge archived job 1796479100 as the device-time control. [Sanitized result](seed-baseline.json)

Preflight job 1796479064 reached the B200 and locked 1500/3996 MHz. It exited 2 because the leaderboard scaffold omitted `eval/ncu_probe.py`. The run continued through the native timing-only path. The operator's preparation script now includes the repository's shipped NCU probe for subsequent run snapshots.

After baseline measurement the KB leak lint stopped startup with code 8. It inferred `reference` from the generic upstream filename and matched two unrelated KB notes. The resumed run uses a byte-identical copy with an operator-specific basename. The student policy excludes the original and the copy. The existing lint passes with the specific filename, and the replay uses the measured baseline. Native run checkout commit `421e846` records the NCU probe and oracle setup.

On resume, probe job 1796479904 collected NCU counters under the shared lock. Environment job 1796480090 passed after almost 33 minutes of lock wait. The seed-specific NCU preflight, job 1796482064, reached Forge’s 1,980-second SSH deadline while waiting for the lock. Its log contains no benchmark execution. Forge then entered teacher distillation with the measured seed timing. This run retained its original one-hour configuration; subsequent run snapshots allow three hours because the shared lock wait counts against the local wall-clock budget.

The independent Codex teacher authored a valid v1 milestone on the measured baseline. It separates single-launch ownership and FP32 dataflow from memory-width/cache experiments and packed FP32 arithmetic. The native driver stopped at its expired budget before a student turn. [Teacher milestone](teacher-milestone-v1.md) · [Teacher turn](teacher-turn.json)

The continuation used a three-hour native-loop budget and reused the hardware-counter smoke and successful environment check for this same device and card. Its optional environment preflight was disabled for the continuation; candidate correctness, timing, and NCU jobs still go through Forge’s shared SSH lock. The independent student delivered commit `fc26d7d`. All four exact SM100 launch specializations compiled. Full-card job `1796484712` was queued when this checkpoint was recorded. [Student decision](student/turn-000.json) · [Compile evidence](student/target-compile-000.json)

Job `1796484712` passed all eight workloads on the locked B200. The student source measured 0.6510 SOL and a device geomean of 8.3 µs. The three exact-seed jobs gave 0.6805–0.6809 SOL and a median of 7.6 µs. All eight score rows regressed, so the candidate stayed out of the official dispatcher and the confirmed seed remains current. The primary CUPTI timing completed; the separate advisory timer-consistency check returned the same argument-count error on the candidate and all three seed jobs. Forge queued an NCU follow-up. [Full B200 result](student/b200-result-000.json)

NCU job `1796485222` profiled the representative batch 7. The 512-thread Triton CTA used 32 registers per thread and 64 dynamic shared-memory bytes, with zero reported spill sectors. The native first-green verdict was KEEP and started the M0 audit. The coordinator retained #106583 because the student candidate measured slower on the full card.

The M0 audit’s scoped B200 tests rejected moving stripe weight loads after the fold. The merged marginal effect across batches 7, 1 and 14,521 was −4.88% throughput. Preloading the lower whole-row weights had no measured effect. All scoped probes used the candidate control `fc26d7d`. Detailed stall ledgers remained unavailable because the toolkit expected an uncompressed Nsight report. [Scoped pricing results](student/m0-lever-pricing.json)

The independent teacher closed M0 and added the D2.2 requirement to tie reduction and epilogue issue order to per-route register live ranges. The independent student submitted the M0 gate as `63727c3` with byte-identical kernel code. The native loop reused the original B200 reading and continued to iteration 2. [Audited teacher milestone](teacher-milestone-m0-audit.md) · [Audit and gate](student/m0-audit.json)

Iteration 2 tested wider memory groups. Job `1796490161` failed its scoped copy probe at max_diff 1.0. A revised guard and diagnostic probe in job `1796490762` passed with zero errors. Triton 3.5.0’s bundled PTXAS 12.8 emitted 128-bit accesses for both natural aligned groups. The inline 256-bit path was observed with the development host’s PTXAS 13.4. [Probe results](student/vector-probes.json) · [Revised probe source](workspace/notes/vector_groups.py)

The student’s D1.1 commit `27a1aea` tried an assembler-selected 256-bit whole-row path. SM100 compilation passed for the five source specializations. Forge export integrity blocked the assignment to `triton.knobs.nvidia.ptxas`, so the candidate stays out of the official dispatcher. Locked B200 development job `1796491603` was queued when this checkpoint was written. [Candidate decision and integrity finding](student/wide-candidate-002.json)

Locked B200 job `1796491603` passed and timed all eight D1.1 workloads at 0.6453 local SOL and 8.4 µs device geomean. The prior student source measured 0.6510 SOL, and the new wide path lost ground on all three whole-row workloads. D1.1 stays out of the official dispatcher because it also has an export integrity finding.

Forge retained D1.1 in the experimental lineage and started iteration 3. The NCU follow-up `1796492165` profiled the unchanged narrow route at batch 7. The coordinator retained #106583 as the strongest validated seed. The D1.1 candidate fails the export gate and is below the current 0.734967 top-ten cutoff.

The coordinator paused after iteration 3’s input-eviction probe was submitted. The detached job `1796493253` remained queued. After a dedicated GPU was assigned, the coordinator stopped that operator-only job through native Forge before it acquired the old lock. Resume requires a dedicated healthy GPU assignment and an open supervisor gate. [Checkpoint](pause-checkpoint.json) · [Exact probe source](workspace/notes/input_eviction.py)

Lease `new-7` assigns `nebius-b200-8` GPU 7. The old controller was retired after the queued job drained. Native Forge now targets the GPU 7 lock on the new host. The strongest incumbent source is replayed there across the full frozen card so new candidates have a device-matched comparison.

Dedicated GPU 7 jobs 1796493560, 1796493617 and 1796493681 each passed and timed all eight workloads at 1500/3996 MHz. The exact incumbent measured 0.6812, 0.6811 and 0.6807 local SOL. All three CUPTI device geomeans were 7.6 µs. Native Forge selected job 1796493617 for the replay control. The advisory timer-consistency check still returned an argument-count error. [GPU 7 control evidence](seed-baseline-gpu7.json)
