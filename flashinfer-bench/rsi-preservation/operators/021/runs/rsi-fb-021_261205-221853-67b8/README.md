# Native RSI run after the B200 launcher repair

Run `rsi-fb-021_261205-221853-67b8` uses operator 021's frozen 14-workload card and the shared B200 lock. Teacher and student both request `gpt-6.2-sol` at medium effort through the shipped launcher, with the campaign supervisor consulted before each turn.

The generated card's initial NCU probe job 1796480333 encountered the missing probe file. The normal fallback job-environment check 1796482329 profiled the preserved Gluon kernel on the repaired B200, reporting 34 registers per thread and no shared-memory allocation for the 192-row representative workload. Both checks held the shared lock, and the profiling job confirmed that the Triton launcher builds with the installed CPython headers. Full-workload CUPTI evaluation remains pending.

The native loop then required a library-baseline archive for teacher distillation. The coordinator imported the official per-workload B200 scoring baseline already frozen in the task card via `forge rsi-fb-021 baseline --from-json`. Its 14-row device-span geomean is 7.630719 µs. NVIDIA publishes this scalar for device-span scoring. The installed native loop resumed with the successful preflight as its environment check. Candidate evaluations use the native evaluator and its locked clock protocol.

The separate native teacher session `01a246cf-8254-7cb1-9a93-b814145112a0` authored [milestone v1](milestone-v1.md). Forge's milestone validator found zero violations and launched student iteration 0. The teacher specified a fused row-local reduction with tiered CTA geometry, packed accesses, and guarded tails, followed by measured checks on launch stage and eviction hints.

Student session `01a246d4-9961-76e1-a768-f44aa4e65abf` implemented D0.1 through D0.4 in workspace commit `2461a1e5fdb3ca999212073596f0a5dabd6b7959`. The [exact iteration 0 candidate](iter-0-kernel.py) has SHA-256 `746c8a0647d21075e02ba99982b0f7df943e91c91566cd25ad95c96de4a19ced`. Triton 3.5.0 compiled all 16 SM100 combinations of its four launch configurations, both tail paths, and both pointer alignment assumptions. Forge queued the full 14-workload evaluation as job 1796484760.

B200 job 1796484760 passed correctness and timed all 14 workloads at 1500/3996 MHz. The job reported **4.7 µs** device latency geomean and **0.6428** local SOL estimate. Its fresh-input integrity sample passed. A supplemental timer-consistency diagnostic reported a callable-signature TypeError. The workload timer recorded CUPTI spans for all 14 rows. [Sanitized workload results](iter-0-b200.json)

The preserved Gluon seed passed and timed all 14 workloads in same-card control job 1796485867. It measured **4.4 µs** device geomean and **0.6689** local SOL, with a 1.5 s cold start. The seed was faster on all 14 rows in this comparison. The largest deltas were at batches 396,256 (32.7 µs seed, 35.9 µs student) and 520,128 (41.8 µs seed, 45.7 µs student). Native confirmation job 1796485849 reproduced the student's 4.7 µs geomean. The exact seed remains the incumbent. [Sanitized control results](seed-control-b200.json)

Five confirmation jobs repeated the candidate's 4.7 µs device geomean and passed all 14 workloads. Forge's target stop used the teacher milestone's 7.630719 µs board-baseline parity threshold. The task requested a 1.104782 µs threshold, and the local seed won the measured comparison, so the candidate remains an archived experiment. [Sanitized confirmations](iteration-0-confirmations.json)

The final correctness monitor completed in job 1796488854. Nine applicable profiles passed, covering multiple seeds, zeros, amplitudes, spikes, repeated rows, tiny inputs, and constant rows. The integer-only profile was inapplicable to the BF16 inputs.
