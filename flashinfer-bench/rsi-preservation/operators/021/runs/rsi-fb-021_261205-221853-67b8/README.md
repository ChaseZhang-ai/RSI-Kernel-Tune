# Native RSI run after the B200 launcher repair

Run `rsi-fb-021_261205-221853-67b8` uses operator 021's frozen 14-workload card and the shared B200 lock. Teacher and student both request `gpt-6.2-sol` at medium effort through the shipped launcher, with the campaign supervisor consulted before each turn.

The generated card's initial NCU probe job 1796480333 encountered the missing probe file. The normal fallback job-environment check 1796482329 profiled the preserved Gluon kernel on the repaired B200, reporting 34 registers per thread and no shared-memory allocation for the 192-row representative workload. Both checks held the shared lock, and the profiling job confirmed that the Triton launcher builds with the installed CPython headers. Full-workload CUPTI evaluation remains pending.

The native loop then required a library-baseline archive for teacher distillation. The coordinator imported the official per-workload B200 scoring baseline already frozen in the task card via `forge rsi-fb-021 baseline --from-json`. Its 14-row device-span geomean is 7.630719 µs. NVIDIA publishes this scalar for device-span scoring. The installed native loop resumed with the successful preflight as its environment check. Candidate evaluations use the native evaluator and its locked clock protocol.

The separate native teacher session `01a246cf-8254-7cb1-9a93-b814145112a0` authored [milestone v1](milestone-v1.md). Forge's milestone validator found zero violations and launched student iteration 0. The teacher specified a fused row-local reduction with tiered CTA geometry, packed accesses, and guarded tails, followed by measured checks on launch stage and eviction hints.
