# Operator 024 B200 bootstrap

The native run `rsi-fb-024_261205-214349-0b1e` is staged at harness commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068`, with frozen task SHA-256 `a6a942a95ff7ae80df2244ac92674e0ee19c0b362760e32c9c2806cd7c5cb988`. Its teacher and student both use the shipped Codex backend with `gpt-6.2-sol` at medium effort. Separate launcher smoke sessions succeeded for each role. The inherited budget is two teacher rounds or one hour. Development and target are both SM100.

## Official evidence

| Result | SOL | Coverage | Evidence |
| --- | ---: | ---: | --- |
| Current public B200 v1.1 leader #78344 | 0.804199 | 7/7 | Golden Bridge, 3.650 µs |
| Archived complete #106629 | 0.677491 | 7/7 | Exact seed SHA-256 in [SM100 compile record](sm100-compile.json) |
| Archived incomplete #106672 | 0.574485 reported | 6/7 | Batch 1 returned `RUNTIME_ERROR` with empty detail |

The seed is byte-identical to #106629. The public SOL gap is 0.126708. The archive establishes batch 1 as the first launch diagnostic, and the archived #106093 collection child also calls for checking timing coverage at batch 16254. Prior GB300 paired measurements remain historical evidence for the exact files tested there. [NVIDIA B200 v1.1 standings](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200) · [Archived official feedback](../../current/official-feedback.json) · [GB300 follow-up](../../../../../../reports/flashinfer-bench-results/024_rmsnorm_h2048/followup.md)

## Frozen card

The independent NVIDIA dataset extraction and the campaign's copy produced identical definitions, ordered workload records, and board timing baselines. The native seed entry and board upload validator accepted `run(hidden_states, weight, output)`. It writes the preallocated BF16 destination. The definition fixes width 2048 and epsilon 1e-6, with FP32 reduction and multiplication followed by BF16 output. The generated card uses the board judge with 10 input rounds seeded with 200, absolute and relative tolerances of 0.01, and a required matched ratio of 0.99 on every workload. The device timing window uses a cold L2 per invocation. [Official dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [NVIDIA kernel definition](https://research.nvidia.com/benchmarks/sol-execbench/kernel/233)

| Batch | Workload UUID | Scoring baseline (µs) | SOL bound (µs) |
| ---: | --- | ---: | ---: |
| 6 | `50bbd632-cf16-4021-885b-625552ab8262` | 5.184 | 0.4 |
| 1 | `b8b3dda7-8959-4a11-bd6a-59863bc6fffc` | 6.272 | 0.4 |
| 34 | `90ca7f35-1e84-43ae-ac4b-805bc012d842` | 5.1045 | 0.4 |
| 79 | `7fd55dbb-7371-4b46-99d1-84d1e3f16f06` | 5.088 | 0.5 |
| 16254 | `932f75f9-e29a-4502-8794-68347b591fd5` | 40.1125 | 17.8 |
| 12383 | `68e79061-ffd0-4733-958a-3415321da93b` | 31.84 | 13.6 |
| 64 | `74280ca1-cb97-433d-b8a9-c2aec2ae560c` | 5.0565 | 0.5 |

The [reference review](reference-review.md) maps exact sources to archived official results and records the aligned SM100 resource inspection and candidate measurement priorities.

## Offline checks and launch status

The relevant leaderboard, upload validator, target compile, agent backend, role exposure, and locking suites passed 194 tests. Native export produced a B200 Triton solution with the expected destination-passing entry and byte-identical seed source. The CPU definition self-check passed all 10 rounds on each of the seven workloads. The native target check found zero static blockers. Its inferred Triton signatures left code generation inconclusive. [compile_baseline.py](compile_baseline.py) compiled all six seed specializations with BF16 pointer signatures on Triton 3.9.0 targeting SM100. The replay reproduced the [compile record](sm100-compile.json). GPU launch, correctness, timing, and official scoring remain pending.

The task snapshot is in `created` status. Direct WSL SSH repeatedly timed out at TCP port 22. Start the native run after the campaign verifies the SSH route to the shared B200. With the common remote work directory and GPU index 0, the harness uses the shared `.gpu0.lock` across operator runs. Refresh the official account results and quota via the shared dispatcher before submitting an artifact. The staged card exposes the seed and sanitized official evidence through its shared prior. Teacher-only state and student decisions remain in the native loop's role-specific paths.
