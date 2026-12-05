# Operator 003 bootstrap · 2026-12-05

The control is the byte-identical source from B200 v1.1 submission [#106583](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions/106583), with 0.678822 SOL, 8/8 timed workloads and 7.685 µs aggregate latency. The public v1.1 leader at the 21:39 China Standard Time snapshot was laozhou, submission #112212, with 0.753472 SOL and 6.282 µs aggregate latency. The score gap was 0.074650. [Public B200 ranking](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/212/B200)

| Trial | B200 SOL | Timed | Observation |
| --- | ---: | ---: | --- |
| [#107840](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions/107840) | 0.669344 | 8/8 | Latest completed trial in the preservation snapshot. The plain CTA launch restored full coverage and scored 0.009478 below the control. |
| #107665 | 0.508026 | 6/8 | Runtime errors on batch 32 and batch 18 after the striped reduction change. |
| [#106685](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions/106685) | 0.549072 | 7/8 | Highest-scoring incomplete archived trial. The grader recorded a runtime error on batch 32 without diagnostic detail. |

The first B200 seed pass should capture batch 32 and 18 explicitly before timing all eight workloads. The archive supports retesting launch compatibility and choosing a different optimization from the already-tried plain CTA launch. It leaves the runtime error's cause open. See the [trial history](prior/B200_CAMPAIGN.json) and [workload feedback](official-feedback.json).

## Top-ten campaign cutoff · 2026-12-06

The tenth-ranked B200 v1.1 entry measured **0.734967 SOL**, by Geometric, submission #38473. The SOL Bound is excluded. The locally measured full-card candidates scored 0.6510 and 0.6453, so neither met the cutoff. The dispatcher takes distinct export-cleared candidates with all eight workloads passed and timed, and verifies the live cutoff again before official submission. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/212/B200)

## Frozen card

The DPS entry is `run(hidden_states, residual, weight, output)`. The output is BF16 and the fused add, RMS reduction over 7168 columns, and normalization use FP32 before the final cast. Epsilon is 1e-6. Inputs and weights are BF16. The official dataset supplies all inputs for batches 7, 1, 32, 18, 539, 14521, 11949, and 64. Every workload has the default SOL gate of 0.01 absolute and relative tolerances with at least 99% element matches. The card also applies the board's finite-output, shape, dtype, and integrity gates and takes 50 timed cold-L2 trials with shifted addresses after 10 warmups. The board clock lock is SM 1500 MHz and memory 3996 MHz. [Dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench)

The setup below expects the campaign's shared official dataset and kernel metadata. Run it from clone 3 with the repository's `forge` and Python environment on `PATH`. It creates a fresh ignored task and checks the settings without starting a GPU job.

```bash
bash flashinfer-bench/rsi-preservation/operators/003/current/prepare.sh \
  /home/zcz/solBench/.campaign/dataset \
  /home/zcz/solBench/.campaign/public/212-kernel.json
```

The runner passes the public definition reference to the teacher as the source oracle and excludes that path from the student's read set. Both roles receive the seed and the selected official evidence through `prior/`. The comparison uses the same frozen evaluator in a fresh job with the archived seed restored. Create the run with `forge new tasks/sol-rsi-fb-003` and use the returned operator-specific run directory with `forge run` after SSH and the shared lock are verified. Keep board credentials in the coordinator or dispatcher environment.

## Verification

- Seed SHA-256 `a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0`. Harness base `bef6779a571ac1d7210a86d2d32e6d9999e8a068`.
- The full-card checks passed for workload count, default tolerances, generated input types, DPS signature, byte-identical seed and exporter entry `kernel.py::run`.
- Native `forge target compile-check` passed static rules and compiled embedded CUDA to SM100a with CUDA 13.3. Direct NVRTC compiled the same code with the seed's SM100 runtime flags into a 23,224-byte cubin. The generic check could not infer the Triton fallback signature. Triton 3.5.0 compiled the fallback to a 51,288-byte SM100 cubin using the actual four BF16 pointer parameters and eight warps.
- The shipped Codex backend returned independent teacher and student connectivity responses at requested model `gpt-6.2-sol`, medium effort. The usage ledger did not report an independent serving-model ID. Both sessions were connectivity checks.
- The initial framework suite reported 277 passing checks and one missing NumPy dependency. Installing NumPy fixed that test on rerun. A further suite covering launch, GPU locking, role exposure, and target compilation passed 85 checks.
- The direct SSH connection timed out. The authenticated board client also reported that `SOL_EXECBENCH_TOKEN` was absent. The first measured teacher/student round, fresh B200 correctness, candidate commits, and new evaluation IDs remain pending.
