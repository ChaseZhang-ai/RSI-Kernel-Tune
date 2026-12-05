# Operator 015 evaluator-parity restart

The development target is a B200 at SM 1500 MHz and memory 3996 MHz. Kernel 224 has 38 workloads on the B200 v1.1 board. Rank 10 was 0.988595 SOL on December 6, 2026, with submission 107718. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/224/B200)

The run starts from the exact standalone [dedicated-device warmstart](../rsi-fb-015_261205-233720-beff/warmstart-b200.py), SHA-256 `6600c4aae18ac8a75c3a3975e45735361f47bf4367756e46c8d54bf26a4421f2`. Its previous locked results were 38/38 correct and timed with approximately 0.9810 local SOL. The repaired evaluator and watchdog are in `d877f1d` and `4647dd4`.

A first launch (`rsi-fb-015_261206-030234-734c`) stopped before agent or workload execution because the oracle-derived helper token `_store` matched documentation links about masked vector load/store. Commit `02f3ec6` exempts this generic token from symbol derivation. The same teacher-only reference declarations and the other ten oracle-derived tokens remain active. All 29 KB-lint tests passed.

The replacement run passed the tooling smoke check (Forge job `1796497514`), PyTorch/Triton launch environment check (`1796497541`), and native NCU probe of the seed (`1796497565`). The full-group baseline is measured separately from the NCU sample. The initial controller exited with `no_ref_baseline` because the problem card declares the board's scoring reference and the teacher's source distillation also requires a local measured baseline.

The independent native teacher may inspect historical trial 107942, which was incomplete in official evaluation. Its source is teacher-only for this run. The student's optimization baseline is the locally measured seed, and the student's guidance comes through the native milestone.

## Public references

- FlashInfer's load-balanced scheduling for variable paged workloads motivates checking useful work and padded work per CTA on the multi-request cases. Its performance results use its own serving and kernel benchmarks. [FlashInfer paper](https://arxiv.org/abs/2501.01005v2)
- FlashAttention-4 measures the different rates at which tensor-core throughput, shared-memory bandwidth, and exponentiation scale on Blackwell. The paper is relevant to the longer active attention case; the short-prefix cases require their own store and scheduling measurements. [FlashAttention-4 paper](https://arxiv.org/abs/2603.05451v1)

## Repaired full-workload result

Locked Forge job `1796497647` passed and timed all 38 workloads. The geomean of the per-workload cold-cache CUPTI medians was 8.7 µs and the local mean SOL was 0.9810, matching the earlier seed result at the same precision. The repaired timer advisory reported `ok`. The candidate source is unchanged and the seed's local score is 0.007595 below rank 10. [Per-workload result](repaired-b200-seed.json)

To reproduce, initialize the full card with the campaign's FlashInfer dataset, kernel 224 board input, and the exact standalone warmstart linked above. Use the repaired card template and the assigned B200 delivery configuration. From the clone, submit the installed run's seed tree through the native runner.

```bash
export RSI_KERNEL_TUNE_OPERATORS_DIR="$PWD/.artifacts/rsi-fb-015_261206-030508-350c/operators"
.venv/bin/forge rsi-fb-015 submit --branch main --mode all
```

The baseline archive for teacher distillation was imported with the native `baseline --from-json` command using the aggregate readings from this job. The initial profiler check was scoped to its launch target. It supplied no whole-suite NCU counters.

## Modeled gap to rank 10

The repaired seed's largest per-workload score deficits are `wl16`, `wl25`, `wl2`, `wl31`, `wl28`, and `wl7`. Replacing those six timings with their published (T_SOL) values while holding the other 32 fixed gives a modeled mean of 0.988103. A uniform 30% reduction in measured latency gives 0.986618. A uniform reduction of about 40.4% reaches 0.988595 in this calculation. This uses the per-workload baseline and SOL timing coefficients with the archived CUPTI readings. The scenarios characterize the size and spread of the score gap.

## Native teacher distillation

Forge accepted the independently authored milestone with no validation violations. The initial teacher attempt was interrupted by a brief supervisor GPU hold with zero GPU jobs in flight. The assigned B200 was verified again before restarting the same run, and the second attempt finalized the guidance. The student session then began using the accepted milestone.

The milestone references the board's frozen baseline geomean of 0.546704 ms in its target field and mentions first place. The run has an explicit native latency limit in its frozen task config to keep Forge sampling beyond parity. The campaign endpoint for this operator is the live top-ten cutoff on mean SOL, with a full evaluator replay required before central submission. [Teacher milestone](teacher-milestone-v1.md) · [Native teacher decision](teacher-decision-v1.jsonl)
