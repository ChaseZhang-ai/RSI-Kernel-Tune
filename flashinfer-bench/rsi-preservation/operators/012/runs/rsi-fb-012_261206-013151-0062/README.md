# Operator 012 B200 campaign

On 2026-12-06, the fifth ranked entry for SOL-ExecBench kernel 221 on B200 v1.1 was submission 64499 at 0.955307 SOL. The published aggregate latency was 10.061 µs. The synthetic SOL Bound is excluded. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/221/B200)

The campaign later moved to top ten. [Current endpoint](top-ten.md)

## Scoped retained-seed replay

The exact campaign seed from submission 106717 passed all six scoped workloads on the development B200. The three earlier official failures and their controls all produced CUPTI timings. The aggregate device time was 19.0 µs and the scoped local SOL was 0.8955. [Per-workload results](seed-scoped-b200.json)

Cold-start job 1796480409 reported 2.000 s. Evaluation job 1796482398 emitted a complete evaluator report and its closing entry marker before the outer SSH watchdog marked the job failed. The six measurements are diagnostic and cover 6 of 48 workloads. They do not qualify for the official queue.

## Native run

The previous round's eager reference-only jobs 1796480069 and 1796482064 reached the evaluator and exceeded the 1,980-second outer watchdog with no emitted timing result. After the gate reported zero live jobs, one native run `rsi-fb-012_261206-013151-0062` started at Git commit `200d009`. It measures the exact retained seed using `all` mode for the native loop's local comparison. The frozen 48-workload evaluator still uses the original eager definition for correctness and the NVIDIA `T_b` and `T_SOL` for scoring. The run's warm-start inputs record the top-five cutoff and the scoped seed replay. Separate Codex teacher and student sessions remain configured as GPT-6.2 Sol at medium effort.
