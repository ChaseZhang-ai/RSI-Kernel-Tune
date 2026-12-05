# Operator 021 B200 evidence for RSI

The public v1.1 leader on 2026-12-05 was ForgeKernel #65331 at 0.768526 SOL and 3.267 µs. The most recent public result in the same query, #112217, reported 0.694267 SOL and correctness accepted. [Official B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/230/B200)

| Campaign evaluation | Reported SOL | Workloads timed | Runtime errors by batch size |
| --- | ---: | ---: | --- |
| #106241, exact-seed standalone | 0.642910 | 14/14 | None |
| #106090, archived collection child | 0.660685 | 14/14 | None |
| #107871, latest archived standalone | 0.555174 | 12/14 | 2,048 and 256 |
| #107837 | 0.551227 | 12/14 | 24 and 256 |
| #107784, best archived standalone by reported SOL | 0.584153 | 13/14 | 2,528 |
| #107122, collection child | 0.597820 | 13/14 | One workload, batch size unavailable |

The archived standalone results label the missing workloads `RUNTIME_ERROR` without a diagnostic. Prioritize repeated native B200 timing and correctness at the affected batch sizes and require all 14 workloads before promoting a candidate. The archived failures span multiple batch sizes, so their cause remains open.

The hash of #106241 matches the preserved seed. Collection child #107122 used the same source and timed 13/14. A repeat on the shared B200 will help distinguish evaluator delivery or timing failures from reproducible kernel failures. NVIDIA also marks the former public leader #104768 (0.799820) as disqualified.
