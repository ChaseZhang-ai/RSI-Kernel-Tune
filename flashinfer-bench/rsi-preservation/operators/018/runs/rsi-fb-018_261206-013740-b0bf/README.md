# Operator 018 top-ten round

The independent teacher selected a single-launch CTA-cluster route for shorter batch-1 CSR rows. This phase tests whether peer reduction can replace the two-kernel global scratch handoff while retaining numerical behavior and a general fallback. The teacher plans a separate batch-16 extension only after the first route establishes a measured gain. [Teacher guidance](teacher-guidance.md) · [Decision and gate definitions](milestone.md)

The confirmed control is 0.9421 local SOL at 23.8 µs CUPTI device geomean. The December 6 B200 v1.1 tenth-place cutoff is 0.971078 from submission 61345. The round was initially designed against the earlier fifth-place target. Candidate staging requires a distinct source, a full 47-workload pass and timings, and local SOL at or above the cutoff. The campaign dispatcher rechecks the cutoff before official evaluation. [Control evidence](../rsi-fb-018_261205-220547-4a34/b200-evidence.json) · [Official leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/227/B200)

The native run uses the shared B200 GPU 0 lock and the campaign supervisor gate. The coordinator increased the native wall budget to two hours to accommodate shared-queue delays. Correctness, scoring and latency measurement use the frozen evaluator. The initial checkpoint records teacher guidance while the student and B200 verdict are pending.

The coordinator updated the live milestone before the first student turn. Candidate gains must repeat against the strongest measured seed using the identical workload, B200 clocks and timing protocol. [Rank update](top-ten-cutoff.json)
