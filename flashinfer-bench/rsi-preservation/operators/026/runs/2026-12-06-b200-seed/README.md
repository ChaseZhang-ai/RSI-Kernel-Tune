# Operator 026 recovered B200 baseline

The independent student delivered D0.1 in native commit `e7fbb09b9b78548a00e47c34820979d8207fadbc`. The student kept the [exact #106239 seed](candidate.py) and added the [card workload smoke probe](seed_smoke.py) under the [teacher milestone](milestone.md). The post-repair smoke job `1796480146` launched and synchronized all eight workloads. The coordinator recovered native all-mode job `1796482161` using Forge’s in-flight adoption and verified that the evaluated blob matched the archived seed byte for byte.

The exact seed passed and timed **8/8 workloads**. Local B200 SOL was **0.7974**, with a **7.0 µs** geometric mean at locked 1500/3996 MHz using the cold-L2 CUPTI window. [Sanitized evaluator evidence](evaluation.json)

The campaign now targets **top five**. On December 6, 2026, the public B200 v1.1 board showed fifth place at **0.871410 SOL** for submission `75190` after excluding the SOL Bound. The recovered local score falls below the staging threshold. Local measurements qualify a candidate for the central dispatcher, and the official evaluator determines rank. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/235/B200)
