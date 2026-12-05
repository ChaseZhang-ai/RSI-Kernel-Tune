# Operator 018 measured B200 baseline

The unchanged warm-start source from official submission 107617 passed and timed all 47 workloads on Nebius B200 at 1500 MHz SM and 3996 MHz memory. Forge job `1796485916` measured **0.9421 local SOL** and **23.8 µs CUPTI device geomean**. Three full repeats measured 0.9419, 0.9420, and 0.9420 local SOL with the same reported geomean. The official score of the same bytes remains 0.942347. [Exact source](kernel.py) · [B200 per-workload evidence](b200-evidence.json)

The December 6 B200 v1.1 top-five cutoff was **0.973715 SOL**, held by submission **81782**. The synthetic SOL Bound has no rank and was excluded. The warm start remains the local control. [Official leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/227/B200)

| Batch | Workloads | Local device geomean | Mean local SOL |
| ---: | ---: | ---: | ---: |
| 1 | 15 | 13.32 µs | 0.92561 |
| 16 | 16 | 21.19 µs | 0.93689 |
| 64 | 16 | 45.81 µs | 0.96273 |

The native teacher's resource-topology audit added D2.1 and M2-gate. The loop rolled back the documentation-only patch after the run budget ended with the warm-start reading unchanged. The student completed M0 without delivering the 256-page D1.1 variant in this run. The recorded rollback therefore describes the audit patch. [Teacher guidance](teacher-guidance.md) · [Reverted edits](reverted-teacher-edits.txt) · [Student decisions and job data](b200-evidence.json)

To reproduce, initialize the native operator card with `kernel.py` and all 47 official workloads, then use `forge bench <task-dir> --candidate kernel.py --workloads all --repeat 3` under the shared B200 lock. The [student smoke](notes/m0_smoke.py) proves synchronized launch coverage on matching synthetic shapes. The card's frozen evaluator performs the numerical checks and cold-L2 timing.

The run stopped on its one-hour budget. The B200 correctness monitor passed nine stress profiles; the integer-edge profile was inapplicable because the traced CSR inputs came from the dataset. Under the measured baseline scores, a change restricted to D01’s 21 long-route workloads could reach only 0.96145 mean SOL even if those workloads all scored 1.0. This is a calculated bound and motivates a first experiment covering shorter routes.
