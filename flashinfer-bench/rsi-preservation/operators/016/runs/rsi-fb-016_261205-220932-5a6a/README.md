# Operator 016 native B200 results

The December 6 B200 v1.1 cutoff for fifth place is **0.948583 SOL**, submission 90183. The cutoff uses ranked entries only. [Ranked snapshot](top-five-cutoff.json) · [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/225/B200)

| Native decision | Exact job | Workloads passed and timed | Local SOL | Device geomean |
| --- | ---: | ---: | ---: | ---: |
| D0.1, route through packed Triton when the descriptor compiler is unsupported | 1796484818 | 15/15 | 0.9118 | 8.9 µs |
| D0.2, document MMA and shared-memory paths | 1796487542 | 15/15 | 0.9117 | 8.9 µs |

Both jobs used CUPTI on SM100 at 1500 MHz SM and 3996 MHz memory. D0.2 changed source comments only. Its numerical and dispatch code matches D0.1 under Python AST comparison. The teacher ordered route-matched SASS analysis before the staging experiment. Probe 1796487163 passed. To replay the probe, copy it as `notes/probe_m0_routes.py` into the native D0.1 workspace with the driver-seeded `notes/sass_tools.py` and submit `cmd:python3 notes/probe_m0_routes.py` through Forge. Use mode `all` on the preserved sources for the full-workload readings. [Teacher milestone](milestone.md) · [Student source and per-workload evidence](native-evidence.json)

The longest workloads remain the lowest-scoring cases at 0.8308 and 0.8357. The five 34-token workloads also score about 0.900 to 0.903. Both decisions remain below the cutoff for central evaluation. The earlier standalone prototype job 1796480198 passed its first two correctness workloads before its 1,980-second job deadline, with only the first timed. Its partial log carries no eligible score.

The campaign moved to top ten after these measurements. The December 6 B200 v1.1 cutoff is **0.943486 SOL**, submission 112180. Both full-workload measurements remain below it. [Top-ten snapshot](top-ten-cutoff.json)

## Native packed-stage trial

D1.1 reduced the largest packed bucket's compiler staging from three to two. Job `1796494388` passed and timed all 15 workloads at **0.9198 local SOL**. Under the same B200 CUPTI protocol, the two largest workloads took 635.8 and 461.4 µs, compared with 696.4 and 488.3 µs for the byte-identical TMA repeat. This is the strongest individual reading so far, with repeatability pending. The confirmed TMA source remains the preferred development seed until that comparison repeats. [Exact native source](decisions/D1.1/submission.py) · [Student decision](decisions/D1.1/student.md) · [Controlled result](decisions/D1.1/b200-result.json)

The same D1.1 bytes repeated at **0.9198 local SOL** in job `1796494487`, with 15/15 passing and timed. The long medians repeated at 635.9 and 461.5 µs. The D1.1 source is now the preferred repeated development seed. It remains below the live top-ten cutoff. [Repeat](decisions/D1.1/b200-repeat.json)

## Evaluator-parity hold

The supervisor paused work after iteration 6's M2 gate probe. All queued work had drained before the native driver was stopped. The single live run can be resumed from its existing snapshot only after the supervisor clears the hold. The strongest repeated local seed is the causal-width candidate at **0.9204–0.9205 SOL**, with 15/15 passed and timed. The best result is below the live 0.943486 top-ten threshold. [Measured seed](../2026-12-06-short-causal-keywidth/README.md) · [Last native probe](decisions/M2-gate/README.md) · [Offline warp-local screen](../2026-12-06-short-warp-local/DECISION.md)
