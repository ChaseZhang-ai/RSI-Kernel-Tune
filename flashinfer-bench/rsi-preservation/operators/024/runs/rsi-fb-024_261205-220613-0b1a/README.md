# B200 control after launcher recovery

Job `1796480023` completed the native SOL-ExecBench card on the shared B200 with the clocks read back at 1500/3996 MHz. It judged all seven workloads correctly, timed all seven with CUPTI kernel spans, and reported a 5.1 µs device geometric mean. The launcher used the shared Python environment and the run's system CUDA assembler override. The earlier run of this card, job `1796479810`, reached a missing Python.h at batch 6 before timing. The successful replay verifies the launch dependency is resolved for the control.

The source at native commit `f7e2460b2d579c065f2de0ec46813b555ec564b5` is byte-identical to the archived #106629 B200 seed. Its local readings establish a comparator for optimization. Official #106629 remains the recorded service evaluation at 0.677491 SOL. The supervisor allowed the primary run to resume after this detached baseline job drained. [Per-workload B200 readings](b200-seed-job-1796480023.json)

The run resumed after the first native RSI run closed. Forge imported job `1796480023` as its measured reference baseline and the local operator tree contains the per-workload record in its shared prior. The standalone NCU probe `1796487812` returned GPU timing metrics. The runtime preflight `1796488568` reported `JOB-ENV-OK` with the shared Python environment, PyTorch 2.9.0+cu130, and Triton 3.5.0. The final profiling preflight was queued as job `1796489427` before teacher distillation.

## Dedicated B200 GPU 2

The supervisor assigned GPU 2 on `nebius-b200-8`. The previous delivery had finished before the controller adopted the new lease. The resumed Forge runner used the shared GPU 2 lock, and jobs `1796493509`, `1796493536`, and `1796493561` completed the clocked NCU, environment, and card preflights. The independent teacher and student used Codex GPT-6.2 Sol at medium effort. [Migration and first locked comparison](round-01-alignment/README.md)

| Experiment | Full-workload local SOL | Evidence |
| --- | ---: | --- |
| Exact #106629 seed, locked GPU 2 | 0.6879, 0.6881 | [Initial](round-01-alignment/b200-gpu2-seed-job-1796493893.json), [repeat](round-08-restore-weight-cache/b200-gpu2-seed-job-1796495396.json) |
| Condensed aligned dispatch | 0.6881 | [Alignment](round-01-alignment/README.md) |
| Four-warp singleton | 0.6885 | [Singleton](round-02-singleton-warps/README.md) |
| Four-warp six-row tier | 0.6880 | [Six rows](round-03-six-row-warps/README.md) |
| Eight-warp 34-row tier | 0.6867 | [34 rows](round-04-34-row-warps/README.md) |
| Default streaming activation caching | 0.6888 | [Activation cache](round-05-stream-activation-cache/README.md) |
| Default streaming destination caching | 0.6893, 0.6891, 0.6886 | [Store cache and confirmations](round-06-stream-store-cache/README.md) |
| Default coherent streaming weight caching | 0.6678 | [Weight cache regression](round-07-stream-weight-cache/README.md) |
| Restored streaming weight retention | 0.6897 | [Byte-identical store-cache replay](round-08-restore-weight-cache/README.md) |

All rows passed and timed seven workloads with full numeric gates, cold-L2 CUPTI timing, and clock readback at 1500/3996 MHz. The strongest local reading was 0.6897, with aggregate latency overlapping the seed at the card's reporting precision. The exact #106629 source remains the operator seed. The live B200 v1.1 rank-10 score on December 6, 2026 was 0.786506. No measured candidate qualified for the central evaluation queue. [NVIDIA SOL-ExecBench B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)

## Campaign hold checkpoint

The controller stopped under the campaign-wide evaluator-parity hold on December 6, 2026. Native commit `4d0acaf2e3965ec971eabbbcd6eb674942e6a69e`, student iteration 9, and the milestone ledger through iteration 10 were preserved. The second diagnosis was interrupted before another milestone was accepted. The assigned GPU stayed reserved and all launched jobs had finished when the supervisor reported the hold. The last complete candidate and seed comparison are archived above.

Optional stall jobs `1796495539` and `1796495626` rejected `PmSampling_WarpStates`. Their fallback profiling produced `.ncu-repz` and the probe then reported it found no `.ncu-rep` file. The locked full-workload CUPTI results are available. [Exact sanitized profiler diagnostics](pause-stall-probe-diagnostics.json)
