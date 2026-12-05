# Operator 024 on the repaired B200 card

Run `rsi-fb-024_261206-030437-761a` uses Forge's frozen seven-workload card, including the timer and watchdog repairs in `0668525` and `7f15122`. The entry point and workloads match the SOL-ExecBench definition. The exact official #106629 seed is the warmstart. The run uses independent Codex GPT-6.2 Sol sessions at medium effort on `nebius-b200-8` GPU 2. The native 4.4 µs target guides iteration. The live B200 v1.1 top-ten cutoff was 0.786506 SOL when the run started and governs admission independently of the native time target. A qualifying file requires a successful exact-source evaluator replay before staging. [NVIDIA SOL-ExecBench B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)

Forge's first smoke job hit a missing `eval/ncu_probe.py` in the generated card. Commit `a388e37` packages the existing probe, and the fresh run's smoke job `1796497477` returned GPU metrics. Job `1796497511` validated the supplied environment and the NCU launch target. The initial attempt's workspace and logs were retained. [Smoke recovery](ncu-smoke-recovery.json)

The exact seed passed and timed all seven workloads in full-group job `1796497492` at **0.6875 local SOL** and **5.2 µs**. The lock read back 1500 MHz SM and 3996 MHz memory. Use this same-card CUPTI control when judging subsequent trials. [Per-workload seed record](b200-gpu2-seed-job-1796497492.json)

The initial student prompt exhausted without a source change because the board task had no configured teacher oracle or milestone. The repaired run declares the current #106629 source in the card's `loop.toml.example` for teacher distillation. Forge regenerates `loop.toml` at each launch, so the declaration belongs in the example. The native reference archive reads its measured values directly from full-group job `1796497492`. The student only receives the normal warmstart and the independent teacher's milestone.

The repaired optional stall collector recognized its fallback `.ncu-repz` and extracted the SASS page in job `1796497641`. Its PM collection still lacked `PmSampling_WarpStates`, and the fallback recorded 109 of the 500 PC samples needed to issue a stall verdict. The run can use the measured full-group timings and regular NCU metrics.

## Initial independent milestone and student probe

The teacher authored its [first milestone](teacher-milestone-v1.md) using repaired-card seed job `1796497492`. It proposed reducing short-row synchronization and measuring the packed streaming policy by operand. The original milestone used board baseline timing as its internal gate and first place as a product objective. The campaign's actual admission criterion remains the live top-ten SOL cutoff recorded above.

The student independently wrote the [row contract probe](m0-row-contract-probe.py) at native commit `efbc5433a3219c47a5197a1b1102568dbaf57774`. Locked GPU job `1796498334` passed with `max_diff=0.0` for the five dense short batches and a batch-80 independently allocated stride-two input, weight, and destination with output canaries. This focused probe exercises the current seed. Full-workload timing and correctness require a separate `all` job.

## GPU availability checkpoint

The supervisor paused operator 024 when GPU 2 on `nebius-b200-8` became unavailable. The controller stopped after student iteration 4 and the native rollback to `781840c4dc82446e84cb8e7bad2c8d5df4c4241e`. Pending profiler job `1796499690` timed out during SSH banner exchange and never entered the GPU job. Its queued retry was stopped through Forge. The supervisor subsequently reported zero live jobs. [Checkpoint and transport evidence](gpu-unavailable-checkpoint.json)

Four distinct candidates passed and timed all seven workloads on the repaired card before the checkpoint. The best measured **0.6887 local SOL** at **5.2 µs**, against the exact seed's **0.6875** at **5.2 µs**. No candidate reached the live **0.786506** rank-10 cutoff, and the exact #106629 seed remains in place. [Best full-group candidate](round-00-dense-stride-split/b200-gpu2-job-1796498451.json) · [Same-card seed](b200-gpu2-seed-job-1796497492.json) · [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)
