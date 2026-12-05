# Operator 002 · Native B200 round

The [teacher milestone](../2026-12-05-b200-bootstrap/milestone.md) was admitted into native run `sol-operator-002_261205-214323-cc66`. Teacher and student launchers use gpt-6.2-sol with medium effort. Forge delivered jobs over the shared Nebius B200 GPU-0 SSH queue. The card read back the required 1500 MHz SM and 3996 MHz memory clocks. Job logs show NVIDIA B200 CC 10.0, PyTorch 2.9.0+cu130, Triton 3.5.0 and CUPTI Python available.

## M0 student probe

The independent student kept the archived seed byte-identical to official submission #106240 and wrote [seed_smoke.py](workspace/notes/seed_smoke.py) in workspace commit `eaa486c`. It uses dense BF16 fixtures for all 14 official batch sizes and an additional strided BF16 fixture. It synchronizes each launch and uses an untimed profiler trace to verify kernel count and CTA geometry.

Forge GPU job `1796479511` executed the dense launch loop through all 14 batch sizes. At the strided case, Triton generated `__triton_launcher.c` and GCC failed with `fatal error: Python.h: No such file or directory` while searching `/usr/include/python3.12`. The job ended before it emitted a probe verdict or profiler comparison. This is an environment build failure. The student did not change the kernel or run the official workload timing in this job.

## Profiling setup

The card generator omitted the repository's existing `eval/ncu_probe.py` from this run's snapshot. Its NCU capability command in job `1796479075` failed with `[Errno 2] No such file or directory`. The subsequent native NCU entry in job `1796479154` passed the launch preflight. The operator-local task card for future snapshots now includes the existing probe helper from `src/rsi_kernel_tune/card_template/eval/ncu_probe.py`. The live run's judge, timer and kernel were left as frozen.

The first GPU round remains in progress. This snapshot contains no new correctness verdict, SOL estimate or official result.

## Post-fix smoke reached the SSH deadline

The student retried without kernel changes. On job `1796479869`, workspace commit `ebba61b` confirmed the CPython headers were absent at the time. The coordinator installed matching Python 3.12 development headers. The next job, `1796480158` at workspace commit `1abe7b7`, used the [updated smoke](workspace/notes/seed_smoke_postfix.py), which located `/usr/include/python3.12/Python.h` and selected the normal Triton launcher.

The remote process waited on the shared GPU lock from about 22:16:22 to 22:49:19 China Standard Time. A read-only observation during the wait counted 39 processes waiting on the shared lock and one holder. After acquiring the lock, the job read back 1500 MHz SM and 3996 MHz memory clocks and printed the selected headers and seed hash. Forge then stopped it at its 1,980-second SSH deadline, leaving no smoke verdict. This attempt did not reach full-card correctness or timing.

The SSH direct runner starts its wait timeout before the remote `flock` acquires the shared GPU. The supervisor issue records the queue deadline as the remaining blocker. No official submission was staged.

## December 6 retry and top-five cutoff

Forge job `1796482266` passed the student's [launch smoke](workspace/notes/seed_smoke_pass.py) at workspace commit `60abb6f`. It traced one kernel per nonempty call across 14 dense batch-size fixtures and one strided fixture, plus zero launches for empty input. Triton used the installed Python 3.12 headers. The B200 reported the required 1500 MHz SM and 3996 MHz memory clocks. [Sanitized launch evidence](seed-smoke-b200.json)

The numerical full-card gate still awaits its own Forge result. The smoke tests launches and synchronization and does not establish local or official SOL. The prior smoke-delay supervisor issue was cleared after the successful retry.

The [December 6 cutoff snapshot](top-five-2026-12-06.json) puts ranked fifth at **0.899282 SOL**, submission #41315. A distinct all-correct, all-timed candidate that reaches that score locally qualifies for the central dispatcher to recheck against the live board. [NVIDIA B200 v1.1 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/211/B200)

The campaign subsequently changed the objective to top ten. The [current December 6 snapshot](top-ten-2026-12-06.json) records rank 10 at **0.892465 SOL**, submission #73723. The local scoring gate uses this cutoff and requires a distinct source, all 14 workloads correct and timed, and a repeatable gain over the strongest seed under the same clock and timing protocol. The central dispatcher rechecks the live board. [NVIDIA B200 v1.1 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/211/B200)

## Dedicated GPU assignment hold

Operator 002 has no dedicated assignment. The local Forge controller was suspended at the assignment checkpoint while its already launched NCU preflight, job `1796492854`, was left with the locked SSH runner to finish. The completed and archived result is the B200 launch smoke in job `1796482266`. No native iteration, full-card correctness or timing result, or dispatcher handoff was available at the checkpoint. Resume requires both a coordinator assignment to a healthy card and a supervisor permit. [Assignment checkpoint](assignment-checkpoint.json)
