# Operator 009 B200 startup

The native runner reached the Nebius NVIDIA B200, compute capability 10.0, through the campaign's shared SSH runner and GPU lock. The remote card reported PyTorch 2.9.0 with CUDA 13.0, CUPTI available and observed clock locks at 1500 MHz SM and 3996 MHz memory.

| Check | Job or run | Result |
| --- | --- | --- |
| Native NCU capability probe | 1796479065 | NCU launched, but the generated card omitted `eval/ncu_probe.py`. The process exited with code 2, and the run selected timing-only mode. |
| Native job environment | 1796479105 | The framework reported launch-target preflight OK, but the underlying NCU run exited 1 after GCC reported missing `Python.h`. |
| Exact seed cold start | 1796479114 | GCC failed to build Triton's CUDA launcher with `cuda_utils.c:6:10: fatal error: Python.h: No such file or directory`. Python 3.12.3 reported `/usr/include/python3.12` as its include path. The job produced no timing. |
| Exact seed full card | 1796479327 | The first workload, M=6, hit the same launcher build error. The card reported no timings for the 25 workloads. |
| Local compile-only check | Triton 3.5.0, target SM100 | All 12 seed configurations compiled to `sm_100a`. This test did not initialize the remote launcher or measure the GPU. |

The created leaderboard card also lacked an explicit source oracle. The first native student turn returned `EXHAUSTED` because no teacher milestone existed and left the seed unchanged. The native teacher subsequently diagnosed the stalled initial phase and wrote the archived seed-certification milestone. The local card for run `rsi-fb-009_261205-220324-74ff` now points the teacher at the existing source and includes the unmodified repository NCU probe. Both Codex roles request `gpt-6.2-sol` at medium effort. The card still gates all 25 workloads with the original judge and timing path.

The exact seed remains SHA-256 `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe`. This startup record carries no new candidate, measured score, or official evaluation ID.

## Seed recheck after launcher recovery

An operator-private copy of Ubuntu's matching `libpython3.12-dev` package resolved GCC's missing include. The package was retrieved from Ubuntu Snapshot, verified against the host APT index SHA-256 and unpacked without installing it. An operator-private wrapper sourced the campaign's shared env.sh and supplied the include path. The shared GPU lock, clocks and evaluation files were retained. The campaign coordinator also installed the matching headers in the shared environment for later jobs.

- Probe **1796479776** reported a 1.633 s cold start.
- Full-card job **1796479989** passed and timed **25/25**, including M=6, 63 and 14,915. The measured CUPTI kernel-span geometric mean was **24.824 µs**. The local score estimate was **0.3952**. This was a single development repeat. [Workload results](b200-seed.json)
- Job **1796479807** in the corrected run `rsi-fb-009_261205-221007-903c` returned real NCU metrics with the restored probe. The task uses the verbatim warmstart, so the framework's built-in rule for disabling oracle-derived generic KB tokens applies. Static KB lint and agent visibility checks remain enabled.
- The original coordinator was checkpointed after the supervisor requested queue drain. Its detached student probe **1796480006** completed and reported synchronous launches for all 25 workloads. The probe captured no activities and emitted conflicting PASS and FAIL markers. It does not certify launch topology, and the student left the candidate source unchanged. The corrected run retains the independent teacher–student sequence under the supervisor gate.
