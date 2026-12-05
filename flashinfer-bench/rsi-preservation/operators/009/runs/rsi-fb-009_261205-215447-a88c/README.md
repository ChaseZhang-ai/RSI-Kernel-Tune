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
