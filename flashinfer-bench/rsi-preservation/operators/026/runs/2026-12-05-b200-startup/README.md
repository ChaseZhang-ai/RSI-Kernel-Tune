# Operator 026 B200 startup

The prepared native RSI run `rsi-fb-026_261205-214959-8077` started on the shared Nebius B200 with the original #106239 seed. Both roles are configured for GPT-6.2 Sol at medium effort. SSH verified compute capability 10.0. Native jobs verified SM/memory clocks of 1500/3996 MHz and detected CUPTI with PyTorch 2.9.0+cu130.

| Run / job | Result |
| --- | --- |
| Native RSI `1796479091` | The generated leaderboard card omitted `eval/ncu_probe.py`. The local task now includes the byte-identical canonical probe from `src/rsi_kernel_tune/card_template/eval/ncu_probe.py` for subsequent runs. |
| Coordinator seed `rsi-fb-026_261205-215859-15af` / `1796479139` | The native all-workload evaluator stopped at `wl0` (batch 7) on the first Triton launch. Its final verdict was `RUNTIME_ERROR`, with zero workloads timed. |
| Native RSI `1796479202` | Nsight Compute reached the seed launch and captured the underlying build error from Triton 3.5.0 while compiling `cuda_utils.c`: `fatal error: Python.h: No such file or directory`. A read-only host check confirmed `/usr/include/python3.12/Python.h` was missing and the CUDA driver library was present. |

The preserved seed and the two archived trials await a successful native seed run after the compiler dependency is available. No candidate entered the official submission queue during this startup check.

## Compiler dependency restored

The campaign coordinator installed matching Python 3.12 development headers. A read-only check verified that `Python.h` is readable and that the shared `env.sh` selects Python 3.12.3, Triton 3.5.0, and safetensors 0.7.0. At the first post-repair check, the operator supervisor gate was open and reported one live Forge job. Seed smoke job `1796480146` remained in the original RSI run, queued on the shared GPU lock. The earlier two smoke failures (`1796479529` and `1796479837`) preceded the header repair. The retry has yet to establish successful Triton JIT execution. No candidate was queued for official evaluation.
