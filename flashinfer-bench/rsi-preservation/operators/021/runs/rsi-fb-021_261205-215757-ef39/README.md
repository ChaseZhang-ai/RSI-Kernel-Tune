# RSI B200 run rsi-fb-021_261205-215757-ef39

The shared Nebius runner reached the NVIDIA B200 and read back the required 1500 MHz SM and 3996 MHz memory clocks. The card found CUPTI and retained all 14 official workloads. The initial NCU capability probe referenced a missing `eval/ncu_probe.py` in the generated card. The native loop continued and its remote job-environment check passed.

The independent teacher's code-free [pre-run guidance](../2026-12-05-b200-bootstrap/teacher-recon.md) preceded this run. Since this run's card declared no source oracle, the native loop began with student iteration 0. The student used the shipped Codex backend with `gpt-6.2-sol` requested at medium effort and committed D0.1 as `5f13278137ea7340d75f3547edca6309eb91aae7` in the run's workspace. The [archived candidate](D0.1-kernel.py) uses a one-pass standard Triton implementation with batch-tiered tiles and FP32 RMS and weighting. Its SHA-256 is `c66cb6c441f0bf8cf0b91424b9ee573dcb64672340c176e9425b49fabeaf9e8b`.

| B200 job | Exact input | Result |
| --- | --- | --- |
| 1796479602 | D0.1 | Triton launcher build failed at workload 0, batch 192 |
| 1796479775 | Preserved exact seed | Same launcher build failure at workload 0, batch 192 |

Both evaluations called GCC to compile Triton's generated `__triton_launcher.c` for CPython 3.12. GCC searched `/usr/include/python3.12` and emitted `fatal error: Python.h: No such file or directory`. The evaluator reported `RUNTIME_ERROR`; the remaining 13 workloads and performance timing did not run. Separately, all 16 preserved seed variants lowered to SM100 cubins with Triton 3.5.0 on the coordinator CPU.

The coordinator stopped this run after confirming the shared launcher build blocker and preserved the exact source. No candidate was promoted or staged for official dispatch. The shared environment requires the interpreter's matching CPython development headers. The next native card locally declares a teacher-only oracle so the native teacher can distill before student implementation.
