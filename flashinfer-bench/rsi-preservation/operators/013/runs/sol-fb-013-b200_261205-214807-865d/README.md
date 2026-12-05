# B200 launch and environment diagnosis

The native Forge SSH runner reached physical NVIDIA B200 on the shared GPU lock and verified core 1500 MHz and memory 3996 MHz. The CUDA interpreter reported PyTorch 2.9.0+cu130 and CUPTI Python availability.

| Run step | Native job | Observed result |
| --- | --- | --- |
| Card NCU probe | 1796479072 | The generated card lacked the shipped `eval/ncu_probe.py`. |
| Profiling environment preflight | 1796479148 | `eval/ncu_run.py` reached safetensors input setup. `safetensors.torch` raised `ModuleNotFoundError: No module named 'packaging'` at `from packaging.version import Version`. |
| Independent seed cold start | 1796479184 | Same missing dependency while setting up workload inputs. |
| Independent seed 48-workload evaluation | 1796479442 | Same missing dependency before the evaluator emitted a workload verdict. |

The first student Codex session used `gpt-6.2-sol` at medium effort and returned exhausted at D0 because there was no eligible milestone. The card had no teacher oracle, which caused the native driver to skip distillation. Its subsequent independent teacher session used the same requested model and effort and produced the [M0 milestone](milestone.md) as a recovery patch. It asks the student to demonstrate seed launch completion before the full unchanged correctness gate. No kernel commit or score resulted from these launch steps. The RSI workspace base is `1f52290` and its seed SHA-256 is `0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c`.

The next generated task includes the shipped NCU probe and points native source-mode distillation at the archived public implementation with equivalent copies included in the student deny list. The installed warmstart and public scoring baseline retain their existing roles. The alternate run is `sol-fb-013-b200_261205-220506-fcf7`. The shared environment dependency was reported without changing that environment.

The next independent student session implemented the [seed smoke probe](workspace/notes/seed_smoke.py) in workspace commit `ae2ed41` and submitted it through the native probe branch. Job **1796479745** reached physical B200 with the prescribed clocks. It stopped when the card tried to load the first safetensors input and hit the same missing `packaging` dependency. There was no candidate kernel edit in this attempt.

The detached retry, job **1796480036**, completed while the campaign gate was draining. The exact seed launched and synchronized successfully on **48/48** official workloads, including wl12 and its matched control wl11. The probe exercised tiny direct, grouped direct, row-split and packed producer–merge paths under verified B200 clocks. This was a launch-completion certificate. The numeric and CUPTI timing gates are still required. [Sanitized per-workload evidence](b200-seed-smoke.json)

The [exact retry probe](workspace/notes/seed_smoke_retry.py) came from workspace commit `aedc394f134c63a010dd1bfeee340f4cefd775d8`. For this diagnostic the student used the card's Torch-only safetensors reader with the exact index tensors and kept the evaluator and submission source unchanged.
