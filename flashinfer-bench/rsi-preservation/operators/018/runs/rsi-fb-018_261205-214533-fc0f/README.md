# Operator 018 native B200 run

Forge reached the shared Nebius NVIDIA B200 through SSH, serialized its jobs under the shared GPU 0 lock, and verified 1500 MHz SM and 3996 MHz memory clocks. The frozen SOL-ExecBench card carries all 47 workloads. The B200 interpreter is PyTorch 2.9.0 with CUDA 13.0 and Triton 3.5.0.

The first NCU probe encountered a missing harness probe script in the generated card. The subsequent NCU preflight and first full evaluation reached the official trace input loader, where `safetensors.torch` raised `ModuleNotFoundError: No module named 'packaging'`. The first full evaluation produced no correctness or timing reading. Operator 018's next delivery uses the normal Forge submit environment override to add a run-scoped dependency path. On the remote interpreter, this path passed the PyTorch, Triton, CUPTI and `safetensors.torch` imports with `packaging` 26.4. The shared environment and the frozen evaluator were untouched.

The native student committed D01 before the newly authored teacher milestone became visible to that student's first prompt. Its source matches the earlier preflight candidate byte for byte. It changes only the existing long-route split size from 128 to 256 pages. The independently authored milestone was admitted after correcting its schema labels. The native student and milestone teacher each used the shipped separate-session Codex launcher at GPT-6.2 Sol medium. [Milestone](milestone.md) · [Exact D01 source](kernel.py) · [Initial run and job evidence](initial-environment.json)

The recorded initial attempt did not advance a candidate to the official dispatcher. The archived official warm start is submission 107617 with 47/47 coverage and 0.942347 SOL.
