# Operator 018 native B200 run

Forge reached the shared Nebius NVIDIA B200 through SSH, serialized its jobs under the shared GPU 0 lock, and verified 1500 MHz SM and 3996 MHz memory clocks. The frozen SOL-ExecBench card carries all 47 workloads. The B200 interpreter is PyTorch 2.9.0 with CUDA 13.0 and Triton 3.5.0.

The first NCU probe encountered a missing harness probe script in the generated card. The subsequent NCU preflight and first full evaluation reached the official trace input loader, where `safetensors.torch` raised `ModuleNotFoundError: No module named 'packaging'`. The first full evaluation produced no correctness or timing reading. Operator 018's next delivery uses the normal Forge submit environment override to add a run-scoped dependency path. On the remote interpreter, this path passed the PyTorch, Triton, CUPTI and `safetensors.torch` imports with `packaging` 26.4. The shared environment and the frozen evaluator were untouched.

A later diagnostic reached Triton launcher compilation and failed at `Python.h`. The operator-only `CPATH` overlay uses the exact Ubuntu `libpython3.12-dev` version installed for the target Python interpreter. The package matched the Ubuntu index checksum. On the B200 host, Triton compiled and imported a small CPython extension with that overlay. This was a CPU-side build check. [Ubuntu header package](https://snapshot.ubuntu.com/ubuntu/20261201T000000Z/pool/main/p/python3.12/libpython3.12-dev_3.12.3-1ubuntu0.17_amd64.deb)

The native student committed D01 before the newly authored teacher milestone became visible to that student's first prompt. Its source matches the earlier preflight candidate byte for byte. It changes only the existing long-route split size from 128 to 256 pages. The independently authored milestone was admitted after correcting its schema labels. The native student and milestone teacher each used the shipped separate-session Codex launcher at GPT-6.2 Sol medium. [Milestone](milestone.md) · [Exact D01 source](kernel.py) · [Initial run and job evidence](initial-environment.json)

The recorded initial attempt did not advance a candidate to the official dispatcher. The archived official warm start is submission 107617 with 47/47 coverage and 0.942347 SOL.

The unchanged warm start passed a locked B200 smoke probe for synthetic cases matching all 47 workload shapes. The probe synchronized each launch and did not check numerical agreement or record latency. M0 full-card job `1796480347` is the separate official-protocol local evaluation. [Smoke source](notes/m0_warm_start_smoke.py) · [Smoke evidence](warm-start-smoke.json)

M0 job `1796480347` eventually acquired the GPU lock. It passed correctness on five workloads and timed four with CUPTI. The outer SSH deadline includes lock wait and expired before the card could issue its full result. There is no aggregate or promotion evidence from that delivery. [Partial result](partial-M0.json)

The NCU diagnostic job `1796482355` exhausted its SSH deadline while waiting for the GPU lock. Forge then stopped this one-hour run on budget with zero green KEEP records. The outer deadline failure left the benchmark verdict unavailable. [Run completion](run-completion.json)
