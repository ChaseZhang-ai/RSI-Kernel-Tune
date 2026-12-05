# Native B200 run checkpoint

The source-mode run cleared the full KB lint and used the repository's shipped NCU smoke probe on physical SM100. The native loop verified that the job overlay matched the generated card and queued its environment check before teacher distillation.

The standalone seed benchmark job **1796479926** used the operator-local `packaging==25.0` dependency, loaded its first workload, and reached Triton's C launcher build. GCC then reported `fatal error: Python.h: No such file or directory`. The campaign coordinator installed the matching Python 3.12 development headers. A read-only GCC syntax check of `#include <Python.h>` through the authorized B200 connection succeeded after that fix. The failed benchmark emitted no seed timing or numeric verdict.

At the campaign supervisor's drain hold, I checkpointed the local drivers and left the submitted jobs intact.

| Job | Preserved work |
| --- | --- |
| 1796480036 | Older run's independent student seed launch smoke. |
| 1796480062 | Source-mode run's environment check, recorded as in-flight for native adoption. |
| 1796480232 | Standalone seed cold-start probe with the job-local Python dependency. |

The resumed native controller checks the supervisor gate before starting and at the boundaries before teacher distillation, a teacher meta step, or a new student iteration. It leaves each in-flight phase intact. No optimized source or official evaluation was staged at this checkpoint.

## Top-five campaign endpoint

On 2026-12-06 the fifth-ranked B200 v1.1 entry was GLM | ZWarp at **0.935353 SOL**. The native run retains its device-latency guidance. Qualification for the central dispatcher uses the live fifth-place score and all 48 passing and timed workloads. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/222/B200)

Job **1796480062** completed its detached environment check, and Forge adopted it on resume. Job **1796482634** completed the native NCU profiling preflight on the seed. The standalone cold-start probe **1796480232** made its first successful seed call in 1.529 seconds under the B200 clock lock. These diagnostics carry neither the full numeric verdict nor the aggregate SOL estimate.

## Top-ten campaign endpoint

The coordinator superseded the top-five goal with top ten. On 2026-12-06 the tenth-ranked B200 v1.1 entry was Donglin Zhuang at **0.926614 SOL**. The controller carries this score and requires a repeatable gain over the strongest measured seed under the same B200 protocol before promotion. Job **1796491949** (profiling probe) and job **1796492021** (untouched 48-workload seed benchmark) were preserved when the controller was checkpointed to update the teacher and student prompt. The revised controller waits on the supervisor gate. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/222/B200)
