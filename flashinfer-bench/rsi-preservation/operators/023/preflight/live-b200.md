# Nebius B200 preflight for operator 023

Native RSI snapshot `rsi-fb-023_261205-214553-e263`, seed
`4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639`.
Forge ran the card through its SSH job runner and the campaign's common GPU
lock. Both jobs reported NVIDIA B200, PyTorch 2.9.0+cu130, CUPTI, and the board
clock lock of SM 1500 MHz and memory 3996 MHz. These are development results
from the Nebius B200.

| Job | Mode | Result |
| --- | --- | --- |
| 1796479093 | Eager card reference | Passed all eight workloads under the reconstructed card. |
| 1796479263 | Preserved hybrid seed | Passed the first five workloads. The first Triton launch, at batch 14521, failed during launcher compilation. The judge stopped there. |

| Workload | Batch | Seed CUPTI span (µs) | Correctness |
| --- | ---: | ---: | --- |
| wl0 | 7 | 2.6 | Passed |
| wl1 | 1 | 2.8 | Passed |
| wl2 | 32 | 2.6 | Passed |
| wl3 | 18 | 2.6 | Passed |
| wl4 | 539 | 3.1 | Passed |
| wl5 | 14521 |  | Launcher build failed |
| wl6 | 11949 |  | Pending |
| wl7 | 64 |  | Pending |

The job runner's process status was `Succeeded` for the seed, while the card's
evaluated correctness verdict was `RUNTIME_ERROR`. A Forge process exit alone
does not certify the kernel. The exact compiler diagnostic was
`cuda_utils.c:6:10: fatal error: Python.h: No such file or directory`.
Remote Python 3.12.3 reports `/usr/include/python3.12` as its include
directory. `Python.h` is absent there and under `/usr/local/include/python3.12`.
Neither `python3.12-dev` nor `libpython3.12-dev` is installed. The host does
resolve `libcuda.so` and `libcuda.so.1`.

The optimization driver was interrupted in its NCU preflight before any role
turn. Resume after the shared header dependency is resolved and the seed's
actual verdict is green across all eight workloads. No candidate was staged for
official evaluation.
