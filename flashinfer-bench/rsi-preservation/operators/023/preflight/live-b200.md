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

## Dependency recovery

The coordinator installed the matching shared headers. The worker verified
that `/usr/include/python3.12/Python.h` is readable. Before the shared fix, a
run-local fallback was prepared from the exact Ubuntu development package
`libpython3.12-dev 3.12.3-1ubuntu0.17`. The package was checked against the
APT index hash and its headers passed a GCC include probe. The overlay
sourced the common benchmark environment and only added the private header
search paths. It did not change the interpreter or the GPU lock.

Job 1796480097 lost its SSH transport before producing a card verdict.
Retry 1796480136 remained under Forge control after the shared fix. The native
run returns to the shared environment after the seed recheck and consults the
campaign supervisor before starting each independent Codex turn.

## Top-five campaign update

The live B200 v1.1 board on 2026-12-06 lists submission 112045 at rank five
with 0.885284 SOL. The synthetic SOL Bound is excluded. The gap from preserved
official submission 106230 (0.829062) is 0.056222. The worker compares a new
full-workload local reading to the cutoff, and the dispatcher rechecks the
live cutoff before using an official attempt.
[Official B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/232/B200).

Retry 1796480136 entered the locked GPU script after its queue wait, but Forge
hit its overall 1980-second deadline before the evaluator reported any
workload or final verdict. That attempt cannot support an updated baseline.
The stale queue issue was cleared after the job ended. The supervisor opened
operator 023, and fresh seed replay 1796491894 was queued with the common
remote environment and the repaired shared Python headers.

The unchanged seed passed and timed 8/8 workloads in shared-environment job
1796491894. It recorded 0.8356 local SOL and a 4.2 µs geometric-mean
CUPTI span at the board clock lock. The supervisor then opened the
native RSI run. The seed falls below today's 0.885284 cutoff.
[Sanitized per-workload evidence](b200-seed-1796491894.json).

## Top-ten campaign update

The later 2026-12-06 cutoff check lists rank ten as submission 63515 at
0.880019 SOL on B200 v1.1, excluding the synthetic SOL Bound. This supersedes
the rank-five qualification target. The recovered seed's development reading
of 0.8356 SOL is 0.044419 below the new cutoff and remains the strongest
measured starting point under the current Nebius protocol.

A candidate needs all eight workloads to pass and time. Compare each trial
against the strongest measured seed under the same clock, workload and CUPTI
protocol and confirm a gain against repeat noise. Keep the seed for noisy
or regressing trials and archive what those runs establish. Stage qualifying
distinct source through the central dispatcher.
[Official B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/232/B200).
