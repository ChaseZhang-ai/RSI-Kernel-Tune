# D0.1 seed launch evidence

The probe in `notes/d01_launch_smoke.py` verified that `kernel.py` matched the source hash for B200 submission 106583 (`a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0`). That submission timed all eight workloads and scored 0.678822 SOL. Submission 106685 reported `RUNTIME_ERROR` for `wl2` (`042aaf83-e452-482a-844f-0267918beaf2`) and timed seven workloads. The failed source is absent from the supplied campaign inputs, and the grader provided an empty error detail. The failure stage and cause remain unknown.

## Synchronized launches on GB300

The driver returned `PROBE PASS max_diff=n/a`. The probe ran the aligned `wl2`, unaligned `wl2`, and remaining official workloads in fresh processes using card inputs and the current PyTorch stream. It separated compilation, module load, launch, and stream synchronization in the job output. All eight aligned card launches and the unaligned `wl2` launch completed stream synchronization.

| `wl2` route | Pointer residues modulo 32 | Entry and launch | Grid | Block | Dynamic shared memory | Cluster and scheduling |
| --- | --- | --- | --- | --- | --- | --- |
| Aligned | `(0, 0, 0, 0)` | `split_four` via `cuLaunchKernelEx` | `(32, 4, 1)` | `(448, 1, 1)` | 0 bytes | `(1, 1, 1)`, load balancing |
| Unaligned | `(2, 2, 2, 2)` | `_unaligned_row` via Triton | `(32, 1, 1)` | `(256, 1, 1)` | 32 bytes on the SM100 build | 1 CTA |

The runner reported two active CTAs per SM for `split_two` on `wl7`, with 46 registers per thread, 56 bytes of static shared memory reported by the driver, and zero local bytes.

## SM100 export and resource bounds

The probe built the native seed for CC 10.0 and compiled `_unaligned_row` separately for CC 10.0 with eight warps. `cuobjdump` reported the following resources. The residency bounds use the register, shared-memory, thread, warp, and CTA ceilings and may be reduced by hardware allocation granularity or cluster scheduling. No route allocates tensor memory or a global workspace.

| Entry | Threads per CTA | Registers per thread | `SHARED` in `cuobjdump` | Dynamic shared memory | Local bytes | B200 CTA upper bound per SM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `whole_row` | 224 | 50 | 1052 B | 0 B | 0 | 5 |
| `split_two` | 448 | 46 | 1080 B | 0 B | 0 | 3 |
| `split_four` | 448 | 46 | 1080 B | 0 B | 0 | 3 |
| `_unaligned_row` | 256 | 105 | 1024 B | 32 B | 0 | 2 |

This probe certifies launch completion on the runner and compilation for the export target. The numeric check is the M0 gate, and exact-source B200 runtime coverage for any later candidate requires its own official result.
