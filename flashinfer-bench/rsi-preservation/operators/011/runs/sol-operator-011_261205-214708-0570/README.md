# Operator 011, native RSI decision D0.1

The independent teacher diagnosed the missing M0 milestone and authored the
[replacement milestone](milestone.md). A separate student session submitted
a single-launch tiled Triton GEMM with complete K reduction per CTA, FP32
accumulation, and destination-passing FP16 stores.
[Student source](kernel.py) · [Round provenance and GPU job IDs](round.json)

Triton 3.5.0 emitted SM100 cubins for all 43 dispatches. The maximum
reported shared allocation was 49,168 bytes per CTA.
[Compile-only results](compile-sm100.json)

The exact 107615 seed's locked Nebius recheck stopped in the first
workload because GCC could not find the Python 3.12 development headers
while compiling Triton's launcher. Locked D0.1 evaluation job 1796479676
reproduced that build error on M=256 in correctness round 0. It timed
zero workloads. D0.1 awaits a replay after the shared compiler environment
is repaired. Official submission 107615 remains the confirmed seed.

The first post-repair smoke retry, job 1796480157, reached the remote lock
queue and timed out after 1,980 seconds without starting the benchmark.
[Exact smoke test](m0-smoke.py)

The December 6 campaign check targets the public fifth-place B200 v1.1
score, **0.661728** from submission **75984**. The synthetic SOL reference
is excluded. Staging requires all 43 workloads to pass and time on the
local B200 and a local mean score that meets the live cutoff.
[NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/220/B200)

A second post-repair smoke retry on the exact D0.1 source, job 1796482210,
completed calls and synchronized for M=1, 35, 256, and 8192 on the locked
B200. The probe verified the Python 3.12 header and reported `PROBE PASS`.
Its scope was launch verification. The full-workload gate and timing still
have to run. [Exact successful probe](m0-smoke-retry.py)

For the same D0.1 source, locked B200 preflight job 1796492337 captured
eight NCU samples at M=256. Median kernel active time was 141.360 µs.
This profile covers the representative workload. Full-workload correctness
and SOL timing are pending.
[Sanitized NCU evidence](b200-ncu-1796492337.json) · [Current checkpoint](../../current/CHECKPOINT.md)
