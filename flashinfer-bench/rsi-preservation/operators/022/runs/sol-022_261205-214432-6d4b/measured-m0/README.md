# Measured M0 round

The student kept D0.1 at RSI commit `9196b8dec8c5d801c84369830efd56474feaff1a`. The archived [exact source](submission.py) is identical to the candidate from official submission #106855. Job 1796487076 passed and timed all eight workloads, with a 3.7 µs CUPTI device geomean and 0.6431 local SOL. The three confirmation jobs also passed and timed all eight, with local SOL from 0.6424 to 0.6433 and a median of 0.6427. The subsequent correctness monitor passed nine applicable profiles. [Sanitized GPU measurements](evaluation.json)

The first launch-trace attempt failed because the first Kineto session exported no CUDA kernel event even though the launch completed. The student initialized Kineto in a separate session, then re-ran the measurements. All eight observed grid and block shapes matched the teacher's prescribed launch geometry. The [launch trace test](notes/m0_launch.py) runs as `python3 notes/m0_launch.py` from the frozen card with the archived source installed as `kernel.py`. It uses the card's actual workload definitions. The reported performance came from the unmodified card's `all` mode, which runs the correctness checks and CUPTI timing through the same shared GPU lock.

The independent [teacher follow-up](milestone.md) adds D0.2 to certify the scalar live-set contract before the M0 gate. The measured run ended on its time budget before evaluating the new decision.

The B200 v1.1 fifth-place cutoff on 2026-12-06 was **0.750804 SOL** and excludes the synthetic SOL Bound. The confirmation median is 0.108104 below the cutoff, and the source is an existing official candidate. This round did not qualify for staging. [Live B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/231/B200)

Using the median confirmation job's rounded per-workload scores (1796489684), even replacing both bulk scores with 1.0 would raise the mean only to 0.6859 if the six smaller scores held fixed. Holding batch 539 and both bulk scores fixed, a common device span near 1.503 µs for batches 1–64 would reach the cutoff in the card's score formula. Allowing the batch-539 span to improve alongside those five moves the common span to about 1.705 µs with the two bulk scores held fixed. These are score sensitivities, not measured latencies.

## Current top-ten target

On 2026-12-06 the B200 v1.1 rank-10 cutoff was **0.738022 SOL**, submission #67218. The seed's 0.6427 median local estimate is 0.095322 below that cutoff. No existing distinct operator 022 source has a full-workload local result at or above it. The seed remains the control for subsequent comparisons under the same B200 clock, workload group and timing protocol. Preserve it whenever a trial regresses or falls within the measured spread. Use repeated measurements to establish a gain. [Live B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/231/B200)

With the same fixed workload groups as the sensitivity check above, the rank-10 cutoff corresponds to a common modeled span of approximately 1.628 µs for batches 1–64, or 1.818 µs for batches 1–539 if that route improves too. These values are projections from job 1796489684 and the card formula.
