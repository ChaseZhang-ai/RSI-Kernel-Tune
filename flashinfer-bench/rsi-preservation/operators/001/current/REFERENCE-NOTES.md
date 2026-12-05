# Operator 001 reference evidence

## B200 results tied to source

The packed CUDA seed with SHA-256 `e8cdfd8fd54725feb46ea6ad91cf93308ad89851a3657ba5dd1fee3ca252e44d` passed 7/7 at 0.615563 SOL in standalone submission 106232. Collections 107101, 107677 and 107909 contain the same bytes. The 107101 audit gives child 107102 a full 7/7 pass at 0.601085. The two recorded scores for these bytes provide a reason to pair local measurements and repeat marginal wins. [Seed receipt](../earlier-evaluations/initial-batch/result.json) · [Collection manifest](../../../campaign/collection-results/107101/manifest.json) · [Collection audit](../../../campaign/collection-results/107101/workload-audit.json)

| Official ID | Timed | Verified SOL | Archived student decision |
| ---: | ---: | ---: | --- |
| 107478 | 7/7 | 0.538098 | Increased batch-1 replication in that candidate from 8 to 32 CTAs, with disjoint stores. |
| 107847 | 7/7 | 0.530056 | Single-launch Triton, replicated stripes for batches 1 and 6, and packed two-row streaming with a masked tail. |
| 107709 | 6/7 | — | Triton port with packed FP32 and two-row reuse. Batch 1 returned a runtime error. |
| 107781 | 5/7 | — | Triton with warp-local rows and output stripes. Batches 6 and 12,383 returned runtime errors. |
| 107944 | 6/7 | — | Triton with single-row streaming and a stride-aware fallback. Batch 12,383 returned a runtime error. |

Each decision changes a larger source tree. Its aggregate result measures the whole candidate. The archived error records give workload IDs and statuses. They lack enough detail to diagnose the failing instruction or launch. [Export receipts and source snapshots](../submissions) · [Previous decision and result summaries](prior/B200_CAMPAIGN.json)

## Where latency matters

The archive supplies per-workload timings for collection child 106070. These timings belong to that child, whose aggregate was 0.598113. The standalone 106232 preservation receipt supplies aggregate and coverage. [Per-workload archive](prior/baseline-b200.json)

| Batch | 106070 latency (µs) | 106070 workload SOL | Estimated aggregate gain for 0.1 µs less latency |
| ---: | ---: | ---: | ---: |
| 1 | 2.880 | 0.535928 | 0.00143 |
| 6 | 2.752 | 0.550459 | 0.00150 |
| 34 | 2.896 | 0.529781 | 0.00148 |
| 64 | 3.008 | 0.496790 | 0.00142 |
| 79 | 3.040 | 0.503130 | 0.00141 |
| 12,383 | 23.280 | 0.791434 | 0.00077 |
| 16,254 | 29.840 | 0.779268 | 0.00071 |

The estimate uses `0.1 × S² / (7 × (T_b − T_SOL))`, with times in microseconds. Holding the five small-batch scores fixed and bringing both large batches to 1.0 SOL yields **0.659441**. Holding the two large timings fixed and reducing each small latency by the same proportion reaches **0.691217** at about **35.3%** less small-batch latency. Both calculations use the historical 106070 starting point. The large workloads already move at least 6.54–6.69 TB/s at those timings, counting two BF16 input rows and one BF16 output row per item and excluding weights. The B200 profile lists 8 TB/s nominal bandwidth. [Board baselines](PREFLIGHT.md) · [Public B200 ranking](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/210/B200)

## Seed disassembly and testable hypotheses

Offline NVRTC 13.3 compiled the exact seed `_CUDA` string with the launcher's `--gpu-architecture=sm_100 --std=c++17` flags. `cuobjdump --dump-resource-usage` and `--dump-sass` gave the following static results. The counts are instruction sites, including predicated sites.

| Kernel | Registers/thread | Stack/local bytes | Global vector loads/stores | CTA barriers | Shuffle / vector shared-load sites |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small` | 44 | 0/0 | 3/1 | 1 | 3/4 |
| `row_pair` | 63 | 0/0 | 5/2 | 1 | 10/2 |

Both paths lower the 32-byte vector operations to 256-bit global instructions and contain packed `FFMA2` and `FMUL2`. The prior NVRTC 12.9 topology certificate reported 48 registers for `small` and 63 for `row_pair`. Freeze the evaluator toolchain for resource comparisons. [Prior topology certificate](../runs/rsi-fb-001_261127-163052-859c/workspace/notes/seed_topology_certificate.md)

1. Price the small-path statistic handoff on the B200. The seed writes four partials per warp and each writer loads all 16 CTA partials through four vector shared-load sites. Completing one extra butterfly step before publishing would leave two partials per warp and trade a shuffle for less post-barrier shared work. Test this midpoint in the packed seed, preserve the existing aligned and fallback dispatch, and measure each small shape. The earlier GB300 report compared different endpoints of this tradeoff and found a small aggregate gain for the current schedule. [GB300 experiment record](../../../../../reports/flashinfer-bench-results/001_fused_add_rmsnorm_h2048/README.md)
2. Price output ownership separately from the reduction. The seed requests preferred width 4 on batches 1, 6 and 34. It uses 16, 12 and 68 CTAs on those shapes, and 128 and 158 CTAs on batches 64 and 79. Hold the reduction fixed and pair preferred-width and CTA replication changes individually, with particular attention to the underfilled batches 1 and 6. The archived 32-CTA experiment is a historical candidate and supplies no isolated comparison against the packed seed.
3. Test delayed BF16 weight widening in `row_pair` as a secondary lever. The two row fragments and common weights span the CTA handoff. Keeping the weights packed until their consuming epilogue may shorten the FP32 live range. A materially different register allocation or issue order in SASS would justify measuring the two large shapes. Keep the odd-tail guard, 32-byte vectors and single fused launch.

Start with a full-group B200 seed measurement, then require a seven-workload correctness pass and repeat paired cold-L2 measurements for each independently generated candidate. These coordinator hypotheses carry no candidate score. Native teacher guidance and student implementation will be recorded after the shared GPU is reachable.

## Reference provenance and role exposure

- The existing packed seed is Apache-2.0 and carries its CompoundingKernel-Explorer inspiration credit. The native prior manifest makes this approved warm start available to both roles. [Public seed](../../../../001_fused_add_rmsnorm_h2048/submission.py)
- The SOL example Triton and CUDA RMSNorm entries come from NVIDIA SOL-ExecBench commit `a9fa0804c793d438e70850c33fe34426e66d53dd`, Apache-2.0. The Triton example shows a simple destination-passing row reduction. The CUDA example documents warp-shuffle reduction at hidden size 4096. The AKO4X tiered row kernel comes from commit `ce030ebd855dffb7ba6bdaef7ba7504a92cb9393`, MIT, and targets hidden size 128. Their library metadata records licenses and exact source paths. [Triton manifest](../../../../../kernel_library/kernels/sol-example-triton-rmsnorm/meta.json) · [CUDA manifest](../../../../../kernel_library/kernels/sol-example-cuda_cpp-rmsnorm/meta.json) · [AKO4X manifest](../../../../../kernel_library/kernels/ako4x-rmsnorm-h128-triton_tiered_rows/meta.json)
- The repository's SM100 packed FP32 note certifies instruction lowering and scalar agreement for its probe. Its result supplies an implementation reference for packed arithmetic. [SM100 packed arithmetic note](../../../../../hw_kb/cuda/sm100/packed_f32x2_chain_single_asm.md)

This report stays in the coordinator archive outside the generated student `prior/`. No external code was incorporated. Any teacher-only result used in a round reaches the student through the native milestone or diagnosis process.
