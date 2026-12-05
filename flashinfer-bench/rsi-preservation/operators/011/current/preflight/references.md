# Operator 011 reference review

The seed for the next native RSI round is the exact source from official B200
submission **107615**, which scored **0.405368** with 43/43 workloads. The
public rank-one result, **76745**, is **0.699016** with a displayed latency of
52.806 µs. Its public submission response exposed the aggregate score and
latency. The source download returned HTTP 401, and the public response
provided no per-workload timings. The rankings establish the target score.
[NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/220/B200)
· [Official submission metadata](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions/76745)

## Existing implementations and provenance

| Source | Relevant technique and evidence |
| --- | --- |
| [Track submission](../../../../../011_gemm_n28672_k4096/submission.py) and [operator report](../../../../../../reports/flashinfer-bench-results/011_gemm_n28672_k4096/README.md) | Direct GEMV, pointer-based small-M MMA, weight-first MMA, and warp-specialized persistent TMA. The report identifies the original weight-first and pipeline sources and records GB300 screening cases. |
| [Exact B200 seed](../kernel.py) and [B200 submissions](../../submissions/) | Fingerprinted source variants, official coverage, and decisions. The exact 107615 seed adds complete-row pointer paths at M=16 and M=64. |
| [Archived native RSI runs](../../runs/) | Teacher milestones and student records describe how the implementations were reached. Use the native role rules when consulting them. |
| [ForgeKernel H100 FP16 GEMM](../../../../../../kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/meta.json) | Apache-2.0. The historical source for grouped persistent scheduling and operand staging. Hopper MMA and its resource readings apply to the H100 implementation. |
| [ForgeKernel B200 grouped FP4 GEMM](../../../../../../kernel_library/kernels/forgekernel-gemm-fp4_grouped_gemm-b200/meta.json) | Apache-2.0. Useful as an SM100 pipeline reference. The FP4 payload, scaling and arithmetic differ from this dense FP16 operator. |
| [SM100 Triton TMA notes](../../../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) and [CuTe DSL CTA-pair notes](../../../../../../hw_kb/cutedsl/sm100/tcgen05_umma_issue_cta_pair.md) | The Triton notes cover when TMA and warp specialization pay. The CuTe DSL notes show the leader/peer handoff and multicast commit required when both CTAs wait on completion. |
| [Triton tcgen05 tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/06-tcgen05.py) and [warp specialization tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py) | MIT per the [upstream license](https://github.com/triton-lang/triton/blob/main/LICENSE). Examples of TMA operand staging, Tensor Memory, separate warp roles, and pipelined stores. Verify API availability against the board's fbtriton build before relying on either example. |

## B200 observations

- **107868** changed one entry in the seed's persistent dispatch table,
  narrowing the N tile from 256 to 128 for the nine workloads with
  `64 < M <= 128`. All 43 workloads timed, and SOL fell by 0.013386. This
  result rules out repeating that exact tile change by itself.
- **107823** took another approach to those nine workloads with standalone
  TMA. Its official runtime errors included M=70 and M=72 in the modified
  range, plus M=2 and M=35 outside it. **107742** changed staging only for
  `128 < M <= 256` and reported an error at M=16. Earlier trial **105844**
  had missing CUPTI activity at M=112. A failure outside a modified range
  warrants a replay of the exact source before attributing it to the change.
  [Official decision and outcome archive](B200_CAMPAIGN.json)
- Earlier collection child **106080** timed 42/43. It measured 55.7–56.2 µs
  at `64 < M <= 128`, 82.1–83.8 µs at `128 < M <= 256`, and
  194.0–1,287.0 µs for the four larger workloads. Its M=56 case lacked
  timing activity. These measurements are from that earlier exact variant.
  Submission 107615 still needs a fresh B200 per-workload anchor.
  [Earlier B200 workload traces](../prior/baseline-b200.json)

## Questions for the next B200 round

1. Re-anchor 107615 across all 43 workloads and identify the largest
   contributor to the mean score gap. The B matrix alone is 224 MiB, a
   nominal 29.4 µs streaming bound at 8 TB/s before clocks, arithmetic and
   output traffic. For small M, compare achieved read bandwidth and
   repeated reads before adding more pipelining. Preserve FP32 accumulation
   and exact destination-passing behavior.
2. Examine the 16 workloads with `128 < M <= 256` first if the seed confirms
   the older mid-M latency step. Each seed N tile spans 128 columns, giving
   448 output tiles with two M tiles. On 148 SMs, 444 assignments fill three
   waves and four remain. Profile the tail occupancy and actual L2 traffic
   before testing a scheduling change. Candidate mechanisms include keeping
   more of a weight tile available for the adjacent M tile or pairing CTAs
   to share weight traffic. The archived GB300 two-CTA Triton variants
   failed lowering, so first prove an SM100 build and one real execution
   with the intended compiler. The seed's 213,124-byte peak shared-memory
   footprint also constrains occupancy. [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
3. Treat the four large-M workloads as a separate experiment. Inspect
   partial-row epilogues at M=2053 and M=2379 and Tensor Core utilization at
   M=8192. Compare a permitted FP16 library dispatch as a standalone
   candidate through the frozen evaluator if it helps establish the
   ceiling of the custom path. Run full-workload correctness and official
   B200 scoring before promoting any change.

This coordinator review records prior evidence and hypotheses for teacher
evaluation. It contains no copied external kernel code and no independent
teacher or student turn. Archived teacher material stays outside the student
card. Any teacher-only findings reach the student through native RSI guidance.

## Top-ten qualification and comparison

The December 6 qualification cutoff is **0.651060 SOL**, set by public
B200 v1.1 submission **82341** at rank 10. SOL Bound is excluded.
[NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/220/B200)

The strongest validated seed remains exact submission 107615. Use a fresh
locked B200 replay of that source as the comparison for new candidates.
Keep all 43 workloads, 1500 MHz SM and 3996 MHz memory clocks, and the same
cold-L2 CUPTI timing and input generation for both sources. Repeat close
comparisons under the same settings and preserve the seed if the measured
gain fails to repeat beyond run-to-run variation. Archive regressions
against their exact source and job IDs.

The local qualification score is the arithmetic mean of the board's
per-workload SOL formula over all 43 workloads. Central submission
requires all 43 workloads to pass and time, a cutoff recheck, and the
exact candidate source hash. The dispatcher records official scoring.
