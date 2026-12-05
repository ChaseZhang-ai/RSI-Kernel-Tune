# Reference review and large-M experiment

The public leaderboard target from the December 5 B200 v1.1 snapshot is ForgeKernel #67783 at 0.624955 SOL. The reference to reproduce on B200 is archived campaign seed #107418, which timed 42 of 43 workloads. Its M=32 failure recurred in #107948 after the medium-size path switched to direct Triton. The archived runner detail is empty, so the paired unchanged-seed and library-control replay remains the first experiment. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/216/B200) · [Seed evaluation](../../submissions/da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda/result.json)

## Implementation provenance

| Source | Relevant evidence |
| --- | --- |
| [Checked-in operator submission](../../../../../007_gemm_n4096_k4096/submission.py) and [preserved seed](../../current/kernel.py) | M=1 vector GEMV, four-way intra-CTA K split for thin workloads, weight-first persistent TMA at medium sizes, and a segmented TMA epilogue on the 128×256 large tile. The preserved seed includes the B200 worker-cap override. |
| [Operator reports](../../../../../../reports/flashinfer-bench-results/007_gemm_n4096_k4096/README.md) | The revised submission passed 43/43 on GB300. The 32-column segmented epilogue helped the largest shape on that device. The released source's B200 collection and standalone trials lost timing on different sets of workloads. The archived four-CTA multicast design timed out at its first launch. |
| [H100 FP16 GEMM library metadata](../../../../../../kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/meta.json) | Apache-2.0, OpenBMB/ForgeKernel commit `5997d28d40cdad7a3371645f2c461b061ecebbd0`. Its persistent rasterization, producer-consumer pipeline and staged store informed the existing seed. Its Hopper MMA and fixed device geometry are architecture-specific. |
| [SM100 TMA and UMMA stages](../../../../../../hw_kb/cutedsl/sm100/pipeline_tma_umma_stage_count.md), [SM100 TMEM readout](../../../../../../hw_kb/cutedsl/sm100/tmem_readout_segment_live_set.md) and [SM100 Triton TMA](../../../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) | Look at producer stalls before trading stages for capacity. Account for epilogue live registers separately from the accumulator and operand rings. The Triton note is pending GPU certification. |
| [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy) and [Triton Gluon warp specialization tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py) | Hardware occupancy limits and public producer/MMA/epilogue structure. Read for mechanism context. This experiment reuses only the in-repository seed and probe helpers. |

## SM100 compiler findings

The [compiler probe](probe-large-sm100.py) exercised the exact archived #107418 kernel on stock Triton 3.6.0 with SM100 code generation and bundled `cuobjdump`. It checks the lowered barrier handoffs and reports static plus dynamic shared memory, TMEM, threads, registers, stack, and local storage. Run from the repository root with `cuobjdump` on `PATH` and Triton 3.6.0 installed.

The baseline compiled at 205,924 bytes of shared memory, 512 TMEM columns and 255 registers per thread across all four large shapes. Two operand stages and one accumulator slot lowered the footprints to 107,580 bytes and 256 columns. Registers still capped the 256-thread binary at one CTA per SM. With `maxnreg=128`, the binaries for M=2053, 2379 and 8192 met the static resource bounds for two CTAs per SM and reported zero local and stack bytes. The two-warp alternative failed compilation at warp specialization. [Full compiler results](large-sm100.csv)

The stock compiler ran without GPU execution. Check the result on the B200 deployment compiler before timing. Prioritize a synchronized launch with bounded runtime, then check active CTA counts and compare the narrowed pipeline at the same worker count before testing a larger grid. A stage, accumulator-slot, or worker change must pass the full 43-workload correctness gate and measured B200 timing before promotion.

The independent Codex teacher used the compiler matrix to prepare the [student handoff](teacher-large-sm100.md). SSH to the development B200 still timed out on December 5. Runtime experiments remain pending.
