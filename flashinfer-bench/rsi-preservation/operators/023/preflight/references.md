# Operator 023 reference implementations

## Exact operator references

| Source | Verified result | Useful comparison |
| --- | --- | --- |
| [Hybrid CUDA/Triton seed](../../../../023_rmsnorm_h1536/submission.py) | B200 106230, 0.829062, 8/8 | 16-byte vector I/O, packed FP32 math, and exact-width small-row reductions. The 539-row path launches two rows per CTA. The large path uses direct two-row 3×512 Triton tiles. |
| [Pure Triton comparator](../submissions/c2cd962e0c20a31f0cf669b726d3cd83c17970b0a812df1f7ee31ef583631f1e/submission.py) | B200 106708, 0.813159, 8/8 | Two independent CTAs duplicate the reduction input and write disjoint halves for small aligned batches except 32. Batch 32 uses one padded row per CTA. Large batches use the exact-width two-row tile. |
| [RSI M1-gate variant](../submissions/a6511c15ab0d9e93a849587c0bf1f0bb30f03bf83499d0626a185901357760e9/submission.py) | B200 107848, 0.822578, 8/8 | Standard Triton for selected small shapes and both large shapes, alongside the existing low-level launch path for other aligned inputs. |
| [Padded direct-launch Triton control](../../../../../reports/flashinfer-bench-results/023_rmsnorm_h1536/triton-baseline.py) | GB300, 8/8 | Masked 2048-column reduction and ordinary one-row launch. The exact seed improved the paired GB300 geometric mean by 1.280×. |

The operator report includes GB300 CLI and paired timings per workload, fresh
compilation times, and contract tests for odd batch tails, changing inputs,
unaligned buffers, and strided tensors. The native cluster retry improved small
GB300 cases after setting the dynamic shared-memory attribute. The direct
two-row Triton layout led the tested persistent Gluon and CUDA paths at both
large sizes. [Operator report](../../../../../reports/flashinfer-bench-results/023_rmsnorm_h1536/README.md).

The standalone B200 ledger preserves full-pass aggregates for 106230, 106708,
and 107848. Its incomplete trials expose specific batch failures. Submission
107412 failed at 1. Submission 107827 passed that workload after replacing its
launch with the standard Triton split-row path, but failed at 32 and 14521.
The older collection child 106092 timed only five workloads, with missing
activities at 1, 32 and 11949. Its measured collection timings therefore belong
to a distinct, incomplete evaluation. [Campaign outcomes](../current/prior/B200_CAMPAIGN.json)
[Collection timing evidence](../current/prior/baseline-b200.json).

## Library and hardware references

- The Apache-2.0 NVIDIA SOL-ExecBench RMSNorm examples are pinned at
  `a9fa0804c793d438e70850c33fe34426e66d53dd`. The Triton example shows a conventional
  masked row reduction and destination-passing output. The CUDA example provides
  reduction and vectorization ideas. Its adapted Python wrapper uses
  `torch.utils.cpp_extension.load_inline`, so treat it as source for inspection
  and verify any launcher against the official Python evaluator rules.
  [Triton provenance](../../../../../kernel_library/kernels/sol-example-triton-rmsnorm/meta.json)
  [CUDA provenance](../../../../../kernel_library/kernels/sol-example-cuda_cpp-rmsnorm/meta.json)
  [Evaluator restrictions](../../../../../docs/campaign.md).
- The MIT AKO4X width-128 example uses batch-tiered row tiling. Its reported
  measurement applies to a different operator and evaluation. Its return style
  and row-width assumptions require adaptation to operator 023's DPS signature.
  [AKO4X provenance](../../../../../kernel_library/kernels/ako4x-rmsnorm-h128-triton_tiered_rows/meta.json).
- The operator report attributes the early work-distribution and prefetch ideas
  to CompoundingKernel-Explorer. This review copied no source from that archive.
  [Attributed archive](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/023_rmsnorm_h1536).

## Experiments to price on B200

1. Reproduce the seed and the stock Triton comparator on the same locked device
   before tuning. Gate all eight workloads. Investigate concrete launch or
   activity errors first at 1, 32, 11949, and 14521. This also gives paired
   per-workload data for assigning score gaps that the archived standalone
   summaries leave unresolved.
2. For 1–64, compare the standard and native launch paths with one change per
   pair, starting with cluster size and then PDL. B200 permits up to eight
   blocks in a portable cluster and permits up to 16 with an explicit opt-in.
   Check active clusters for the real dynamic shared-memory allocation.
   CUDA documents PDL overlap as opportunistic. Require a speedup in the
   actual card and preserve correctness under normal stream serialization.
   [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#thread-block-clusters)
   [CUDA PDL guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html).
3. Keep 539 as a distinct crossover point. Compare two-row native and ordinary
   Triton layouts before widening dispatch to neighboring sizes. For 11949
   and 14521, start with the exact 3×512 tile and compare row/warp layouts
   that lower register pressure while preserving coalesced BF16 transfers.
   Stock Triton 3.9.0 generated SM100 cubins for all five original 106708
   configurations. The two-row tile used 72 registers per thread and 16 bytes
   of shared memory. The offline compile used BF16 pointers, int32 scalars,
   the archived constexprs and launch options, and 16-byte divisibility for
   aligned pointers. Registers came from `cuobjdump --dump-resource-usage`.
   This is compile evidence for the archived comparator. Measure the true
   occupancy, memory traffic, and latency on the board-compatible stack.
   [Compile results](106708-sm100.json)
   [SM100 vector memory access notes](../../../../../hw_kb/triton/sm100/masked_vector_load_store.md).

These are coordinator research notes. The shared run prior carries the
permitted official outcomes. Any teacher-only source observations must reach
the student through the framework's milestone handoff. The first round still
requires verified SSH to the shared B200.
