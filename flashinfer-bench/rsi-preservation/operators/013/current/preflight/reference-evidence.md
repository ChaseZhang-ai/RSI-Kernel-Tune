# Operator 013 implementation evidence

## Exact B200 sources

| Trial | Timed | Reported SOL | Change recorded for the exact source |
| --- | ---: | ---: | --- |
| 106237 | 45/48 | — | Public-tree submission with grouped direct, split KV and packed decode. The packed path uses programmatic dependent launch (PDL). |
| 107454 | 42/48 | 0.774735 | CUDA stream ordering for packed producer and merge. |
| 107507 | 38/48 | 0.701691 | L1 cacheable K/V in the grouped single-tile path. |
| 107599 | 44/48 | 0.813041 | Explicit FP32 scratch layouts and launch constants with the previous launch geometry. |
| 107707 | 44/48 | 0.814879 | Compile-time bounds on single-tile loops. Current seed. |
| 107775 | 43/48 | 0.775397 | One pipeline stage and a later V load in the 256-token packed route. |
| 107804 | 43/48 | 0.782132 | Shared masked page-index feed. |

These are separate submissions with incomplete coverage. Their reported SOL values do not isolate a timing effect. Standard stream ordering, changing direct K/V caching, removing async copies from the 256-token path, and sharing indices have each already been tried in the archived B200 campaign. [Submission receipts and candidate records](../../submissions)

The separate GB300 v2 paired trial improved B=16 from 19.268 to 14.097 µs with four-query-head grouping and split/merge changes. The v3 trial demonstrated the packed CSR schedule with short and long rows and synthetic empty rows. The v5/v6 comparison isolated disabling PDL. Both timed all 48 on GB300 at 15.989 and 16.146 µs overall in the paired run. The v5 B200 pending payload for 105886 reported missing CUPTI data in direct and split paths, so it provides a prior example of missing activities without resolving the later generic RUNTIME_ERROR rows. [GB300 and grader diagnostics](../../../../../../reports/flashinfer-bench-results/013_gqa_paged_decode_h32_kv8_d128_ps1/README.md)

## Local references and SM100 constraints

- The kernel library has three exact-problem AKO4X variants, attributed to TongmingLAIC/AKO4X commit `ce030ebd855dffb7ba6bdaef7ba7504a92cb9393` under MIT. Their FlashInfer-Bench speedups are measured against that benchmark's expert denominator on Modal B200. They support split/merge geometry and workload-shape dispatch as mechanisms to investigate, with separate SOL-ExecBench validation required. [Kernel library catalog](../../../../../../kernel_library/index.json)
- The ForgeKernel H100 paged decode reference is attributed to OpenBMB/ForgeKernel commit `5997d28d40cdad7a3371645f2c461b061ecebbd0` under Apache-2.0. Its indexed loading and pipelining are design references. An H100 launch or memory path needs a fresh SM100 resource and compiler check. [Paged decode reference metadata](../../../../../../kernel_library/kernels/forgekernel-attention-gqa_paged_decode-h100/meta.json)
- The Triton KB describes how hardware axis order changes which CTAs may share K/V lines and records compiler limitations around descriptor loads and warp specialization in attention-shaped loops. The CuTe DSL KB has two certified byte-exact SM100 gather4 probes for indexed rows. Those probe footprints apply to their layouts. Evaluate whether a staged gather helps this operator only with measured evidence of a K/V supply bottleneck. [Triton grid axes](../../../../../../hw_kb/triton/sm100/grid_axis_dispatch_order.md) · [Triton TMA notes](../../../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) · [SM100 gather4 probes](../../../../../../hw_kb/cutedsl/sm100/tma_gather4_indexed_rows.md)
- B200 compute capability 10.0 allows up to 64 warps, 32 CTAs, 65,536 32-bit registers and 228 KiB of shared memory per SM, with up to 227 KiB of shared memory per CTA using opt-in. The SM100 cubin probe observed up to 36 KiB shared per CTA. That proves the static limit for these builds and leaves occupancy validation to launch metadata and profiling. [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)

Each batch bucket carries 16 of the 48 workloads. Per workload, a full K/V read at 4 KiB per listed page reference is 8 KiB–2.24 MB at batch 1, 4.24–85.65 MB at batch 16, and 208.49–241.52 MB at batch 64. The largest individual rows are 547, 3,091, and 3,172 tokens respectively. These quantities support checking launch cost on short cases, split balance on the skewed B=16 cases, and gathered memory traffic on B=64. They describe logical reads and do not assume every page reference becomes a separate HBM transaction. [B200 workload records](https://research.nvidia.com/benchmarks/sol-execbench/api/kernels/222)

This provenance record is for the coordinator. The native student card receives the staged seed and the shared factual replay brief. Teacher guidance carries any teacher-only architectural conclusions to the student under the native role policy.

## GPU-free verification

The repository's backend, role-visibility, job-lock, board validation, numerical precision, architecture, campaign-target and leaderboard test modules finished with **223 passed and 4 skipped**.

A CPU interpretation of the two exact archived sources passed the non-matmul B=1 case `wl3` and produced the same large mismatch for the grouped B=1 failure and passing control. A minimal Triton 3.5.0 CPU probe then reproduced the issue outside either source. Multiplying two 16×16 BF16 all-ones matrices with interpreted `tl.dot` produces `4228120576` instead of `16`, both when loading BF16 directly and when round-tripping one operand through FP32. This CPU path cannot diagnose the B200 runtime errors.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 uv run --no-project \
  --with 'triton==3.5.0' --with 'numpy==2.2.6' --with torch \
  --index https://download.pytorch.org/whl/cpu -- python \
  flashinfer-bench/rsi-preservation/operators/013/current/preflight/interpreter_probe.py
```
