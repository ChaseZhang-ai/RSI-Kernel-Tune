# Operator 004 implementation references

The source identifiers below are SHA-256 directory prefixes under [`submissions`](../../submissions). The workload IDs in each archived `result.json` were joined to M using the official workload list. The scores are the service's reported partial results.

| B200 ID | Exact source | RSI commit | Timed | Reported SOL | Runtime-error M |
| --- | --- | --- | ---: | ---: | --- |
| 107430 | `2da948b553f6` | `c6d5d253` | 24/25 | 0.625525 | 14915 |
| 107704 | `560d6362f0ca` | `9a272b5b` | 24/25 | 0.489956 | 34 |
| 107728 | `ebbca3d25989` | `805f7b1b` | 23/25 | 0.502883 | 93, 492 |
| 107834 | `d7b12e090145` | `801d959c` | 23/25 | 0.403319 | 6, 64 |
| 107947 | `26e333b7e6ef` | `7caa5345` | 18/25 | 0.362581 | 17, 8828, 11006, 12251, 12853, 14915, 16294 |

- [`current/kernel.py`](../../current/kernel.py) is byte-identical to the 107430 source. Its native vector GEMV, intra-CTA FP32 split-K HMMA, and Gluon TMA/TMEM pipeline form the starting point. The earlier [top-level submission](../../../../../004_gemm_n128_k2048/submission.py) with hash `6e48da7cde42` passed all 25 on GB300 at 5.368 µs and timed 24/25 in archived B200 trial 106580. Use the [archived GB300 report](../../../../../../reports/flashinfer-bench-results/004_gemm_n128_k2048/README.md) for paired comparisons. It favors one launch for small M and reports slower two-launch split-K for representative M=17–93.
- 107728 used nonpersistent, weight-first descriptor GEMM and read the last full A tile for the partial CTA, masking stores to that CTA's own rows. It timed all six large workloads, including M=14915. 107834 also timed all six with a streamed, masked large path. 107947 replaced the warmstart's native and Gluon routes with Triton routes. Its large path has a different pipeline and output-store mechanism from 107430. The failures and empty grader details warrant testing a single large-route change on the exact warmstart. They leave tail handling as one possible explanation.
- The [H100 FP16 GEMM library entry](../../../../../../kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/kernel.py) shows persistent TMA staging and a drain epilogue. Use its scheduling structure for comparison with SM100. The [Hyra operator 006 entry](../../../../../../kernel_library/kernels/hyra-006_gemm_n2048_k4096/kernel.py) has a small-M CUDA example with CTA-local FP32 split-K and `cp.async` staging. The [SOL CUTLASS GEMM example](../../../../../../kernel_library/kernels/sol-example-cutlass-gemm/kernel.py) has a runtime architecture-selection example. Their source repositories, pinned revisions, and Apache-2.0 licenses are in the [library index](../../../../../../kernel_library/index.json). This review imports no code from those examples.
- The [SM100 register-fed HMMA note](../../../../../../hw_kb/cuda/sm100/mma_sync_hmma_run_register_feed.md) gives B200 probe evidence for accumulator dependency distance and extra register moves. Inspect these in the warmstart cubin before changing the M=172–952 routes. The [TMA/UMMA stage study](../../../../../../hw_kb/cuda/sm100/pipeline_tma_umma_stage_count.md) shows that added stages plateaued on its probe. The [Triton TMA/warp-specialization note](../../../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) describes compiler caveats and is pending GPU certification.

## Large-M compile screen

Triton 3.6.0 cross-compiled these specializations of the unchanged warmstart `_staged` entry for CC 10.0. The compiler reported dynamic shared memory. NVIDIA documents 228 KiB per SM and a 1 KiB reservation per CTA. The baseline's roughly 192 KiB dynamic shared memory limits occupancy to one CTA per SM by shared memory alone. The 72–96 KiB presets below remove that particular constraint for two CTAs. Actual residency also depends on the configured carveout, register and TMEM allocation, and having enough CTAs in the grid. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)

| BM | BK | Stages | Dynamic shared memory (bytes) | Cubin (bytes) |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 128 | 4 | 196852 | 68632 |
| 128 | 64 | 6 | 196884 | 95904 |
| 64 | 128 | 2 | 98516 | 67312 |
| 64 | 64 | 3 | 73972 | 65536 |
| 64 | 64 | 4 | 98548 | 66296 |
| 128 | 64 | 3 | 98548 | 93848 |
| 128 | 64 | 4 | 131316 | 94728 |

```bash
op=flashinfer-bench/rsi-preservation/operators/004
uv run --no-project --python 3.12 --with triton==3.6.0 python \
  "$op/rounds/2026-12-05-bootstrap/compile_gluon.py" "$op/current/kernel.py" \
  --config 64 128 4 --config 128 64 6 --config 64 128 2 \
  --config 64 64 3 --config 64 64 4 --config 128 64 3 --config 128 64 4
```

## B200 comparisons for the native loop

1. Replay exact 107430 at all 25 workloads on the shared B200. Preserve launch, correctness, and CUPTI status separately for M=14915 and M=16294. Replay exact 107728 as an independent large-route control before composing source variants. Add M=93 and M=492 to that control's probe because they failed in its official result.
2. Keep the warmstart native routes in a focused A/B for the large-M family. First change only the large-path schedule or tail, using a shape-range policy that preserves the DPS contract. Include M=8828 and the five larger M values. For stage depth, compare `(64, 128, 2)` with the four-stage 64-row baseline and `(128, 64, 3)` with the six-stage 128-row baseline. Compare alternate grid sizes as a separate experiment if two-CTA residency becomes relevant.
3. Use full-workload correctness, complete timing coverage, and paired B200 timing to choose any promotion. Candidate execution and latency for these specializations are pending. The public first-place target was 0.726568 SOL and 4.070 µs when fetched on December 5. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)
