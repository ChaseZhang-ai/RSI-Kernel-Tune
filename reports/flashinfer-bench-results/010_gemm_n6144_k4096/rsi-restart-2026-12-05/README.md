# Operator 010 RSI restart

SOL-ExecBench kernel 219 evaluates FP16 `C = A @ B.T` with N=6144, K=4096, and 43 distinct values of M. The restored card passes A, B, and the preallocated FP16 C positionally to `run(A, B, C)`. All workloads use random inputs and the default SOL correctness gate. The card runs ten fresh correctness rounds with at least 99% of elements within `0.01 + 0.01 * abs(ref)` in every round, checks shape and dtype, and applies the output sanity and integrity checks. The score uses the arithmetic mean of the 43 per-workload SOL scores.

## B200 evidence

The v1.1 public leaderboard checked at 13:39:55 UTC on December 5 ranked QiMeng-KernelAgent first at **0.607519 SOL** and **16.567 µs** (submission 110285). The SOL bound row reports 1.000000. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/219/B200)

| Archived private evaluation | Timed | Reported SOL | Missing B200 workload sizes |
| --- | ---: | ---: | --- |
| 107852, newest available private record | 41/43 | 0.386125 | M=112 and M=200 |
| 107431, highest incomplete result | 42/43 | 0.396165 | M=8192 |

The archive labels all three omissions `RUNTIME_ERROR` and supplies no diagnostic detail for them. Collections 107677 and 107909 used the 107431 export, recorded as incomplete for this operator. The seed is its exact source, SHA-256 `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`, archived RSI commit `919797ec1a212c144432b331c6b303513809093d`. [Official feedback](../../../../flashinfer-bench/rsi-preservation/operators/010/current/official-feedback.json)

## Offline checks

The repository's static target check reported no blocking rules. The separate [exact-argument compile check](compile-sm100.py) emitted SM100 cubins for all 43 workload launch selections and a padded-stride fallback. The compiler was the `fbtriton==3.7.1` distribution, whose runtime version string is `3.7.0+fb.beta`. Peak reported shared memory was 229,620 bytes, tensor memory peaked at 512 columns, and all entry points used at most eight warps. CUDA 13.3 cuobjdump reported at most 255 registers per thread across the ten distinct cubins. The three historically failing workload dispatches compiled. These CPU-hosted checks establish code generation and the reported resource bounds. B200 launch, correctness, timing, and rank still require GPU evidence. [Per-workload compile output](sm100-cross-compile.jsonl)

To reproduce the compile-only check, use Python 3.12 with PyTorch and `fbtriton==3.7.1` as the sole installed Triton distribution. Supply the official SOL-ExecBench workload list for `FlashInfer-Bench/010_gemm_n6144_k4096`.

```bash
python reports/flashinfer-bench-results/010_gemm_n6144_k4096/rsi-restart-2026-12-05/compile-sm100.py \
  flashinfer-bench/rsi-preservation/operators/010/current/kernel.py \
  /path/to/dataset/FlashInfer-Bench/010_gemm_n6144_k4096/workload.jsonl
```

## Reference implementations and prior experiments

The published operator submission uses a one-row GEMV and a persistent Gluon GEMM with separate operand, MMA, and write-back partitions. Its 43/43 GB300 run measured 24.61 µs geomean. The published candidate and the warmstart are distinct sources. The earlier automatic-warp-specialization export hit Triton partition-lowering errors on B200, and a two-CTA GB300 prototype stalled on the first M=8 launch. Existing sweeps cover tile width, accumulator residency, and manual pipeline scheduling. [Original operator report](../README.md)

The kernel library has no exact entry for kernel 219. Its Apache-2.0 GEMM references include the [NVIDIA CUTLASS example](../../../../kernel_library/kernels/sol-example-cutlass-gemm/meta.json), the [Hyra Triton entry for N=2048, K=4096](../../../../kernel_library/kernels/hyra-006_gemm_n2048_k4096/meta.json), and the [ForgeKernel H100 FP16 GEMM](../../../../kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/meta.json). The kernel shapes, evaluator interfaces, and hardware targets differ. The [SM100 Triton TMA and warp-specialization notes](../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) and [persistent loop notes](../../../../hw_kb/triton/sm100/persistent_loop_forms.md) cover the matching mechanisms. The archived 107431 restart already considered isolating the wide-route accumulator slot count. Its exact-launch probe informed the CPU cross-compile check above. [Archived RSI milestone](../../../../flashinfer-bench/rsi-preservation/operators/010/runs/rsi-fb-010_261128-000844-6341/milestone.md)

The public Gluon tutorial documents the existing partition and barrier design. NVIDIA specifies 228 KiB of shared memory per SM and 227 KiB per block on SM100. The current compiled M=200 route uses over half the per-SM budget, so shared memory alone limits that configuration to one CTA per SM. The M=8192 variant occupies the seed's full 512-column tensor-memory budget. These constraints are useful for comparing launch configurations after reproducing the failures. [Triton Gluon tutorial](https://github.com/triton-lang/triton/blob/main/python/tutorials/gluon/08-warp-specialization.py) · [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)

## Native RSI run

The generated task `sol-010-rsi` binds all 43 workload UUIDs in dataset order to the corresponding public v1.1 B200 scoring rows. It uses SM100 for development and grading, and independent Codex teacher and student roles configured as `gpt-6.2-sol` at medium effort. The prior directory exposes the warmstart and sanitized feedback through the framework. It uses the public leaderboard card and contains no sealed reference. The native run `sol-010-rsi_261205-214528-6560` is at the created stage. A separate connectivity probe passed through the shipped Codex launcher.

The WSL-to-Nebius SSH probe timed out at port 22. GPU verification requires the working route to the shared B200. Official evaluation requires the campaign dispatcher and private evaluation credentials. The dispatcher can use NVIDIA's five-in-flight limit and pending-reveal schedule once credentials are available. There is no new GPU result, evaluation ID, or candidate promotion for this restart. [NVIDIA submission guide](https://research.nvidia.com/benchmarks/sol-execbench/blog/submission-guide)
