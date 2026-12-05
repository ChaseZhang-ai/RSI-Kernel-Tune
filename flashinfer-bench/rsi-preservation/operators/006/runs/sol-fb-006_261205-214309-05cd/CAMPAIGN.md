# Operator 006 B200 optimization

The development accelerator is the shared Nebius B200 (SM100) and the official grader is B200 v1.1. Older differences between B300 and B200 describe the archived campaign. The warm start is the exact source of the best incomplete official trial.

Both roles should read the accompanying B200_CAMPAIGN.json before each turn, identify the latest completed trial and best incomplete trial, and name the relevant submission, symptom, and proposed test in the native milestone or decision. Reproduce the M=11006 runtime error in the seed first and use the full 29-workload gate for coverage. The coordinator dispatches official submissions using the shared service quota. Keep local correctness and timings attached to their exact source and GPU. Preserve all input, correctness, timing, and integrity gates.

## Exact-source evidence for the next native round

The repository's released `flashinfer-bench/006_gemm_n2048_k4096/submission.py` is the revised direct-launch implementation. It passed 29/29 on GB300 at 23.913 µs with fbtriton 3.7.1 and 24.386 µs with stock Triton 3.6.0. Its two private B200 attempts, #106591 and #106606, each timed 27/29. On GB300 the single-launch FP32 split-K narrow tile reduced variance and improved the small-M paired medians. The large-M path kept grouped persistent 128×256×64 tiles, two accumulator slots, and the 32-column epilogue. See the paired traces and candidate digests in `reports/flashinfer-bench-results/006_gemm_n2048_k4096/followup/`.

| B200 evaluation | Exact archived RSI commit | Timed | Partial SOL | Recorded changes and runtime failures |
| --- | --- | ---: | ---: | --- |
| 106684 | `be6ecf6906e7adaf044e76f2356285f9d484bf4e` | 28/29 | 0.468700 | Warm start. Grouped persistent TMA with a sliced TMA epilogue. Failed M=11006. |
| 107472 | `0afc7f0f16eddb6f3fc916bf8583fcb106c3b449` | 25/29 | 0.416069 | Independent CTAs and one accumulator slot for large M, reducing TMEM from 512 to 256 columns. Failed M=63, 8828, 14915, 16294. |
| 107629 | `e6ab419cbe2073ee12cf8161da48a6d2779fc56b` | 28/29 | 0.445785 | Replaced large-M TMA writeback with 32-column masked vector stores. M=11006 timed. Failed M=1 only. |
| 107723 | `ec97ebfd70aa751dd428d0fe4ccaa7e8a5e0f86d` | 24/29 | 0.372399 | Full-row TMA prefix and separate masked tail. Failed M=1, 34, 64, 172, 15813. |
| 107747 | `ed88f563ced9e63d73d0a80255132f7cafe236f6` | 26/29 | 0.399477 | On the prefix/tail lineage, GEMV used eight 512-element K chunks and one FP32 reduction. M=1 timed. Failed M=34, 128, 952. |
| 107809 | `6eedc04a29d3848e0dc6cc6d6657736b73f3feeb` | 27/29 | 0.389599 | Descriptor-free 32×64×64 fallback for partial 128-row tiles. Failed M=11006 and 15813. |
| 107850 | `ddfb95669d7ceff76e1808e62571964037cf0629` | 22/29 | 0.292037 | Replaced manual synchronization above M=32 with compiler-pipelined FP32-accumulating Triton and masked stores. Failed M=8, 34, 64, 128, 172, 8828, 16294. |
| 107954 | `ba6e97527535e4da8f8fa38931cd198d77c8a3fa` | 23/29 | 0.381394 | Shifted partial TMA input tiles to end at M and masked their vector stores. Failed M=2, 4, 64, 12251, 12853, 14915. |

Exact exports, source digests, receipts and workload UUIDs are in `flashinfer-bench/rsi-preservation/operators/006/submissions/`. The ledger links each export to its RSI commit. Private results report runtime status with empty failure details. The different failed rows, including in paths outside the recorded change, leave causality unresolved. In particular, the successful M=11006 and M=1 observations come from separate source trees. No archived result qualifies the combination.

The archived `rsi-fb-006_261128-013831-b892/workspace/notes/wl26_memcheck.py` has a reduced diagnostic for the final group of six and its 126-row boundary tile. It uses M=1790 and 32 workers to force accumulator-slot reuse. It is a diagnostic alongside the exact M=11006 workload and the full card.

## Open references and provenance

- `kernel_library/kernels/hyra-006_gemm_n2048_k4096/` records Tencent/Hyra-results commit `b24e7f5543f08069fe190e98c5c05b62ca28a074` and Apache-2.0 provenance. Its published #25844 entry is 0.536168 SOL at 23.509 µs. The archived source has custom small-M kernels, a general Triton tile, and a dynamic vendor-backed selector. Use the kernel mechanisms as references. The selector uses a value-returning signature, optional CuPy, cuBLASLt, and on-first-use timing. The native Triton DPS task expects its fixed entry and compiled paths.
- `kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/` records Apache-2.0 OpenBMB/ForgeKernel commit `5997d28d40cdad7a3371645f2c461b061ecebbd0`. Its producer/consumer pipeline is a staging reference. The code targets Hopper WGMMA.
- `kernel_library/kernels/sol-example-cutlass-gemm/` records NVIDIA SOL-ExecBench commit `a9fa0804c793d438e70850c33fe34426e66d53dd` and Apache-2.0 provenance. The source explains a C++ submission binding and a separate CUTLASS path.
- The repository's public operator 010 and 011 submission files have related Gluon pipeline and epilogue mechanisms at different N. Their scores and tile choices apply to their own operators. Relevant target notes are `hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md`, `persistent_loop_forms.md`, and `masked_vector_load_store.md` in the same directory. Follow the certification labels in each entry.

This manifest contains open prior implementations and sanitized historical measurements visible under the native source-mode policy. The teacher records new decisions in the milestone and passes them to the student through the native driver. Preserve license and attribution if reusing source.
