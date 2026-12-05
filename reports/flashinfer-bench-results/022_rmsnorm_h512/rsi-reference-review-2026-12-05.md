# Reference review for operator 022

Coordinator evidence for the RSI teacher. Keep the referenced source trees and prior teacher work out of the student's read set unless explicitly admitted by the framework. Transfer findings through the teacher's milestone as mechanism, constraints, and measurable checks.

## What the archive establishes

- #106855 is the exact warmstart and the only archived campaign candidate here with an official full pass, 0.495198 SOL over eight workloads. Its small dispatch uses four warps per row. #107480 changed that dispatch to one warp and timed seven workloads. The reported runtime error was at batch 32. #107618 inherited the one-warp dispatch and added register-level weight reuse in the eight-row bulk route. It also timed seven workloads, with the reported runtime error at batch 18. The archived result summaries contain no diagnostic that identifies the exception.
- The Gluon archive without the load-layout repair failed five small shapes with an fbtriton layout type error at the square operation. The repaired source passed 8/8 on the GB300 CLI. The repair received 6/8 timed in the archived standalone B200 attempts #106579 and #106596. The supported inference is compiler compatibility on the tested GB300 configuration. Its B200 coverage remains incomplete. [Operator compatibility report](README.md)
- On the paired GB300 layout-fix run, the Gluon source took 2.528–2.656 µs across batches 1–64, 2.944 µs at batch 539, and 6.544/7.456 µs at batches 11,949/14,521. The plain Triton hybrid ran the same packed bulk route and was slower on the five small cases in that pairing. The competition target remains public B200 leader #87519 at 0.759462 SOL and 2.423 µs aggregate. The full-pass seed's 6.112 µs official aggregate and its archived GB300 per-workload readings come from different runs. [Operator timings](gb300-layout-fix-pair.jsonl) · [Live B200 board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/231/B200)

## SM100 archive comparison

Compiled the exact three archived submissions using Triton 3.6.0 `ASTSource` and `GPUTarget("cuda", 100, 32)`. Specialized `_rmsnorm` with three BF16 pointers, an i32 batch size, 512 features, and the archive's actual row, tail and warp settings. Each route used one pipeline stage. For each pointer, use `tt.divisibility=16` for the aligned control and 2 for the BF16-offset control. Hash the PTX after removing source locations, comments, blank lines and debug sections. The table shows SHA-256 prefixes for the aligned control.

| Official archive | One row, no tail | Four rows, masked tail | Eight rows, masked tail |
| --- | --- | --- | --- |
| #106855 | `a7933b34131a` | `f3d14d7c6969` | `5bfbdb988341` |
| #107480 | `3a5c0ea5d2e0` | `f3d14d7c6969` | `5bfbdb988341` |
| #107618 | `3a5c0ea5d2e0` | `f3d14d7c6969` | `67f56619a79b` |

The BF16-offset control had the same equality pattern. The one-warp path in both partial submissions compiled with zero shared memory under both alignment assumptions. The full-pass seed's four-warp path used 16 B. The added bulk change in #107618 changed only the eight-row specialization's executable PTX in this check. The failures at batches 18 and 32 both dispatched to the one-row specialization and need a synchronized B200 replay with the exact exports, selected specialization, and first exception. Offline PTX equality establishes compiler behavior for this setup. [Exact sources and receipts](../../../flashinfer-bench/rsi-preservation/operators/022/submissions)

## Next comparisons for teacher consideration

1. Re-establish the full-pass seed on B200 and replay both partial exports at batches 18 and 32, with the seed as a same-job control. Exercise fresh aligned and two-byte-offset buffers. First isolate compile, launch, correctness and timing outcomes. The small batch rows account for five of eight workloads and move 2–128 KiB of mandatory activation/output traffic, so prioritize shortening the path from load through FP32 reduction to store. Compare one, two and four warp allocations on the same row ownership only after the known failures are reproducible or cleared. Measure kernel span, reduction scratch, registers and spills.
2. At batch 539, compare fewer rows per CTA with the four-row seed. Four rows per CTA give 135 CTAs for a 148-SM B200. A smaller tile improves distribution but may add weight fetches or another wave. Hold memory width and precision fixed when testing the row schedule.
3. At batches 11,949 and 14,521, isolate two-row weight reuse from changes to the small route. Compare 128-bit and 256-bit access at fixed lane ownership where possible, and confirm actual width in SM100 SASS. The mandatory activation/output traffic is 24.47 and 29.74 MB; those are 3.06 and 3.72 µs at the advertised 8 TB/s ceiling before overhead. Treat these as traffic bounds under an HBM-streaming model. Keep the two-byte-offset fallback correct, and test cache policy only after measuring the access-width comparison.

All comparisons retain the frozen DPS interface, FP32 reduction and epilogue, BF16 output, and full correctness coverage. Single-shape timings diagnose a mechanism. Measured full-card B200 and eligible official SOL results decide promotion.

## Implementation provenance

| Reference | Provenance | Relevant mechanism |
| --- | --- | --- |
| [SOL Triton RMSNorm](../../../kernel_library/kernels/sol-example-triton-rmsnorm/meta.json) | NVIDIA SOL-ExecBench `a9fa0804c793d438e70850c33fe34426e66d53dd`, Apache-2.0 | Direct Triton row reduction and destination-passing control. |
| [SOL CUDA RMSNorm](../../../kernel_library/kernels/sol-example-cuda_cpp-rmsnorm/meta.json) | Same NVIDIA revision, Apache-2.0 | BF16 vectorization and the cost of a shared cross-warp reduction. |
| [AKO4X Triton H128 RMSNorm](../../../kernel_library/kernels/ako4x-rmsnorm-h128-triton_tiered_rows/meta.json) | TongmingLAIC/AKO4X `ce030ebd855dffb7ba6bdaef7ba7504a92cb9393`, MIT | Batch-dependent rows per CTA, alignment specialization, and distribution versus register pressure. Its reported score is for H128 on a different benchmark. |
| [SM100 256-bit memory](../../../hw_kb/cuda/sm100/gmem_256bit_ldg_stg.md) and [Triton vectorization](../../../hw_kb/triton/sm100/masked_vector_load_store.md) | Repository hardware KB. The width note cites a CUDA probe. The Triton mask note is pending certification. | Verify alignment and SASS instruction width. Measure activation load width, store width and register pressure independently. |

The tracked Gluon source credits the public CompoundingKernel H512 experiment for the packed path. This review copied no external implementation. Preserve the original source notice on any future licensed reuse.

The new check was GPU-free. Direct SSH to the assigned B200 still timed out from WSL. No new timed evaluation or candidate promotion resulted from this review.
