# Operator 009 bootstrap

On December 5, 2026, the native RSI card was restored for SOL-ExecBench kernel 218, `009_gemm_n5120_k2048`, using the campaign's public kernel record and the complete NVIDIA dataset workload group `0-24`. The framework base commit was `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. The generated run `rsi-fb-009_261205-214325-13b7` is in the created state.

## Baseline and official feedback

| Evidence | SOL | Timed | Source or decision |
| --- | ---: | ---: | --- |
| Public v1.1 rank 1, #92722, GLM \| ZWarp | 0.542702 | — | Live B200 leaderboard, checked Dec 5 at 21:39 UTC+8 |
| SOL bound | 1.000000 | — | Hardware reference row |
| #106595 | 0.395232 | 25/25 | Exact warmstart source SHA-256 `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe` |
| #107858 | 0.350364 | 23/25 | Latest archived standalone trial. Runtime errors at M=6 and M=14,915 |
| #107791 | 0.387096 | 24/25 | Highest-scoring archived incomplete trial. Runtime error at M=63 |

The gap from the verified seed to the ranked leader is 0.147470 SOL. The three runtime errors have empty archived diagnostics. Reproduce the failed shapes with the exact archived sources before attributing them to the dispatch, the compiler, or the evaluator. The seed and both failing source bundles have distinct SHA-256 digests.

[NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/218/B200) · [Exact seed result](../../earlier-evaluations/retry/result.json) · [Latest archived result](../../submissions/42d0afccf4a3ccc487377f5ecd6461549b2ba827125b59c86acd2cc3760f5b82/result.json) · [Best incomplete result](../../submissions/902d4962b9aa758b93494e3637106b048c2c516c01f4ef63cb060776289b00ec/result.json)

## Card and GPU-free checks

- DPS `run(A, B, C)` writes the FP16 result of `A @ B.T` to `C`. Input shapes are `[M, 2048]` and `[5120, 2048]`. Output shape is `[M, 5120]`. All 25 workloads use random inputs. The card binds all 25 UUIDs to their published scoring baseline and SOL times.
- The default SOL gate requires at least 99% of elements within `0.01 + 0.01 * abs(reference)`, with finite values, correct tensor type, shape and dtype, and a guard against an all-zero output with a nonzero reference.
- M values are 1, 2, 4, 5, 6, 8, 16, 17, 25, 32, 34, 63, 64, 93, 128, 172, 289, 492, 952, 8828, 11006, 12251, 12853, 14915, and 16294.
- Submission lint emitted zero findings. Triton 3.6.0 compiled all 12 explicit launch configurations for `sm_100a`, including three Gluon persistent configurations and the strided pointer fallback. The archived compile script uses generic integer strides and unannotated pointers. It does not exercise evaluator address shifts, runtime descriptors, numeric correctness, CUPTI or latency.
- The focused framework suite passed 290 tests across agent backends and visibility, board validation and policy, leaderboard runtime, Triton, warmstart, and export lint. One test was skipped because the workspace has no `_reference/` trees.
- The native task sets both development and graded architectures to SM100. Two independent launcher smoke sessions using `gpt-6.2-sol` at medium effort returned `OK`, one per role. The trailer recorded the requested model and left the served model field empty. No teacher guidance or student decision was generated.

From the repository root with Python 3.12, PyTorch 2.10.0+cpu and Triton 3.6.0 installed, reproduce the compile-only check with the repository on `PYTHONPATH`.

```bash
PYTHONPATH=src python flashinfer-bench/rsi-preservation/operators/009/runs/rsi-fb-009_261205-214325-13b7/compile_seed.py
```

## Remote and evaluation status

Batch SSH to the assigned Nebius B200 timed out before authentication. The prepared task uses GPU index 0 and the campaign's shared native remote lock root. The campaign dispatcher reads the account's active submissions and limits when official credentials become available. The public guide specifies five in-flight submissions and applies reveal delays after the fifth standalone submission of a UTC day. No new candidate, benchmark, promotion, or official evaluation was produced during bootstrap. [NVIDIA submission guide](https://research.nvidia.com/benchmarks/sol-execbench/blog/submission-guide)
