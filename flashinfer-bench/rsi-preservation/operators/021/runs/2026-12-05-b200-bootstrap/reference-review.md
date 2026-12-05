# Reference review for kernel 230

## Archived measurements

The archived B200 collection result #106090 supplies all 14 workload timings. Its ten batches up through 2,528 rows span 2.272–3.008 µs and average 0.623095 SOL. The 396,256-row workload is the weakest individual entry, at 33.087 µs and 0.485383 SOL. The 520,128-row workload takes 41.990 µs and scores 0.897906 SOL. The public leader to beat is #65331 at 0.768526. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/230/B200)

Archive confirmation comes first. Standalone #106241 achieved 14/14 with the exact current seed. The same bytes timed 13/14 on collection child #107122. Later Triton trials changed the tile at 2,528, but the missing timing moved to other batches. The B200 records lack diagnostics for these runtime errors, so repeat clean CUPTI runs with per-workload status before attributing them to a dispatch change.

The GB300 screen supports testing two different bottlenecks. The existing small-row layout beat the tested one-warp layouts on batches 4, 24 and 32. The midstream 65,016-row result was unstable across comparisons. The later paired report regressed from 8.384 to 9.312 µs even though a screen of related parameters recorded 7.712 µs. At 396,256 and 520,128, the best screen choices differed and several cache-policy alternatives were close. [GB300 measurements](../../../../../../reports/flashinfer-bench-results/021_rmsnorm_h128/README.md)

## SM100 compiler observation

Triton 3.6.0 generated nine `ld.global.v4.b32` and eight `st.global.v4.b32` sites for the current 32-row, two-warp streaming configuration with 16-byte pointer alignment. Without an alignment guarantee, compiler output for the same launch configuration contained 72 `ld.global.b16` and 64 `st.global.b16` sites. Both variants lowered to SM100 cubins. These are static instruction sites. Use the aligned runtime path for matched timings and retain arbitrary legal alignment and row tails in correctness checks. To inspect them, run [compile_seed.py](compile_seed.py) with `TRITON_CACHE_DIR` set and examine the generated PTX. [Repository vectorization notes](../../../../../../hw_kb/triton/sm100/masked_vector_load_store.md)

## Provenance

- The historical AKO4X tiered-rows kernel is MIT-licensed at upstream revision `ce030ebd855dffb7ba6bdaef7ba7504a92cb9393`. Its measurements used FlashInfer-Bench's expert baseline and a separate evaluator protocol. [Library provenance](../../../../../../kernel_library/kernels/ako4x-rmsnorm-h128-triton_tiered_rows/meta.json)
- NVIDIA's baseline Triton and CUDA examples are Apache-2.0 at SOL-ExecBench revision `a9fa0804c793d438e70850c33fe34426e66d53dd`. They provide reference reduction patterns. [Triton provenance](../../../../../../kernel_library/kernels/sol-example-triton-rmsnorm/meta.json) · [CUDA provenance](../../../../../../kernel_library/kernels/sol-example-cuda_cpp-rmsnorm/meta.json)
- NVIDIA documents up to 64 resident warps per SM on compute capability 10.0 and a 64K register file. Compare actual registers, occupancy and memory counters before attributing any large-batch change. [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)
