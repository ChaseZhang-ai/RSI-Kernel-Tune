# Operator 017 reference review

## Coverage evidence

| Exact source | B200 result | Relevant change |
|---|---|---|
| Collection-path Gluon hybrid, `fdf77e9f9f4f` | #106251, 19/21 timed | Dedicated one-token and short paths, with warp-specialized TMA and `tcgen05` for large contiguous cases. |
| RSI `9b329ca4627`, `f973ea978cc8` | #107655, 20/21 timed, 0.852834 reported | Restricted FP32 softmax reductions to live MMA rows on the 32- and 64-key short paths. |
| RSI `c7d2ce1cd16`, `9cf694d052b3` | #107469, 20/21 timed, 0.850447 reported | Reused one guarded FP32 reciprocal per live short-tile row. |
| RSI `eb6916cee82`, `9f3b7c742cbf` | #107808, 18/21 timed, 0.770464 reported | Four query tokens per CTA and two 64-channel value panels on the single-request 64-key path. |
| RSI `7b85e3825f3`, `76bc90291698` | #107940, 17/21 timed, 0.728499 reported | Compacted the output epilogue of the same single-request 64-key path. |

The standalone archive contains 12 candidate results and 31 `RUNTIME_ERROR` rows with empty detail fields. For #107655, `wl2` failed and `wl8`, `wl9`, `wl14`, and `wl15` timed. I read all five safetensors records from the frozen card. Each has both offset arrays equal to `[0, 35]`, the same tensor axes, and an effective FP32 scale with bits `0x3db504f3`. The seed uses the same compiled short specialization for all five. The subsequent candidate #107940 also cross-compiled all 11 dispatch specializations with Triton 3.9.0 for SM100. The compiler emitted the same workload grouping and shared-memory byte counts as the seed. #107940 timed `wl2` and missed `wl8` and `wl14` within that group. The archive does not establish whether a launch, memory access, synchronization, or evaluator stage caused these errors. [Archived feedback](../current/official-feedback.json) · [Initial exact-source receipt](../earlier-evaluations/initial-batch/result.json) · [Scoped compile results](107940-sm100-compile.json)

The GB300 tuning screen supplies a concrete lead for the long workloads. The 128-key TMA trial took 429.54–442.16 µs for the three 12.5–13.6K-token cases, versus 523.50–574.66 µs for the direct baseline. The 64-key TMA trial was slower than the 128-key trial on those three cases. At 982 tokens the direct grouped path took 27.58 µs, versus 29.09 µs for the TMA trial and 43.68 µs for the persistent grouped path. The short screen favored SIMT at seven tokens and smaller direct tiles for the 81- and 92-token ragged cases. Retain these as GB300 comparisons until B200 reproduces the deltas. [GB300 tuning screen](../../../../../reports/flashinfer-bench-results/017_gqa_ragged_prefill_causal_h32_kv8_d128/gb300-tuning.json)

## First native experiments

1. Replay the exact #107655 source on shared B200 through the native queue. Start with `wl2` and all four same-specialization peers. Use the frozen workload inputs, both DPS destinations, and a fresh process for each scoped diagnosis. Confirm both correctness and cold timing, including repeated runs if a failure varies. Preserve the first compilation, launch, synchronization, correctness, or timing error before asking the teacher to choose a repair. `FK_LB_WORKLOAD_SCOPE` selects a single `wlN` for diagnosis. The full 21-workload gate uses the default scope.
2. If the failing stage tracks the short geometry on B200, have the teacher price one simpler, general short-path fallback for the affected range. Keep 18 and 35 keys distinct in measurements because their padded tiles and compiled footprints differ. Include odd query tails and live offsets. Earlier compact epilogues and narrower value panels did not give full official coverage. Use the independent student's hypothesis and the native gate to decide whether a new change merits submission.
3. Once coverage is repeatable, use the collection source's long-only Gluon path as a measured challenger, with the direct Triton path as control. Keep the three long workloads and the 982-token case visible individually. On SM100, check the producer/MMA/softmax handoff, TMEM columns and shared memory before changing tile width or stage count. Record per-workload B200 timings and official SOL shifts before promoting changes. [Gluon warp specialization](https://triton-lang.org/main/getting-started/tutorials/gluon/warp-specialization.html)

## Reference provenance and use

- The tracked [operator 017 collection source](../../../../017_gqa_ragged_prefill_causal_h32_kv8_d128/submission.py) and [operator 016 sibling](../../../../016_gqa_ragged_prefill_causal_h32_kv4_d128/submission.py) carry Apache-2.0 SPDX identifiers. The sibling illustrates the related Blackwell pipeline and has different query heads per KV head.
- The library's [Hyra 016 provenance](../../../../../kernel_library/kernels/hyra-016_gqa_ragged_prefill_causal_h32_kv4_d128/meta.json) identifies Apache-2.0 upstream commit `b24e7f5543f08069fe190e98c5c05b62ca28a074`. The source combines short, tiled and persistent paths. It also contains value-returning interfaces, external library paths, a cached schedule and workload-specific routing. Use the general algorithms as reference material and implement live-offset scheduling through the 017 DPS contract. [Board integrity rules](../../../../../docs/integrity.md)
- The [ForgeKernel H100 GQA reference](../../../../../kernel_library/kernels/forgekernel-attention-attn_fwd_gqa16-h100-gen2/meta.json) records Apache-2.0 upstream commit `5997d28d40cdad7a3371645f2c461b061ecebbd0`. Its online softmax and causal prefix/diagonal decomposition are applicable. Its dense layout and SM90 schedule need separate adaptation.
- The hardware KB documents [matrix exchange via LDSM/STSM](../../../../../hw_kb/cuda/sm100/smem_exchange_face_matrix_atoms_ldsm_mt_stsm_sw128.md) and [TMA/UMMA pipeline stage count](../../../../../hw_kb/cutedsl/sm100/pipeline_tma_umma_stage_count.md). Use these to attribute a measured bottleneck. An instruction or layout observation alone does not establish a speedup on 017.

This is a coordinator evidence record. The native teacher can use it to prioritize hypotheses. Give the student the teacher's guidance and the framework-authorized card and priors. No source was incorporated into a candidate during this review.

## Development B200 replay

Job `1796479940` ran the byte-identical #107655 seed on the development B200. It passed both destinations on 21/21 workloads, including all five 35-token peers, and timed all 21 with CUPTI at the locked board clocks. The full-group geometric mean was 9.7 µs and the native card calculated a local SOL proxy of 0.8971. No new official result exists for this replay. [Per-workload measurements](b200-seed-1796479940.json)

The largest measured per-workload score deficit is the 12,571-token `wl19` (702.8 µs, local SOL 0.7549), followed by the other two long cases. Raising just those three local scores to 1 would add about 0.0257 to the mean, whereas the local proxy is 0.0483 below the known official leader. Long-sequence tiling and short-route latency both warrant measured work. The five 35-token instances currently cost 4.8–4.9 µs each, and the 18-token pair costs 4.3 µs each. Keep the complete replay envelope when teaching new dispatch or tile changes.

## Top-ten target as of 2026-12-06

The public B200 v1.1 tenth-place score is **0.934099**, with a 6.337 µs reported latency. Rank is based on real entries. Use the mean of the card's per-workload SOL scores as the local qualification metric. A candidate must pass and time all 21 workloads with the locked clock and CUPTI, and its mean must reach the live cutoff before staging. The dispatcher controls official scoring. The older first-place comparisons above provide historical context. [Public B200 v1.1 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/226/B200)

The repeated seed geomean is 9.7 µs, with a 0.8972 student local SOL. The gap to tenth from the student reading is 0.036899. Raising the three long workloads to local SOL 1 would add roughly 0.0257 to the mean at unchanged short timings. Use the authorized teacher guidance to choose separately measurable long and short changes, then compare complete candidate sources on the same 21 workloads. Use the B200 judge and profiler for runtime claims. Preserve the best validated baseline and archive failed decisions with the exact tested bytes.

The development image's Triton 3.5.0 provides Gluon warp specialization, the Hopper TMA descriptor, and Blackwell `tcgen05_mma`. Its TMEM descriptor has `load(layout)` and `store(value)` but lacks `get_reg_layout`. The module also lacks `get_tmem_reg_layout`. The installed `get_tmem_32x32b_reg_layout` takes `(M, N, shape, num_warps, ctas_per_cga=None, cta_split_num=None, cta_order=None)`. The archived long path's existing layout branches therefore need version-aware adaptation before testing on this stack. Verify the selected dimension and operand layout with actual B200 launches. This was a CPU import probe of the shared interpreter.

```sh
ssh nebius-b200 'source /home/solbench/solbench-rsi/env.sh; python3 -c "import inspect, triton; from triton.experimental.gluon.language.nvidia import blackwell as b; print(triton.__version__); print(hasattr(b, \"get_tmem_reg_layout\")); print(hasattr(b.tensor_memory_descriptor, \"get_reg_layout\")); print(inspect.signature(b.get_tmem_32x32b_reg_layout.fn))"'
```

Compare each distinct candidate with the confirmed seed on the same 21-workload card, the same B200, locked 1500/3996 MHz clocks and cold CUPTI timing. The measured successful seed runs span 0.8971–0.8974 local SOL and 9.6–9.7 µs device geomean. Treat changes inside the observed spread as unresolved and retain the previous best on ties or regressions. Retest a promising result to establish a repeatable gain. Preserve the exact evaluated source and job IDs.

On the assigned development B200 GPU 3, three native seed jobs passed and timed all 21 workloads with locked CUPTI timing. Each measured 9.7 µs geometric mean and 0.8969–0.8970 local SOL. Use these same-card measurements as the controlling baseline on this lease. [Dedicated GPU 3 seed evidence](../runs/rsi-fb-017_261205-220513-9655/dedicated-seed-baseline.json)
