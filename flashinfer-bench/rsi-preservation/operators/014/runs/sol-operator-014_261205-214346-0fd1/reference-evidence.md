# Operator 014 reference evidence

The checked-in [submission.py](../../../../../014_gqa_paged_prefill_causal_h32_kv4_d128_ps1/submission.py) has SHA-256 `c5784c0db482f4cfa5e4c13ec370e317d2a411fd31b4ddf38975f8a0f656b1e1`. It uses direct paged loads for short contexts and packs K and V into head-major scratch before its dense attention launch. The matching v2 entry in the [GB300 report](../../../../../../reports/flashinfer-bench-results/014_gqa_paged_prefill_causal_h32_kv4_d128_ps1/record.json) passed 30/30 on the official local evaluator and reported a 14.176 µs median there. The report's fbtriton paired screen is also GB300 evidence. The earlier B200 evaluation 106248 timed 27/30 and has no verified aggregate score in the preservation archive.

| Archived official ID | B200 reported SOL | Timed | Change recorded by the campaign |
| --- | ---: | ---: | --- |
| 107399 | 0.917072 | 28/30 | Earlier RSI export with packed long-history KV |
| 107473 | 0.873440 | 27/30 | Single-request FP32 attention for one to three keys |
| 107612 | 0.934669 | 29/30 | Direct indexed dense attention replaces the pack and descriptor launches |
| 107732 | 0.834866 | 26/30 | One FP32 CTA per visible query head on query-heavy multi-request batches |
| 107774 | 0.901493 | 28/30 | Later RSI M1 gate export |
| 107851 | 0.902479 | 28/30 | Eight-head FP32 groups with four-key tiles |
| 107952 | 0.836808 | 26/30 | Request-owned clearing tiles and vectorized stores |

These are partial results, with dispatch and failure details in [archived B200 campaign evidence](../../current/prior/B200_CAMPAIGN.json). The direct indexed warm start missed only workload 22 in its official run. Later variants timed that workload but missed others. Some failed workloads switch between runs and implementations. The archived `RUNTIME_ERROR` labels alone leave the failure mechanism open.

The existing operator code credits the public CompoundingKernel Explorer for its short/long dispatch approach. The Space declares CC BY-NC 4.0. This review used its provenance only. The kernel library's AKO4X `iter12-triton-kvaware-bn-splitk` entry records MIT licensing and the upstream commit in its metadata. It is an adjacent MLA implementation with a different tensor contract and score, useful as an algorithm reference. [Explorer operator directory](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/014_gqa_paged_prefill_causal_h32_kv4_d128_ps1) · [Explorer license metadata](https://huggingface.co/api/spaces/QianQu/CompoundingKernel-Explorer) · [Library provenance](../../../../../../kernel_library/kernels/ako4x-mla-paged-prefill-causal-h16-ckv512-kpe64-ps1-iter12-triton-kvaware-bn-splitk/meta.json)

NVIDIA documents 227 KiB opt-in shared memory per thread block and 228 KiB per SM for compute capability 10.0. The repository's masked-store, indexed-gather, and staged TMA notes give mechanisms to investigate against those limits. Their microbenchmarks do not establish end-to-end gains on this operator. [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)

The expanded framework suite passed 309 tests, including leaderboard runtime, target compilation, and the Codex role and context checks. The suite emitted one warning from a deliberately duplicated filename in the archive-validation fixture.
