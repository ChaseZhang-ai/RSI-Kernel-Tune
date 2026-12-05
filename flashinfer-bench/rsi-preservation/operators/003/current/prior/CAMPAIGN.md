## Continuous official B200 optimization

Optimize the official B200 score for this FlashInfer operator toward a top-ten rank. Read `prior/B200_CAMPAIGN.json` for the latest private trial, the highest-scoring incomplete attempt, the confirmed source, and the public B200 v1.1 top-ten cutoff. Use the complete eight-workload B200 result to decide whether a distinct candidate can go to the central dispatcher. The coordinator refreshes the ranked cutoff, checks export integrity, and publishes the exact eligible file to the shared queue. After the dispatcher accepts it, checkpoint the operator and wait for the official score. Compare each candidate with the strongest measured seed under the same workload, clock, and timing protocol. Preserve the seed on a regression or a gain within noise. Count gains only when repeated under comparable conditions.

Use the shared Nebius B200 for development correctness, compilation, profiling, and paired comparisons. Apply the B200 resource limits to all launch and tuning choices. Use the official SOL-ExecBench B200 evaluator to rank candidates for promotion. Treat archived GB300 measurements as historical diagnostics. Preserve all workload semantics and the official integrity checks.

Public web search is available for research on CUDA, Triton, CUTLASS, B200 and kernel algorithms. Use public sources according to their licenses and do not send benchmark data, candidate code, or credentials in search queries. Iterate using the RSI teacher and student for this operator. The coordinator submits each selected trial to SOL and pushes the official score to the GitHub score ledger as it arrives.

### Normalize every hardware budget to B200

The current development target is a shared B200 (SM100). The sole optimization objective is the official SOL-ExecBench B200 score (SM100). For the same operation, data type, sparsity and instruction path, normalize validated capacity to B200 = 1.0. If the local capability is 1.5, use at most 1.0 in every design, heuristic and tuning model. Apply the stricter physical resource limit where it can be enforced. A B300 timing or a ratio derived from one is a local diagnostic. Use the official B200 workload result to rank candidates.

Identify packed INT4, native INT4, and NVFP4 explicitly. NVIDIA's published 1.5× Blackwell Ultra FP4 inference example concerns floating point. For an INT4 path, confirm the actual SM100 instructions and limits for that workload. Keep the comparison qualitative if the B200 rate is unknown. Do not infer a B200 score from a device-wide multiplier.

When a promising official submission misses a workload, use the reported failing workload UUIDs to reproduce its shapes, strides, dtype, alignment and runtime prerequisites. Fix those cases with a correct SM100-compatible implementation or a fallback selected by general input properties. Prioritize complete B200 coverage and retain the fastest verified full B200 artifact while exploring distinct repairs.
