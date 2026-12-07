# Operator 026 small-batch replication experiment

Independent trial from exact standalone B200 seed `106239`, which scored **0.778375** over 8/8 workloads. This trial does not include the weight cache-policy change from the [bootstrap](../2026-12-05-bootstrap/README.md).

## Prior evidence and decision

- The [original Triton sweep](../../../../../../reports/flashinfer-bench-results/026_rmsnorm_h7168/sweep.csv) tested two and four replicated slices at eight and sixteen warps for batch 18. With sixteen warps and wraparound, two slices recorded 3.136 µs and four recorded 3.0715 µs on GB300. The archived sweep and [follow-up](../../../../../../reports/flashinfer-bench-results/026_rmsnorm_h7168/round2.csv) contain no eight-slice comparison with the seed indexing at that shape.
- The archived batch-539 padded path already tested four and eight warps at 6.560 and 6.208 µs on GB300. The teacher removed that duplicate from the preflight queue. The GB300 readings establish which trials were covered and motivate the independent experiment. [Operator report](../../../../../../reports/flashinfer-bench-results/026_rmsnorm_h7168/README.md)
- The source at [current kernel](../../current/kernel.py) and the collection submission are byte-identical. The seed credits the repository’s [Triton RMSNorm reference](../../../../../../kernel_library/kernels/sol-example-triton-rmsnorm/kernel.py) and cites QianQu’s archive for CTA replication. The candidate modifies the seed’s dispatch only and retains its Apache-2.0 SPDX header. [QianQu archive](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/main/kernels/FlashInfer/026_rmsnorm_h7168)

The independent [teacher](teacher-guidance.md) and [student](student-decision.md) used the shipped RSI Codex backend with `gpt-6.2-sol` at medium effort. The student commit is `31cd563a39bf02dc46035a44083e837a374a2a1f`, with the exact seed at parent `abc679a270af0737a611f93f0fca67601e8eca35`.

The [candidate](candidate.py) tries eight output slices per row for batches 8 through 18. The output span becomes 896 at 16 warps. It uses the seed’s circular indexing and full-row statistic. At batch 18 the grid grows from 72 to 144 CTAs, which can potentially use more of B200’s 148 SMs. CTA placement and latency require B200 measurement. Candidate SHA-256 is `f59e5513d2636261151c5c218f10f52dc5a64685f22b2cf0abd0cfd4def5b024`.

## Checks

The student checked slice ownership, statistic coverage, tail masking and the dispatch boundaries. The archived [offline compiler record](candidate-sm100-compile.json) shows the new 896-column specialization compiled to SM100a with 64 bytes of compiler-reported shared memory. The [CPU interpreter record](candidate-cpu-check.json) shows bitwise-equal seed and candidate outputs and a 1.0 match fraction against the eager BF16 calculation for every synthetic batch tested (1, 2, 7, 8, 18, 19, 32, 33 and 64).

```bash
base=flashinfer-bench/rsi-preservation/operators/026/runs
CUDA_VISIBLE_DEVICES='' uv run --no-project --with 'triton==3.6.0' \
  python "$base/2026-12-05-bootstrap/compile_sm100.py" \
  "$base/2026-12-05-replication/candidate.py" --extra-small-span 896
```

## Locked B200 result on December 6

Forge job `1796492628` evaluated the exact archived candidate and passed and timed all **8/8 workloads** at 1500/3996 MHz using the cold-L2 CUPTI kernel span. Its local SOL was **0.7970**, compared with **0.7974** for the [unchanged seed](../2026-12-06-b200-seed/evaluation.json). Batch 18 moved from **2.9 to 3.0 µs** at the recorded display precision. This single comparison provides no evidence of a repeatable improvement, so the seed remains the comparison anchor. Profiling did not establish the distribution of CTAs across SMs. The candidate has no official evaluation ID. [Sanitized evaluator result](b200-evaluation.json)
