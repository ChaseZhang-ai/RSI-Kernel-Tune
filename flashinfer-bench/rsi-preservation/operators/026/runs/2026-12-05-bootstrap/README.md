# Operator 026 B200 bootstrap

Operator `026_rmsnorm_h7168` is SOL kernel `235`. This round used repository revision `bef6779a571ac1d7210a86d2d32e6d9999e8a068` and the exact preserved standalone seed from official evaluation `106239`. The seed SHA-256 is `af64ac654c0a531ce5c063159c40061e61f335edfdc5e6747c17f648bd21b27d`.

## Official evidence

At 21:40 CST on December 5, 2026, the public B200 v1.1 leaderboard showed Infinigence AI in first place at **0.876000** SOL (submission `61796`) and the latest public ranked entry, `112211`, at **0.857653**. The preserved standalone seed scored **0.778375** with 8/8 workloads. The historical collection child `106095` covered 8/8 at **0.788612**. The latest preserved campaign results were `107810` at **0.756158** and `107754` at **0.755797**, both 8/8. `107657` covered 7/8 and reported a runtime error on batch 7. The preserved evaluator summary provides no cause for that error. [Public board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/235/B200) · [Historical baseline](../../current/prior/baseline-b200.json) · [Campaign results](../../current/prior/B200_CAMPAIGN.json)

## Frozen card

| Card | Batch | Official workload UUID |
| --- | ---: | --- |
| `wl0` | 7 | `98773f58-2d55-497d-a79d-df0bca20e369` |
| `wl1` | 1 | `f1133b8c-5ab3-4cf5-b753-84a32d9e3661` |
| `wl2` | 32 | `08ca44b8-2c3a-407d-87a7-85454ef4d748` |
| `wl3` | 18 | `00b8ce81-3357-41ea-b7ec-731439bc51ad` |
| `wl4` | 539 | `e8073f61-7ae6-44d0-9b13-29199e6c5595` |
| `wl5` | 14521 | `5b601f70-1495-4c70-9870-e05dc771f1c1` |
| `wl6` | 11949 | `75e6d0e3-a957-47fe-84ff-d3e492f505ae` |
| `wl7` | 64 | `d1ebd937-923e-44b2-8e4e-3e9194aa8d09` |

The card preserves destination passing via `run(hidden_states, weight, output)`, BF16 activations and weights, FP32 RMS and products, epsilon `1e-6`, and BF16 output. The generated judge was checked byte for byte against the framework template. It requires all eight workloads to pass across ten correctness rounds with `abs(error) <= 0.01 + 0.01 * abs(reference)` at 99% coverage, shape and dtype checks, and the suite integrity checks. Timing is the cold-L2, single-call CUPTI span over 50 samples after ten warmups, with SM and memory clocks locked at 1500 and 3996 MHz. The official B200 aggregate SOL determines promotion.

## Independent turns and experiment

Both roles used the shipped RSI Codex backend with `gpt-6.2-sol` at medium effort. The [teacher guidance](teacher-guidance.md) proposed three isolated decisions. The student saw the approved source-free guidance and the allowlisted seed in a separate local clone. The [student decision](student-decision.md) committed `bf34e7148eb199a36b71a863d51d97917043cc0b` on seed parent `abc679a270af0737a611f93f0fca67601e8eca35`. The [candidate](candidate.py) applies `evict_last` to large-batch weight loads only. Its SHA-256 is `6f9b466a4cd8d758bdb8eb63c3f978a2072b680cc1823b526ac30668723f85d6`.

The repository's submission validator accepted the exact seed. Triton 3.6.0 emitted SM100a cubins for all six seed and candidate specializations without a GPU. In the aligned offline large specialization, the seed PTX had zero `evict_last` qualifiers. The candidate emitted seven `L1::evict_last` load modifiers and seven `L2::evict_last` policy creations. The test therefore changes policy at both levels. Compiler-reported shared memory was 16 bytes for both. A CPU Triton interpreter comparison at batches 1, 7, 539 and 1024 produced bitwise-equal outputs for the two sources and a 1.0 match fraction against the eager BF16 result. The selected framework and board test suites passed all 304 tests in a CPU-only environment. [Seed compilation](seed-sm100-compile.json) · [Candidate compilation](candidate-sm100-compile.json) · [CPU interpreter check](candidate-cpu-check.json) · [NVIDIA PTX cache priority semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-eviction-priority-hints)

```bash
archive=flashinfer-bench/rsi-preservation/operators/026/runs/2026-12-05-bootstrap
CUDA_VISIBLE_DEVICES='' uv run --no-project --with 'triton==3.6.0' \
  python "$archive/compile_sm100.py" "$archive/candidate.py"
```

## Live round status

Native card generation and loop dry-run passed. The independent teacher’s [native milestone](milestone.md) passed the framework’s fresh-authoring validator and is staged in the live workspace with the original seed. The student patch is archived as an experiment with no measured GPU correctness, speed, or official evaluation ID. Direct SSH from WSL to the shared Nebius B200 timed out. The live correctness and CUPTI gates await the verified route and shared GPU lock. Official evaluation awaits the shared dispatcher and authenticated quota check.

## Locked B200 comparison on December 6

Native job `1796491938` ran the exact archived source, passing and timing **8/8 workloads** at locked 1500/3996 MHz using the cold-L2 CUPTI kernel span. It measured **0.8038 local SOL** versus **0.7974** for the [exact seed](../2026-12-06-b200-seed/evaluation.json) under the same protocol. The aggregate geometric mean was 7.0 µs in both displayed readings. [Candidate evaluator evidence](b200-evaluation.json)

| Batch | Seed (µs) | Candidate (µs) |
| --- | ---: | ---: |
| 14,521 | 67.4 | 65.7 |
| 11,949 | 56.8 | 55.1 |

Both large workloads showed a lower latency in the single comparison. Alternating seed and candidate runs are needed to establish the repeatable effect and quantify noise. The exact seed remains the comparison anchor. The candidate fell below the live tenth-place qualification cutoff of **0.857881** and stayed out of the central queue. [Public B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/235/B200)
