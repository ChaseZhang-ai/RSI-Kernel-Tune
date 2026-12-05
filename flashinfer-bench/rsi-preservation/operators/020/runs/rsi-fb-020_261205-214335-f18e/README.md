# Operator 020 B200 preflight

The native RSI run targets NVIDIA SOL-ExecBench v1.1 kernel 229. It uses the frozen destination-passing interface, all 19 official workloads, and the benchmark clock and correctness protocol. The restored card uses all 19 official routing trace files. The two Codex roles are configured independently with `gpt-6.2-sol` at medium effort. The framework revision is `bef6779a571ac1d7210a86d2d32e6d9999e8a068`.

## B200 results

| Submission | SOL | Timed workloads | Evidence |
| --- | ---: | ---: | --- |
| 103278 | 0.991855 | 19/19 | Public rank 1 on December 5, 2026, at 0.152767 ms |
| 106686 | 0.932883 | 19/19 | Exact warm start, SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231` |
| 107613 | 0.931619 | 19/19 | Archived full result |
| 107841 | 0.883864 | 18/19 | Archived partial result. Runtime error on `b8f4f012-a32e-4356-b4e1-7665b3d598af` |

The public page gives the SOL bound as `1.000000` at `0.110279 ms`. The leader's score is `0.991855`. [NVIDIA B200 board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/229/B200)

The seven-token workload in submission 107841 has local expert offset 192 and routing factor 2.5. The source diff lowers the down-projection pipeline depth from three to two for lengths of at least 2048. The seven-token workload uses the same sparse configuration under both binaries. The archived error has no diagnostic text. Retain 106686 and replay both exact sources through the same B200 card before attributing a cause.

## Frozen card and offline checks

The official definition uses 256 experts, 32 local experts, a 7168-wide hidden state, a 2048-wide intermediate state, and 128-element FP8 scale blocks. The judge checks the BF16 output shape, dtype and finiteness, uses seed 200 across ten rounds, and requires at least 99% of output elements within `0.01 + 0.01 * abs(reference)` for each workload and round. Timed jobs require the board's 1500 MHz SM and 3996 MHz memory clocks and use the cold-L2 CUPTI kernel span.

The upload validator accepted the seed and integrity lint returned a single informational environment-read finding. The generic `forge target compile-check` encountered unresolved placeholder Triton signatures. `compile_sm100.py` captures the launches from the host `run` with meta tensors, then compiles the pointer types and constants for SM100 with assumed 16-byte pointer alignment. It compiled 24 distinct launch specializations covering all 19 workloads with Triton 3.6.0. The archived partial candidate 107841 compiled 25 specializations with Triton 3.6.0. Its seven launches for the failed workload gave the same compiler summaries as the seed. These checks give compiler results only.

The CPU routing summary applies the public Torch selection rules to the public logits and bias. It records local occupancy and cutoff ties, which can differ across tie-breaking implementations. At T=7 the trace has 7 local routes over 7 active experts. At T=14107 it has 16,064 local routes over 32 experts. The summary measures neither the Triton implementation nor the projections.

The source dataset used `data/FlashInfer-Bench.parquet` with SHA-256 `89d1feacf02b6f8c07ec8d67a9dbb2c531652251095a7f762f2bc296f6a1fe74`. The trace blobs came from FlashInfer Trace. [SOL-ExecBench dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [FlashInfer Trace dataset](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace)

Run the target check against the `eval/leaderboard/problem.json` produced by `forge init --leaderboard sol-execbench --workload 0-18`, using the seed from `../../current/kernel.py`.

## Independent preflight candidate

An independent session using the shipped RSI Codex backend proposed bounding the down-projection grid for T>80. The handoff contains the invariants, falsification tests and full-coverage acceptance criterion. [Teacher guidance](teacher-guidance.md)

The student implemented the decision in a separate Codex session. For T>80, eight CTAs per effective SM stride over each active row tile and its 56 column tiles. The per-tile math and DPS signature match the seed. The candidate passed upload validation and integrity lint returned an informational environment-read finding. All 24 SM100 launch specializations compiled with Triton 3.6.0. Its persistent down projection uses 57,608 bytes of compiler-reported shared memory. A CPU enumeration also verified exact-once coverage in 16 cases. The candidate is held for B200 verification. [Candidate](candidate.py) · [Student decision](student-decision.md) · [Compilation record](candidate-sm100.json)

The board-validation, submission-policy, agent-backend, and integrity-lint test selection passed all 83 cases.

## GPU and official evaluation

Direct non-interactive SSH to the designated development machine returned exit 255 with a port 22 connection timeout. The bounded native launch reached NCU preflight and returned no benchmark result. The official dispatcher credentials were pending. No GPU correctness, timings, promotion, or official submission was recorded in this preflight.
