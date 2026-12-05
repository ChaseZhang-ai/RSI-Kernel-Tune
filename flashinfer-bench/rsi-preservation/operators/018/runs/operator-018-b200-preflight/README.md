# Operator 018 B200 preflight

This round staged the native SOL-ExecBench card and ran independent Codex teacher and student preflight turns via the repository launcher. The measured RSI loop is pending B200 access. D01 changes the existing long-context split from 128 to 256 pages and is queued for testing. The archived full-pass kernel remains the warm start.

| Evidence | Official ID | Coverage | SOL |
| --- | ---: | ---: | ---: |
| B200 v1.1 rank 1, checked 2026-12-05 | 102901 | 47/47 | 0.978089 |
| Archived warm start | 107617 | 47/47 | 0.942347 |
| Latest completed archived RSI trial | 107813 | 46/47 | 0.921197 reported |
| Highest scoring incomplete archived RSI trial | 107429 | 46/47 | 0.921771 reported |

The public service now lists the historical 0.997249 entry, ID 108275, as disqualified. The recent public and campaign evidence is recorded in [official-feedback.json](official-feedback.json). The two incomplete RSI submissions returned a runtime error on separate batch-64 workloads, with 68,745 and 48,045 page indices. The service did not expose a root cause. [Official B200 v1.1 ranking](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/227/B200)

The baseline bytes match official ID 107617 by SHA-256. The repository anchor is `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. [Teacher guidance](teacher-guidance.md) and the [student decision](student-decision.md) were generated in separate `gpt-6.2-sol` medium-effort launcher sessions. The launcher reported clean completion and did not surface the effective model. Each role received the warm-start source and the sanitized result and contract summary. The student also received the teacher's decision and edited only its local candidate source. [Agent sessions](agent-sessions.json)

## Local checks

The frozen card contains all 47 official workloads and matched each to the official B200 scoring rows. The native loop dry run exited 0. A CPU trace check verified that each blob had valid CSR boundaries and page IDs and that the producer and merge agreed on split coverage at 32, 64, 128 and 256 pages. It uses the published destination-passing signature, with BF16 output and FP32 base-2 LSE. For each output and all ten trials per workload, the official gate requires a matched fraction of at least 0.99 under absolute plus relative tolerance of 0.01 each. Matching negative infinity is allowed. The board protocol uses single-call CUPTI timing with cold L2.

The [candidate](candidate.py) passed the board file validator and preserves the baseline's exact signature. The [offline compiler check](compile_sm100.py) drove the actual Python dispatch using meta tensors derived from the official workload definitions. Stock Triton 3.6.0 and the official compiler package `fbtriton==3.7.1` each emitted SM100a cubins for all 14 observed specializations of both sources. The fork reports its internal version as `3.7.0+fb.beta`. That check compiles real argument types and launch constants without specializing pointer alignment or executing device code. [Stock baseline](baseline-sm100.json) · [Stock candidate](candidate-sm100.json) · [Official compiler baseline](baseline-fbtriton-sm100.json) · [Official compiler candidate](candidate-fbtriton-sm100.json)

The shared B200 SSH endpoint timed out before authentication. The official account credential has not been injected, so the official quota and dispatcher availability remain unverified. No candidate timing, GPU correctness, promotion or official submission ID is available.

## Reproduction

From the repository root with PyTorch, Triton and the repository CLI installed, set `SOL_DATASET` to the official benchmark tree with the referenced trace blobs and `SOL_OPERATOR_227` to the official kernel detail JSON. The campaign's shared dataset and kernel detail JSON provide these inputs.

```bash
operator=flashinfer-bench/rsi-preservation/operators/018
round="$operator/runs/operator-018-b200-preflight"
definition=FlashInfer-Bench/018_mla_paged_decode_h16_ckv512_kpe64_ps1

forge init rsi-fb-018 --leaderboard sol-execbench \
  --dataset "$SOL_DATASET" --definition "$definition" --workload 0-46 \
  --sol-board "$SOL_OPERATOR_227" --init-kernel "$operator/current/kernel.py" \
  --prior "$round/official-feedback.json" --prior "$round/teacher-guidance.md" \
  --prior "$round/student-decision.md"
cp "$round/task.toml" tasks/rsi-fb-018/task.toml
forge prior build tasks/rsi-fb-018
forge new tasks/rsi-fb-018 --dry-run

python "$round/compile_sm100.py" "$operator/current/kernel.py" "$SOL_DATASET/$definition/workload.jsonl"
python "$round/compile_sm100.py" "$round/candidate.py" "$SOL_DATASET/$definition/workload.jsonl"
```

Native run `rsi-fb-018_261205-214533-fc0f` uses the campaign's shared `/home/solbench/solbench-rsi` remote work directory and GPU index 0. Native SSH delivery uses this directory and GPU index for its remote lock. After the B200 route is verified, establish the baseline on all 47 workloads and pair the D01 candidate against it. Submit a validated improvement through the campaign dispatcher under the account's current service quotas.
