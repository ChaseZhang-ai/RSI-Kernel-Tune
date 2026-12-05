# Operator 008 bootstrap, 2026-12-05

- Operator `008_gemm_n4096_k14336`, NVIDIA SOL kernel `217`, B200 v1.1. The public leader at retrieval was Golden Bridge, submission `77722`, at **0.714780 SOL** and **30.389 µs**. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/217/B200)
- The preserved seed was taken byte for byte from [current/kernel.py](../../current/kernel.py). SHA-256 `4b96bdc29ebae9bc815dd88b45df1850e53c9c0c2ffd89968f6e7d044c098956`. Its archived official evaluation `107453` passed **43/43** and scored **0.303160 SOL**. [Official result](../../submissions/4b96bdc29ebae9bc815dd88b45df1850e53c9c0c2ffd89968f6e7d044c098956/result.json)
- [B200 evidence](b200-evidence.json) joins the archived failed-workload UUIDs to the official input shapes. Evaluation `106689` reported 0.399310 across 38 timed workloads and missed M=144, 208, 2053, 2379 and 8192. Evaluation `107670` timed 41 workloads and missed M=40 and 184. Both remain incomplete. The latest archived result, `107943`, timed 37 of 43.
- Base repository commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. Native RSI run `rsi-fb-008_261205-214429-31fc` was created from the official 43-workload card. Both role smoke calls through `scripts/agent-codex.sh` returned successfully in independent sessions, requesting `gpt-6.2-sol` at medium effort. The Codex launcher reported clean refusal checks and did not report a resolved model ID.

The [reference review](references.md) records exact-source B200 comparisons, GB300 follow-up evidence and upstream provenance for the teacher.

## Workload and evaluation checks

The definition is FP16 DPS with `run(A, B, C)`, preallocated C, and `C = A @ B.T`. The shared official definition and workload list matched an independent extraction from the NVIDIA dataset. The 43 workloads have distinct UUIDs and matching board axes in board order. Every workload declares random inputs and inherits the pinned SOL judge defaults. The native card uses seed 200 and 10 correctness rounds. Each element passes at `abs(error) <= 0.01 + 0.01 * abs(reference)`, with a minimum matched fraction of 0.99 and the evaluator's shape, dtype, non-finite and integrity checks. Timing is cold L2 with 10 warmups, 50 samples, shifted addresses and CUPTI kernel span. The card's evaluator and timer both matched the repository templates byte for byte. [NVIDIA SOL-ExecBench source](https://github.com/NVIDIA/SOL-ExecBench/tree/a9fa0804c793d438e70850c33fe34426e66d53dd)

The run uses [task.toml](task.toml) with SM100 as both development and graded architecture. It requests the student role's offline policy. The unsealed card exposes the existing seed and sanitized numeric evidence as warmstart prior. The shipped Codex backend conveys the role policy through prompts. The coordinator keeps submission credentials outside the run.

## Reproduce the card

From the repository root, set `SOL_DATASET` to the directory that contains the official `FlashInfer-Bench` problem tree. Set `SOL_KERNEL_RECORD` to the public `/api/kernels/217` JSON.

```sh
operator=flashinfer-bench/rsi-preservation/operators/008
bootstrap="$operator/runs/bootstrap-2026-12-05"
forge init rsi-fb-008 --leaderboard sol-execbench --dataset "$SOL_DATASET" \
    --definition FlashInfer-Bench/008_gemm_n4096_k14336 --workload 0-42 \
    --language triton --init-kernel "$operator/current/kernel.py" \
    --sol-board "$SOL_KERNEL_RECORD"
cp "$bootstrap/task.toml" tasks/rsi-fb-008/task.toml
cp "$bootstrap/b200-evidence.json" tasks/rsi-fb-008/leaderboard/card/prior/
forge prior build tasks/rsi-fb-008
forge new tasks/rsi-fb-008 --dry-run
```

## SM100 compile check

[The compile report](seed-sm100.json) records all eight successful GPU-free kernel specializations reached by the 43 official shapes. The checker used the board's fbtriton package, version 3.7.1, with CPU PyTorch 2.9.0. The report covers compiler code generation for the seed's contiguous FP16 entry, FP32 split partials and FP16 output. The offline compiler skipped host launcher generation, and the check makes no timing or correctness measurement. The repository export integrity check returned zero findings.

```sh
PYTHONPATH=src python "$bootstrap/check_seed_sm100.py" "$operator/current/kernel.py" \
    "$SOL_DATASET/FlashInfer-Bench/008_gemm_n4096_k14336/workload.jsonl"
```

The focused repository suite finished with 281 passed and 4 skipped. It covered agent backends, role policy and exposure, leaderboard cards, target compilation, integrity, the board client, campaign targets and the job lock.

## Current blockers

Direct SSH to the private development host timed out on repeated probes. The coordinator prepared SSH delivery on GPU 0 with the campaign's shared remote work directory, which is the scope of the repository runner's GPU lock. The official dispatcher is pending account access and live quota verification. This bootstrap has no new GPU correctness or timing result, candidate decision, or official evaluation.
