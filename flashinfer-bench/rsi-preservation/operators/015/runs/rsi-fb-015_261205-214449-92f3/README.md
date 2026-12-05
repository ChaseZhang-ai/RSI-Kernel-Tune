# Operator 015 native RSI bootstrap

Prepared on December 5, 2026 for SOL-ExecBench kernel 224, `015_gqa_paged_prefill_causal_h32_kv8_d128_ps1`. The native run is `rsi-fb-015_261205-214449-92f3`. Its configuration requests independent Codex teacher and student turns using `gpt-6.2-sol` at medium effort. The shipped agent launcher completed a backend smoke test. The native loop is awaiting development B200 access before its job preflight and first teacher turn.

## Baseline and reproduction priorities

The preserved warmstart from `current/kernel.py` has SHA-256 `de8dde4acf322a94165b4528f6ee68c64782eaa6fbc59e96cfc46b05c3bb79d3`. It matches evaluation 106734, the best incomplete archived B200 result with 37 of 38 workloads timed and a reported `0.955312` SOL. The most recent archived result, 107942, timed 35 of 38 and reported `0.903692` SOL. NVIDIA's submission endpoint confirms that both results have `is_correct=false` on B200 v1.1. Public leader LoongSage @ baidu-baige, evaluation 77831, scored `0.992423` with all 38 workloads at a reported 3.516 µs latency. The public download endpoint requires authentication to read the leading sources. [Official B200 v1.1 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/224/B200)

| Evaluation | Workload | UUID | Status | Live metadata |
| --- | --- | --- | --- | --- |
| 106734 | `wl1` | `25f2945c-c282-47a9-ac12-bbc702a218f4` | `RUNTIME_ERROR` | 1 active query, longest KV span 34 |
| 107942 | `wl2` | `75ab4c21-455f-42be-a081-e5d40d2894d4` | `RUNTIME_ERROR` | 28 active queries, 13,487 empty-prefix queries, longest KV span 1 |
| 107942 | `wl3` | `16380f11-9757-43fe-8b3e-2f74620e2cef` | `RUNTIME_ERROR` | 33 active queries, 12,701 empty-prefix queries, longest KV span 2 |
| 107942 | `wl26` | `7e6843d3-b230-43b4-923c-05b066fe0653` | `RUNTIME_ERROR` | 12 active queries, 111 empty-prefix queries, longest KV span 8 |

## Frozen card and offline checks

The native card freezes all 38 official workload rows and their safetensors metadata from FlashInfer trace `1.0`. The NVIDIA Parquet checksum is `89d1feacf02b6f8c07ec8d67a9dbb2c531652251095a7f762f2bc296f6a1fe74`. The 38 scoring rows matched the NVIDIA kernel API. The metadata passed CPU checks for int32 dtype, indptr endpoints and monotonicity, and in-range page indices. The preserved warmstart and the published v2 each passed the repository's file validation and matched the DPS signature. [NVIDIA dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [FlashInfer trace 1.0](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/tree/1.0)

The DPS entry writes a BF16 attention output and FP32 base-2 log-sum-exp. The frozen judge uses ten input rounds with seed 200, `atol=rtol=1e-2`, a 0.99 matched-ratio floor, and allows matching negative infinities. It applies the same cold-L2 CUPTI timing contract with clock targets of 1500 MHz SM and 3996 MHz memory. The archived SOL-bound latency remains the framework's stretch target. Candidate ranking and promotion depend on complete official B200 results.

The repository's generic compile checker found no static rule violations and returned unknown for the Triton functions using placeholder signatures. The concrete reproducer captures the preserved kernel's launch signatures using meta tensors and the target B200 SM count, then cross-compiles the selected variants with Triton 3.6.0. It produced SM100 cubins for 28 specializations across all 38 workloads with at most 32 KiB shared memory. This covers local code generation. Actual launches, grader toolchain compatibility, numerical correctness, and performance still need B200 execution.

Rebuild from the repository root once the shared dataset and public kernel record are available.

```bash
campaign=/home/zcz/solBench/.campaign
op=flashinfer-bench/rsi-preservation/operators/015
record="$op/runs/rsi-fb-015_261205-214449-92f3"
forge init rsi-fb-015 --language triton --leaderboard sol-execbench \
  --dataset "$campaign/dataset" \
  --definition FlashInfer-Bench/015_gqa_paged_prefill_causal_h32_kv8_d128_ps1 \
  --workload 0-37 --sol-board "$campaign/public/224-kernel.json" \
  --init-kernel "$op/current/kernel.py" \
  --prior flashinfer-bench/015_gqa_paged_prefill_causal_h32_kv8_d128_ps1/submission.py
cp "$record/task.toml" tasks/rsi-fb-015/task.toml
cp "$record/official-feedback.json" tasks/rsi-fb-015/leaderboard/card/prior/B200_CAMPAIGN.json
cp "$record/CAMPAIGN.md" tasks/rsi-fb-015/leaderboard/card/prior/CAMPAIGN.md
cp src/rsi_kernel_tune/card_template/eval/ncu_probe.py \
  tasks/rsi-fb-015/leaderboard/card/eval/ncu_probe.py
env -u FK_TARGET_SMS python "$record/sm100_specializations.py" "$op/current/kernel.py" \
  tasks/rsi-fb-015/leaderboard/card/eval/leaderboard/problem.json
```

Both roles receive the sanctioned warmstart and public priors through the card. The native loop supplies teacher guidance to the student through the milestone and keeps the evaluator outside student edits. Direct SSH checks timed out before authentication. The intended framework GPU lock is keyed by the shared remote work directory and GPU 0. Official evaluations await the shared dispatcher and authenticated service capacity. No new candidate or official evaluation ID exists for this bootstrap.

## Follow-up diagnostics

All 176 selected repository tests passed across leaderboard generation, the leaderboard runtime, submission validation and policy, and campaign planning and execution. The local CPU environment needed NumPy for safetensors serialization. Integrity lint emitted one informational finding for the warmstart's `FK_TARGET_SMS` read, which falls back to the queried device SM count. It emitted no findings for published v2.

An interpreted check ran the card's ten correctness rounds for `wl0` and `wl1`. The stock Triton 3.6.0 NumPy interpreter mishandled `wl1` BF16 dots. With NumPy 2.3.5 and a test-process shim that decodes BF16 dot operands to FP32 before multiplication, `wl0` and `wl1` each matched 100% of tested elements. Their maximum absolute errors were `9.5367431640625e-07` and `0.0078125`, respectively. The shim only affects CPU interpretation. The official `wl1` runtime error still needs a synchronized SM100 launch to diagnose.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python "$record/interpreter_check.py" "$op/current/kernel.py" \
  tasks/rsi-fb-015/leaderboard/card/eval/leaderboard/problem.json
```

The strongest same-device archived comparison on GB300 measured published v2 at 8.208 µs versus 12.357 µs for the earlier direct-launch baseline, each with all 38 workloads passing. The fused empty-prefix path and the bounded split-KV grid produced the largest documented wins for the long empty-prefix and long-KV cases, respectively. The isolated-query repair attempts shifted failures to other workloads in official grading. Replaying the seed's one failure and the latest trial's three failures on SM100 is the next way to distinguish launch, arithmetic, and timing failures. [Archived GB300 evidence](../../../../../../reports/flashinfer-bench-results/015_gqa_paged_prefill_causal_h32_kv8_d128_ps1/README.md)

The local kernel library has AKO4X's MIT-licensed paged GQA decode source at `ce030ebd855dffb7ba6bdaef7ba7504a92cb9393`, which provides an adjacent split-KV merge and launch-topology reference. Hyra's Apache-2.0 ragged GQA prefill at `b24e7f5543f08069fe190e98c5c05b62ca28a074` provides causal tiling context for a contiguous input layout. The SM100 hardware knowledge base documents indexed TMA gather and Triton descriptor setup costs, which give a way to price a separate long-KV experiment after covering the failing workloads. [AKO4X metadata](../../../../../../kernel_library/kernels/ako4x-gqa-paged-decode-h32-kv8-d128-ps1-triton_flash_decode_split_stages4/meta.json) · [Hyra metadata](../../../../../../kernel_library/kernels/hyra-016_gqa_ragged_prefill_causal_h32_kv4_d128/meta.json) · [Triton TMA notes](../../../../../../hw_kb/triton/sm100/blackwell_tma_and_warp_specialize.md) · [Indexed TMA gather notes](../../../../../../hw_kb/cuda/sm100/tma_gather4_indexed_rows.md)

## Shared B200 bring-up

SSH and clock verification succeeded through the shared job runner. In job `1796479078`, NCU reported that `eval/ncu_probe.py` was missing from the staged board card. The first run was stopped before teacher or student work, and the unmodified probe was copied from the repository template into the local card. Forge created the replacement native run `rsi-fb-015_261205-220100-b782`, using the same SM100 kernel, evaluator, and shared GPU lock.

The local cross-compile was repeated with Triton 3.5.0 to match the development image. All 28 launch specializations again produced SM100 cubins, with a maximum of 32 KiB shared memory. This compile-only test used the preserved `106734` source and covered the dispatch choices of all 38 workloads.

The `107942` source differs from `106734` by an isolated-query dispatch and its kernel, selected when there is one request, at most two queries and 5 to 64 page indices. None of `107942`'s three failing workload shapes select that branch. The same kernel bodies run on those shapes in both exports. Those result differences alone cannot isolate a kernel regression. Compare synchronized launches and the evaluator timing phase on the matched B200 cases before attributing the failures to the isolated-query repair.
