# Operator 017 B200 continuation

## Baseline recorded 2026-12-05

| Evidence | SOL | Coverage |
|---|---:|---:|
| Public B200 v1.1 leader, #104032, 5.369 µs reported latency | 0.945392 | 21/21 |
| Public B200 v1.1 runner-up, #107098, 5.426 µs reported latency | 0.944749 | 21/21 |
| Most recent B200 v1.1 public result at readback, #112198 | 0.932015 | 21/21 |
| Strongest archived campaign B200 trial, #107655 | 0.852834 | 20/21 timed |
| Latest archived campaign B200 trial, #107940 | 0.728499 | 17/21 timed |

NVIDIA's public submission response exposed summary fields. The campaign archive supplies the per-workload failures for #107655 and #107940. The warm start in `../current/kernel.py` is byte-identical to the #107655 export (`f973ea978cc8228785aff56aab95a97b29151d66462a854ecec7907b623d688d`). Its unresolved runtime error was `wl2`, `bad384fa-037d-474f-9a09-0e9f1bb8f43e`, on the 35-token single-request short route. The four failures from #107940 map to `wl3`, `wl8`, `wl14` and `wl19`. Use exact-source B200 correctness replays to determine the first failing stage. All are included in the full task. [Public leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/226/B200) · [Public submissions](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions?kernel_id=226&gpu_type=B200&evaluation_stack_version=v1.1&limit=30) · [Archived feedback](../current/official-feedback.json)

The exact source at the collection submission path has a different hash (`fdf77e9f9f4fab41aa9c353872758af9b991de421029057cb5fef68f4c9ddbd2`). Its archived GB300 run passed 21/21 at 8.576 µs geometric mean. [GB300 evidence](../../../../../reports/flashinfer-bench-results/017_gqa_ragged_prefill_causal_h32_kv8_d128/README.md)

## Rebuild the native task

From the operator clone root, use the campaign's read-only dataset and public B200 timing snapshot. The definition, all 21 workload records and their scoring timings, and all 21 safetensors digests matched an independent reconstruction from the [NVIDIA dataset revision](https://huggingface.co/datasets/nvidia/SOL-ExecBench/tree/63699402f003496acc3af4eb534a5304a8ac1ea9) and [FlashInfer trace revision](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/tree/da915083d4c7c5e61aa3005e3d17ae488e0fc71c).

```sh
archive=flashinfer-bench/rsi-preservation/operators/017
uv run forge init rsi-fb-017 --leaderboard sol-execbench \
  --dataset /home/zcz/solBench/.campaign/dataset \
  --definition FlashInfer-Bench/017_gqa_ragged_prefill_causal_h32_kv8_d128 \
  --workload 0-20 --language triton \
  --sol-board /home/zcz/solBench/.campaign/public/226-kernel.json \
  --init-kernel "$archive/current/kernel.py" \
  --prior "$archive/current/official-feedback.json" \
  --prior "$archive/current/prior/baseline-b200.json" \
  --prior "$archive/continuation/public-feedback.json"
sed -e 's/dev_arch = "sm103"/dev_arch = "sm100"/' \
    -e 's/effort = "high"/effort = "medium"/' \
    "$archive/current/task.toml" > tasks/rsi-fb-017/task.toml
```

The DPS entry `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes BF16 output and FP32 base-2 log-sum-exp. For all 21 workloads, the SOL judge uses 10 rounds with seed 200, `atol=rtol=0.01`, a minimum per-output match ratio of 0.99, and matching negative infinity as the only nonfinite exception. The card times every workload with cold L2 and CUPTI at SM 1500 MHz and memory 3996 MHz. Keep the public evaluator's contract and integrity checks intact. [NVIDIA submission guide](https://research.nvidia.com/benchmarks/sol-execbench/blog/submission-guide) · [Native leaderboard task](../../../../../docs/leaderboards.md)

Use the verified SSH alias with `FK_DELIVERY=ssh`, `FK_GPU=0` and `REMOTE_WORKDIR=/home/solbench/solbench-rsi` for both `forge new` and `forge run`. This makes the native queue take the shared lock for GPU 0 and gives each run its own extraction tree. Use the native open leaderboard role policy. Both roles can see the frozen card and explicitly staged priors. Teacher-only artifacts, credentials and direct GPU access stay outside the student context. Pass export candidates to the campaign dispatcher, which reads the actual account limits and release timing before uploading.

The first GPU round is pending SSH reachability. Direct BatchMode SSH to port 22 timed out and the official account credential is pending. The Codex backend responded to an independent health check requesting `gpt-6.2-sol` at medium effort. That check generated no teacher guidance or student decisions. No new GPU correctness or official scores are available.

## SM100 cross-compilation

The repository's generic target probe found no static blocker and could not infer the Triton launch arguments. The scoped probe captured the archived seed's native Python dispatch and cross-compiled all 11 distinct configurations for the 21 card workloads into SM100 cubins with Triton 3.9.0. It uses meta tensors for the card's contiguous shapes and dtypes, so it does not execute GPU instructions or test correctness. The failing `wl2` configuration shared its build with four other official workload IDs. [Compiler output](seed-sm100-compile.json)

```sh
uv run python "$archive/continuation/compile_seed.py" \
  "$archive/current/kernel.py" \
  tasks/rsi-fb-017/leaderboard/card/eval/leaderboard/problem.json
```
