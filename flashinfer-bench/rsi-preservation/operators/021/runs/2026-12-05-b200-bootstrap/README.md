# B200 bootstrap for FlashInfer 021

The native RSI task was restored from the preserved operator 021 Gluon seed and NVIDIA SOL-ExecBench kernel 230. Both agent roles use the shipped Codex backend with `gpt-6.2-sol` at medium effort. The preserved one-hour and two-teacher-round budget and 0.0011047816 ms stopping target carry into the first run. The development and target architectures are SM100 for this campaign.

## Contract and baseline

- `run(hidden_states, weight, output)` writes BF16 output in place. The operation computes FP32 squared reduction across 128 features, reciprocal root with epsilon 1e-6, and multiplication by the BF16 weight converted to FP32 before rounding the result to BF16.
- All 14 workload rows in the shared campaign dataset match the NVIDIA Parquet row at revision `63699402f003496acc3af4eb534a5304a8ac1ea9`, including their original UUIDs and input descriptors. The evaluator uses 0.01 absolute and relative tolerances and a 0.99 required matched ratio. The generated card freezes the board's baseline and SOL latencies and selects all 14 rows for both judging and timing.
- The preserved kernel, prior submission, and collection entry share SHA-256 `97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3`. Its archived GB300 evaluator run passed 14/14 at 4.504 µs latency geomean. The identical seed passed 14/14 on standalone #106241 at 0.642910 SOL and timed 13/14 on collection child #107122. See [board evidence](board-evidence.md) and [GB300 results](../../../../../../reports/flashinfer-bench-results/021_rmsnorm_h128/).
- The native card retains the original destination-passing signature and the generated evaluator, with 1500 MHz SM and 3996 MHz memory clocks and cold-L2 CUPTI timing. The warm-start source is the student starting point. The shared prior carries that source, the sanitized board summary, and a pointer to the teacher-only reconnaissance. The native loop owns role prompts, milestone handoff, and candidate decisions.

## Verification and round status

- The repository's target checker reported zero static findings. Its Triton scan only recognizes conventional Triton decorators, so [the Gluon cross-compile](compile_seed.py) explicitly compiled four dispatch configurations with both tail policies and both pointer-alignment assumptions. Triton 3.6.0 produced 16 SM100 cubins on CPU. [Compiler output](sm100-compile.txt).
- The local submission validator passed. Across the targeted framework checks, 219 tests passed on the first run, the remaining Triton compiler test passed after installing CPU PyTorch, and 45 leaderboard runtime tests passed after installing their CPU dependencies.
- The shipped Codex launcher completed a separate connectivity smoke for each role. The launcher records the requested model and omits the served model in these responses. Teacher guidance and student decisions begin with the native GPU run.
- Native run `rsi-fb-021_261205-214255-6568` is staged in the ignored artifacts directory.
- Direct SSH to the shared Nebius B200 timed out on port 22 from WSL. The campaign coordinator is arranging a route and the official submission dispatcher. The bootstrap produced no measured candidate or official submission.

## Reproduction

With the campaign dataset and kernel metadata materialized in the shared read-only location, run from the repository root. Keep the generated task and run data under the ignored artifacts directory.

```bash
round=flashinfer-bench/rsi-preservation/operators/021/runs/2026-12-05-b200-bootstrap
bootstrap=.artifacts/operator-021-bootstrap
campaign=/home/zcz/solBench/.campaign
task="$bootstrap/rsi-fb-021"

PYTHONPATH=src python -m rsi_kernel_tune.scaffold rsi-fb-021 \
  --leaderboard sol-execbench \
  --dataset "$campaign/dataset" \
  --definition FlashInfer-Bench/021_rmsnorm_h128 \
  --sol-board "$campaign/public/230-kernel.json" --workload 0-13 \
  --init-kernel flashinfer-bench/rsi-preservation/operators/021/current/kernel.py \
  --base-dir "$bootstrap/generated-card" --no-git
mkdir -p "$task/leaderboard"
cp -R "$bootstrap/generated-card/operators/rsi-fb-021" "$task/leaderboard/card"
cp "$round/task.toml" "$task/task.toml"
cp "$round/board-evidence.md" "$task/leaderboard/card/prior/"

PYTHONPATH=src python -m rsi_kernel_tune new "$task" --dry-run
python "$round/compile_seed.py" \
  flashinfer-bench/rsi-preservation/operators/021/current/kernel.py
```

Use the verified SSH alias with `FK_DELIVERY=ssh`, `REMOTE_WORKDIR=/home/solbench/solbench-rsi` and `FK_GPU=0` for `forge run`. The shared remote directory and GPU index coordinate the framework device lock. The official dispatcher should check live account usage before a submission.
