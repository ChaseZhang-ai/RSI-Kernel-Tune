# Operator 004 RSI bootstrap

`004_gemm_n128_k2048`, SOL kernel 213, B200 evaluation stack v1.1. Framework checkout `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. Native run `rsi-fb-004_261205-214853-2946` was created on December 5, 2026 with independent Codex teacher and student roles, both `gpt-6.2-sol` at medium effort. It snapshots the public evidence manifest for both roles and supersedes the initial card-only run `rsi-fb-004_261205-214258-5c93`. Their shipped launcher probes returned `ready` in distinct sessions. The optimization turns await GPU access.

The ready run is now `rsi-fb-004_261205-215447-a2c3`. Its snapshot adds the public 107728 control and the [reference comparison](references.md) for both roles. The two snapshots were checked against each other for identical workload definitions, evaluation code, numeric scoring inputs, and warmstart bytes.

## Input and judge

The card freezes the NVIDIA [FlashInfer-Bench dataset at `6369940`](https://huggingface.co/datasets/nvidia/SOL-ExecBench/blob/63699402f003496acc3af4eb534a5304a8ac1ea9/data/FlashInfer-Bench.parquet), checked against the [kernel API](https://research.nvidia.com/benchmarks/sol-execbench/api/kernels/213). Parquet SHA-256 `89d1feacf02b6f8c07ec8d67a9dbb2c531652251095a7f762f2bc296f6a1fe74`.

- DPS `run(A, B, C)` computes `C = A @ B.T`. All tensors are FP16, with shapes `[M, 2048]`, `[128, 2048]`, and `[M, 128]` respectively.
- All 25 workload IDs have distinct M and evaluator-generated A and B. The M values are 1, 2, 4, 5, 6, 8, 16, 17, 25, 32, 34, 63, 64, 93, 128, 172, 289, 492, 952, 8828, 11006, 12251, 12853, 14915, and 16294.
- The frozen evaluator uses ten correctness rounds, seed 200, and the SOL default gate of at least 99% of elements within `0.01 + 0.01 * abs(reference)`. The judge checks shape, dtype, finite outputs, and the all-zero output guard. Timing uses the cold-L2, pointer-shifted CUPTI span with 10 warmups and 50 measured calls at 1500 MHz SM and 3996 MHz memory.

## Evidence for both RSI roles

The archived latest submission `107947` used a Triton rewrite and reported 0.362581 SOL with 18/25 timed. Its seven runtime errors cover M=17 and all six large-M workloads (8828, 11006, 12251, 12853, 14915, 16294). Best archived partial submission `107430` used the current CUDA/Gluon warmstart and reported 0.625525 with 24/25 timed and a runtime error at M=14915. Trial `107834` had runtime errors at M=6 and M=64. The public detail API confirms the archived scores for `107947` and `107430`. It omits the per-workload logs, so the failure reasons within `RUNTIME_ERROR` are unknown. The public B200 v1.1 leader on December 5 was submission `99729`, at 0.726568 SOL and 4.070 µs. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

The warmstart is `current/kernel.py` (SHA-256 `2da948b553f63006009e383e4338e6092f64640ca9486845f37a94a5dfe36a54`). It matches the 107677 and 107909 collection sources. The top-level submission has SHA-256 `6e48da7cde42d44e01ad71c6d3ec82075a64f42bdbdfed7f6b08ab5f65ad62d1` and has historical 25/25 GB300 evidence at 5.368 µs. The archived `current/prior/SOURCES.json` gives the latter hash for `current/prior/submission.py`, whose preserved bytes actually match the warmstart. Use the source hash when comparing trials. Keep both sources as public warmstarts or priors. Use independent measurement to select a promotion.

Start with exact-source B200 correctness and timing on all 25. Keep workload IDs and classify build, launch, numerical, and CUPTI coverage failures separately. Include M=14915 and M=16294 in any focused staged-kernel check, and use the smaller M failures to check whether the issue also crosses native paths. The reported runtime errors span both paths and do not establish a common cause.

## GPU-free checks

The repository's agent backend, context, leaderboard, packaging, and export tests passed (127 tests). `forge new --dry-run` and `forge new` accepted the grouped task. The static rules had no blocking findings, and the repository target checker compiled the inline CUDA for `sm_100a` using CUDA 13.3.73. Triton 3.6.0 cross-compiled the full Gluon staged entry with both actual tile configurations, yielding 68,632 bytes of cubin with 196,852 B shared memory for `(64, 128, 4)` and 95,904 bytes with 196,884 B for `(128, 64, 6)`. These checks did not execute a GPU kernel.

```bash
op=flashinfer-bench/rsi-preservation/operators/004
uv run --no-project --with pytest python -m pytest -q tests/test_agentbackends.py \
  tests/test_agentctx.py tests/test_campaign_pack.py tests/test_integrity_export.py \
  tests/test_leaderboard.py
PYTHONPATH=src python3 -m rsi_kernel_tune target compile-check \
  "$op/current/kernel.py" --arch sm100 --timeout 75 --json
uv run --no-project --python 3.12 --with triton==3.6.0 python \
  "$op/rounds/2026-12-05-bootstrap/compile_gluon.py" "$op/current/kernel.py"
```

## Restore and run

From the numbered checkout, set `campaign` to the shared campaign directory holding the NVIDIA dataset and public board snapshot. The card copies the public warmstarts and sanitized evidence into `prior/`, visible to both roles under the framework's open leaderboard task policy. The framework keeps teacher work and the student workspace separate.

```bash
op=flashinfer-bench/rsi-preservation/operators/004
PYTHONPATH=src python3 -m rsi_kernel_tune init rsi-fb-004 \
  --leaderboard sol-execbench --dataset "$campaign/dataset" \
  --definition FlashInfer-Bench/004_gemm_n128_k2048 --workload 0-24 \
  --sol-board "$campaign/public/213-kernel.json" \
  --init-kernel "$op/current/kernel.py" \
  --prior flashinfer-bench/004_gemm_n128_k2048/submission.py \
  --prior "$op/submissions/ebbca3d259893a297f23a2218e071ea6dbeeca39f6f5362d1f0f3f5e021eef00/submission.py" \
  --prior "$op/current/official-feedback.json"
sed -e 's/dev_arch = "sm103"/dev_arch = "sm100"/' \
  -e 's/effort = "high"/effort = "medium"/g' \
  "$op/current/task.toml" > tasks/rsi-fb-004/task.toml
PYTHONPATH=src python3 -m rsi_kernel_tune prior build tasks/rsi-fb-004
sed -n '/^## Evidence for both RSI roles$/,/^## GPU-free checks$/{ /^## GPU-free checks$/d; p; }' \
  "$op/rounds/2026-12-05-bootstrap/README.md" >> tasks/rsi-fb-004/prior.md
cat "$op/rounds/2026-12-05-bootstrap/references.md" >> tasks/rsi-fb-004/prior.md
```

Direct SSH to the assigned B200 timed out. Once the shared route is verified, use SSH delivery on device 0 with the common `REMOTE_WORKDIR=/home/solbench/solbench-rsi` so all jobs participate in the same framework lock. Start the created run with `forge run`. Its first remote step probes NCU. The shared dispatcher stages a candidate by source hash and requires its commit and RSI run ID. Official account access and quota information are pending. This bootstrap produced no new candidate, promotion, or official submission ID.
