# Operator 013 preflight, 2026-12-05

The B200 v1.1 public leaderboard for kernel 222 lists QiMeng-KernelAgent first at **0.942632 SOL**, submission **110039**, with 48/48 workloads faster than baseline. Use this live ranking for the first-place target. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/222/B200?evaluation_stack_version=v1.1)

The starting tree is preservation commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. Its `current/kernel.py` matches submission **107707** at SHA-256 `0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c`. That official trial reported **0.814879 SOL, 44/48 timed**. The newest operator result in the repository, **107804**, reported **0.782132 SOL, 43/48 timed**. The earlier public-tree source, submission **106237**, timed 45/48. The archive has no complete confirmed B200 candidate.

| Official trial | Workloads with `RUNTIME_ERROR` |
| --- | --- |
| 107707 | `wl9`, `wl12`, `wl33`, `wl39` |
| 107804 | `wl1`, `wl7`, `wl12`, `wl26`, `wl41` |

The overlap is `wl12` (`7e5dca40-aa7a-4128-ba16-359c7218a5e7`), batch 1 with 14 KV indices and a 16-token grouped direct tile. `wl11` uses that same specialization with 10 indices and timed in 107707. The [preserved replay decision](../../runs/rsi-fb-013_261128-013606-bf2e/milestone.md) records control pairs for the other failures, including two packed decode and merge paths at batch 64. The archive assigns the generic runtime status and leaves the failing stage unresolved. The prior GB300 standalone 48/48 results and CUPTI diagnostics describe their own source and device. [Archived bench results](../../../../../../reports/flashinfer-bench-results/013_gqa_paged_decode_h32_kv8_d128_ps1/README.md)

## Native card

The full SOL card has 48 distinct UUIDs (16 each at batches 1, 16, and 64). Its inputs fix page size 1, 32 query heads, eight KV heads, and head dimension 128. The DPS entry writes BF16 `output` and FP32 base-2 `lse` to the supplied tensors. The card uses ten seeded numeric rounds and `abs(got - ref) <= 0.01 + 0.01 * abs(ref)` with a 99% matched-element floor. All 48 rows permit matching negative infinity. The card's timing uses locked 1500/3996 MHz clocks and the cold-L2 single-call CUPTI protocol. [Public problem record](https://research.nvidia.com/benchmarks/sol-execbench/api/kernels/222)

The generated workload order, tolerances, scalar inputs, baseline and SOL times, DPS signature, and all safetensors bytes were checked against the shared data. All index arrays have monotonic row offsets, the expected lengths and in-bounds page IDs. Independent materialization from NVIDIA dataset revision `63699402f003496acc3af4eb534a5304a8ac1ea9` and FlashInfer trace revision `da915083d4c7c5e61aa3005e3d17ae488e0fc71c` agreed on the workload rows. The seed passed syntax and the repository's static integrity check. The [offline compile results](sm100-compiles.json) cover 15 distinct dispatch signatures selected by the seed across all 48 workloads. Triton 3.5.0 produced SM100 cubins, with at most 36,864 shared bytes per CTA. This offline probe uses meta tensors and compiles without runtime alignment hints. CUDA execution, numeric outcomes, CUPTI coverage and official score require device validation.

## Reproduction

Run from the operator checkout root with the shared dataset read-only.

```bash
export PYTHONPATH=src
archive=flashinfer-bench/rsi-preservation/operators/013/current
shared=/home/zcz/solBench/.campaign
python3 -m rsi_kernel_tune init sol-fb-013 --leaderboard sol-execbench \
  --dataset "$shared/dataset" --definition FlashInfer-Bench/013_gqa_paged_decode_h32_kv8_d128_ps1 \
  --workload 0-47 --sol-board "$shared/public/222-kernel.json" --language triton \
  --init-kernel "$archive/kernel.py" --prior "$archive/prior/REPLAY-EVIDENCE.md" \
  --prior "$archive/prior/B200_CAMPAIGN.json" --prior "$archive/official-feedback.json"
cp "$archive/task.toml" tasks/sol-fb-013/task.toml
card=tasks/sol-fb-013/leaderboard/card
python3 "$archive/preflight/verify_card.py" "$card/eval/leaderboard/problem.json" \
  "$shared/dataset" "$shared/public/222-kernel.json"
uv run --no-project --with 'triton==3.5.0' --with torch \
  --index https://download.pytorch.org/whl/cpu -- python "$archive/preflight/compile_seed.py" \
  "$card/kernel.py" "$card/eval/leaderboard/problem.json"
FK_DELIVERY=ssh FK_GPU=0 python3 -m rsi_kernel_tune new tasks/sol-fb-013 --dry-run
```

Set the gitignored SSH host and the campaign’s shared remote work directory before the dry run. The staged run ID is `sol-fb-013-b200_261205-214807-865d`. The dry run resolves both roles to the shipped Codex backend with `gpt-6.2-sol` and medium effort. A fresh launcher smoke call completed. The native loop requires its GPU job environment preflight before distillation. Direct SSH to the assigned B200 timed out, and the official client had no account token in its environment. Native teacher guidance, student decisions, SM100 runtime replay and official evaluation are pending B200 delivery and official submission access. The GPU delivery configuration uses the coordinator's shared remote path and GPU 0 for lock coordination.
