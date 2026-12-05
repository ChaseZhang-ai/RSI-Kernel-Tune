# Operator 012 bootstrap on 2026-12-05

Source checkout `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. Native RSI run `rsi-fb-012_261205-215504-bd88` was created from the shared campaign cache with the preserved seed, the SOL-ExecBench card, and two Codex roles configured as `gpt-6.2-sol` at medium effort. The preserved one-hour and two-teacher-round budgets carry forward. Set both development and target architectures to `sm100` for the shared B200.

[Official B200 evidence](official-b200.md) is included in the run card's `prior/` and referenced by the generated prior manifest. It gives both roles the seed's official outcomes and the first measurements to reproduce. Agent role prompts govern access to the reference and evaluator. The shipped backend returned the expected output for a connectivity probe and recorded no fallback. The backend reported no explicit model identity in that probe. Independent RSI teacher guidance and student decisions are pending the development GPU run.

The native loop dry run confirmed it will measure the definition reference through the card’s `ref` mode before distillation. The stock SOL card supplies the published scoring baseline but leaves the teacher’s source input and the local `ref` measurement unspecified. The local task’s `loop.toml.example` names the historical hybrid and [coordinator reference review](reference-review.md) as teacher inputs, retains the published scoring baseline, and adds the reference archives and upstream code sources to the student’s deny lists. The Codex backend carries these lists in its role prompts. The frozen definition, judge and timing code are the original generated files.

## Card and checks

- Pinned the NVIDIA SOL-ExecBench dataset at `63699402f003496acc3af4eb534a5304a8ac1ea9` and the FlashInfer trace revision 1.0 at `4ee6fc905cdef5ef6b941b73ff4a220c92aec470` for an independent comparison. The shared frozen card's definition, all 48 workloads and scoring rows matched. All 48 independent CSR payloads satisfied monotonic offsets, index bounds, expected lengths, and disjoint scratch slot ownership for the seed's split paths. Each batch size (1, 16, 64) has 16 workloads. The dataset has no empty rows.
- The public entry is destination-passing `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. Q and caches use BF16. CSR offsets and page IDs use int32. The output is BF16 and the base-2 LSE is FP32. The card uses SOL v1.1 from the repository's pinned evaluator with seed 200 and 10 correctness rounds. Per-output tolerances use `0.01 + 0.01 * abs(ref)`, 99% required matching and matching negative infinity allowed. The card locks the scoring clock to 1500 MHz SM and 3996 MHz memory and uses the leaderboard timing protocol.
- Repository tests for agent backends, leaderboard cards, integrity lint, target rules and Triton mode passed with 143 passed and 1 skipped. Static inspection raised no blocking target or integrity findings. The generic Triton compile check could not infer the seed's pointer types. [Typed compile probe](check_seed_sm100.py) supplied the real parameter types, launch options and constexpr values for the 48 workload axes and emitted cubins for 13 distinct SM100 launch configurations with Triton 3.5.0. The probe uses 148 SMs for the split-cap specialization and does not simulate tensor layout specialization, run kernels, or measure performance. [Compiler output](seed-sm100.json)

```bash
# Run from the clone root with the campaign dataset available.
round=flashinfer-bench/rsi-preservation/operators/012/runs/2026-12-05-bootstrap
seed=flashinfer-bench/rsi-preservation/operators/012/current/kernel.py
workloads=/home/zcz/solBench/.campaign/dataset/FlashInfer-Bench/012_gqa_paged_decode_h32_kv4_d128_ps1/workload.jsonl
uv run --no-project --with triton==3.5.0 python "$round/check_seed_sm100.py" "$seed" "$workloads"
uv run --no-project --with pytest pytest -q tests/test_agentbackends.py tests/test_leaderboard.py tests/test_integrity_lint.py tests/test_target_rules.py tests/test_triton_mode.py
```

## Pending evaluation

Direct noninteractive SSH probes to `10.96.0.45:22` timed out. The shared development lock is keyed on `/home/solbench/solbench-rsi` and GPU 0. Once the shared route is verified, the first scoped seed replay is `forge bench <task> --candidate <seed> --workloads 9,10,13,16,19 --repeat 3`, followed by the full card and native loop. The commander is arranging the official dispatcher and account access, so authenticated quota checks and official evaluation IDs are pending. This bootstrap contains no new candidate or fresh GPU score.
