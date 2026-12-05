# Operator 006 B200 preflight

On 2026-12-05, Forge created native run `sol-fb-006_261205-214309-05cd` from repository commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. The run snapshot SHA-256 was `34c04488a73562f01fe82c4ec4fd62bdea43f3ea008e068b4fccc1886b274e7f`. Both roles are configured for the repository's Codex backend with `gpt-6.2-sol` and medium reasoning. Separate teacher and student backend smoke sessions both returned the expected marker with exit 0. The optimization loop awaits the first development B200 job. Teacher guidance, student candidate decisions, and new official evaluation IDs are pending.

## Baseline and contract

- Warm start `current/kernel.py` has SHA-256 `60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d` and matches the exact source of archived private evaluation #106684. That evaluation timed 28/29 and reported partial SOL 0.468700. Its runtime error was workload 27, `M=11006`, UUID `5ead6f71a44e46e2968fe3da8124b6af`.
- The latest available archived private result, #107954, timed 23/29 and reported partial SOL 0.381394. The archived public submission file represents #106591 and #106606, which each timed 27/29 on B200. The preserved history has no confirmed full private B200 pass for operator 006.
- On the live B200 v1.1 board, Golden Bridge's kernel result #77728 (collection #77722) led with SOL 0.657358 and 17.692 µs, followed by QiMeng-KernelAgent #108204 at 0.651972 and 18.232 µs. The newest ranked entry in the snapshot was Weiyan Creatify #111707 at 0.564697 and 21.593 µs. The SOL bound was 8.402 µs. [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/215/B200)
- The native card has all 29 ordered workload UUIDs and per-workload B200 timing anchors. The independent NVIDIA dataset download matched the shared workload data exactly. The card uses `run(A, B, C)` with FP16 inputs and a preallocated FP16 output, fixed `N=2048` and `K=4096`, and `M` from 1 to 16294. Its tolerance is `|error| ≤ 0.01 + 0.01 × |reference|` for at least 99% of elements, with finite-output and all-zero sanity gates, across ten seeded rounds. It preserves cold-L2, fresh-address CUPTI timing and integrity checks. [NVIDIA kernel definition](https://research.nvidia.com/benchmarks/sol-execbench/kernel/215)
- The shared dispatcher must use observed capacity. NVIDIA documents five simultaneous standalone submissions, progressive reveal delays after five submissions in a UTC day, at most two submissions per collection per UTC day, and a six-hour collection reveal. [NVIDIA submission guide](https://research.nvidia.com/benchmarks/sol-execbench/blog/submission-guide)

## Checks and results

The focused GPU-free policy, task, campaign, and agent suite reported **213 passed, 6 skipped**. Forge accepted all 29 workloads and both agent definitions. The repository's generic SM100 check found no static violation and left ten Triton findings unresolved. The accompanying compile probe captured FP16 dispatch signatures from the warm start and compiled all nine selected configurations for SM100 with Triton 3.6.0, including a strided fallback input. The large TMA configuration used 204,900 shared bytes and 512 tensor-memory columns. The largest compiled shared allocation was 229,508 bytes. The same nine configurations compiled with fbtriton 3.7.1 (runtime 3.7.0+fb.beta). Its largest shared allocation was 229,652 bytes and the large TMA configuration used 205,044 bytes and 512 tensor-memory columns. The probe exercised compiler lowering, configuration dispatch, and descriptor construction using metadata-only tensors. GPU correctness, runtime memory checks, and timing are still pending.

Two direct SSH attempts to the designated B200 from WSL timed out on port 22 with exit 255. The coordinator process had no official evaluation token. The run is staged for SSH delivery with the shared GPU 0 lock, keyed by the common remote work directory. The official submission source is unchanged.

To repeat the focused suite and compiler probe from the clone, using the shared public benchmark dataset:

```bash
uv run --no-project --with pytest -- python -m pytest -q \
  tests/test_agentbackends.py tests/test_agent_policy.py tests/test_agentctx.py \
  tests/test_board_policy.py tests/test_campaign_pack.py tests/test_campaign_plan.py \
  tests/test_campaign_targets.py tests/test_task.py tests/test_task_suite.py \
  tests/test_warmstart_policy.py

archive=flashinfer-bench/rsi-preservation/operators/006
record="$archive/runs/sol-fb-006_261205-214309-05cd"
# Repeat with --with fbtriton==3.7.1 for the evaluator-compatible compiler.
uv run --python 3.12 --no-project --with triton==3.6.0 -- python \
  "$record/compile_launches.py" "$archive/current/kernel.py" \
  ../.campaign/dataset/FlashInfer-Bench/006_gemm_n2048_k4096/workload.jsonl
```

## Reference handoff

The next staged native run is `sol-fb-006_261205-215233-d5a9`. Its snapshot SHA-256 is `657e24bfadae17b31523217a55ae840cfd6c49a25c3a76cf500802e01a4f6f2a` and its framework commit is `0aa801ee6d7e7a3e373c50549faf81bb7bc2f8b3`. This snapshot carries Forge's generated prior manifest and the [exact-source evidence and open reference index](CAMPAIGN.md). I verified that it retains the byte-identical warm start, destination-passing entry, and all 29 workloads. The B200 connection still timed out before launch.
