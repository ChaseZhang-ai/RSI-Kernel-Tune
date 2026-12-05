# Operator 014 B200 bootstrap

Native run ID `sol-operator-014_261205-214346-0fd1`, created on 2026-12-05 with framework commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. The frozen card uses the official SOL-ExecBench FlashInfer subset, kernel 223, and workloads 0–29 in board order. The task config sets the development and graded targets to SM100. Both agent roles use the shipped Codex backend with `gpt-6.2-sol` at medium effort. The backend startup check succeeded.

The warm start is [current/kernel.py](../../current/kernel.py), SHA-256 `be12ddde25ccabb249f8d2a118c24d0458d4201d071f16ba0e2029a97ec576f2`, byte-identical to the archived export for official evaluation 107612. That evaluation reported 0.934669 with 29/30 timed. Workload 22 (`80999dca-1e0e-419d-bc3e-57f1ad13515a`) returned `RUNTIME_ERROR`. The source-matched archived feedback contains no detail for that error. Its public input blob has eight requests, with Q lengths `[1, 1141, 1105, 1119, 1087, 2164, 1606, 1920]` and KV lengths `[2, 8, 8, 8, 8, 1, 1, 1]`. Together they have 36 query rows with visible keys and 10,107 rows requiring zero output and negative-infinite LSE.

The public B200 v1.1 ranking lists 62742 first with 0.991061 and 30/30 workloads. The archived reported leader 108570 (0.996693) is marked disqualified on the live API. The latest listed submission at the time of bootstrap was 112103 (0.981075, correct, 30/30). Public submission metadata did not expose its workload details or establish a matching source for a warm start. [B200 ranking](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/223/B200?evaluation_stack_version=v1.1) · [B200 submission list](https://research.nvidia.com/benchmarks/sol-execbench/api/submissions?kernel_id=223&gpu_type=B200&limit=30)

## Frozen checks

- Contract is a single Python submission with positional `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` and destination-passing writes. Output is BF16, LSE is base-2 FP32. All 30 official trace files were loaded and checked for integer tensor dtypes and sizes, monotonic indptr, and in-bounds page IDs. The public board record supplied all 30 aligned timing rows.
- The card uses ten input rounds from seed 200 and the suite defaults of 0.01 absolute tolerance, 0.01 relative tolerance, and a 0.99 required match ratio. The dataset enables matching negative-infinity values on all 30 workloads. The frozen platform clocks are SM 1500 MHz and memory 3996 MHz, with cold-L2 single-call CUPTI timing. [Dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [Kernel definition](https://research.nvidia.com/benchmarks/sol-execbench/api/kernels/223)
- The seed passed the board's local single-file submission validator. The generic target checker reported zero static blocking rules and left the Triton builds indeterminate because it had to infer argument types and compile-time constants. The supplied replay compiles the seed's dispatch-selected Triton configurations with the task's pointer dtypes and launch options. Triton 3.6.0 produced 25 SM100 cubins across all 30 workload dispatches (5 short-single, 18 sparse, 1 dense, 1 one-query specialization). Every PTX target was `sm_100a`. The dense specialization had the highest shared-memory requirement at 65,544 bytes per CTA. A second replay using Python 3.12 and the official image's pinned fbtriton 3.7.1 distribution also compiled all 25 specializations. The wheel reports Triton 3.7.0+fb.beta and used 65,560 shared bytes per CTA in the dense case. Runtime, numerical correctness, and latency on B200 are pending. [Official image build](https://github.com/NVIDIA/SOL-ExecBench/blob/a9fa0804c793d438e70850c33fe34426e66d53dd/docker/Dockerfile)

- The focused agent backend, role policy, agent context, Triton mode, package validation, target rules, and integrity export test suites passed all 199 tests. The generated evaluation and timing files match the framework templates byte for byte.

## Recreate the card

Use the official SOL dataset in the unpacked `<subset>/<problem>/` layout, its linked FlashInfer trace blobs, and an unwrapped JSON record from the kernel definition endpoint above. Set `DATASET` and `BOARD_RECORD` to their local paths. The generated task is ignored by Git.

```bash
op=014_gqa_paged_prefill_causal_h32_kv4_d128_ps1
archive=flashinfer-bench/rsi-preservation/operators/014
round="$archive/runs/sol-operator-014_261205-214346-0fd1"
forge init sol-operator-014 --leaderboard sol-execbench \
  --dataset "$DATASET" --definition "FlashInfer-Bench/$op" \
  --sol-board "$BOARD_RECORD" --workload 0-29 --language triton \
  --init-kernel "$archive/current/kernel.py"
cp "$round/task.toml" tasks/sol-operator-014/task.toml
uv run --no-project --python 3.12 --with fbtriton==3.7.1 \
  python "$round/compile_seed.py" "$archive/current/kernel.py" \
  "$DATASET/FlashInfer-Bench/$op/workload.jsonl"
```

Native execution awaits reachable SSH delivery to the shared B200. Official evaluation awaits the campaign dispatcher and credentials. Direct SSH to the designated private host failed twice with a TCP port 22 timeout. The native run is in the created state. Teacher and student turns, candidate validation, and a new official submission are pending.
