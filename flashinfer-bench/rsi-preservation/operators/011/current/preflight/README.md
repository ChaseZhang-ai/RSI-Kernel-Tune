# Operator 011 preflight, December 5, 2026

SOL-ExecBench kernel 220 uses destination-passing `run(A, B, C)` for FP16
`C[M, 28672] = A[M, 4096] @ B[28672, 4096].T`. The current kernel is
byte-identical to the complete B200 submission **107615** (0.405368 SOL,
43/43 workloads, native RSI commit `5b519a955a5ea35653f4eadd8f7c2b3e499b1b49`).
The latest archived private run, **107868**, scored 0.391982 with 43/43
workloads. The strongest archived incomplete run, **107479**, returned a
runtime error at M=64. The official ranked leader, **76745**, scored 0.699016.
The board also lists its analytical SOL reference at 1.0.
[B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/220/B200?evaluation_stack_version=v1.1)
· [Sanitized evidence and source hashes](B200_CAMPAIGN.json)

The 43 dataset rows have distinct UUIDs and random FP16 inputs for both
operands. Their M values match the official kernel API in order, with
K=4096 and N=28672. The frozen evaluator uses 0.01 absolute and relative
tolerances, a 0.99 required matched ratio, and finite outputs. Official timing
uses 10 warmups and 50 cold-L2 CUPTI spans with shifted input and output
addresses. [Kernel 220 definition](https://research.nvidia.com/benchmarks/sol-execbench/api/kernels/220)
· [Official workloads](https://huggingface.co/datasets/nvidia/SOL-ExecBench)

The repository's preflight suites passed (217 leaderboard, validation, agent,
locking and warmstart checks, plus 159 in a second overlapping run that
included the target compile suite, with four environment-dependent skips).
The single-file upload validator accepted the exact seed. The repository's
generic target check left Triton results unresolved, so the accompanying
compile replay exercised the seed's actual host dispatch with the official
shape list. Triton 3.6.0 generated SM100 cubins for all 43 dispatches. The
maximum reported shared-memory allocation was 213,124 bytes per CTA and the
maximum tensor-memory allocation was 512 columns. This is compile-only
evidence from the local compiler. The frozen B200 runtime judge and the board's
fbtriton stack remain the correctness and scoring gates.
[Compile replay](compile-seed.py) · [Compile results](compile-seed.json)

## Recreate the native run

Run from the operator's numbered clone, with the shared dataset and board
snapshot mounted read-only. This restores the known full-coverage seed and
makes the campaign feedback available to both roles through the existing
warmstart policy. The native run retains its separate teacher and student
workspaces, with gpt-6.2-sol at medium effort for both roles.

```bash
archive=flashinfer-bench/rsi-preservation/operators/011/current
campaign=/home/zcz/solBench/.campaign
export PYTHONPATH=src
python -m rsi_kernel_tune init sol-operator-011 \
  --leaderboard sol-execbench --dataset "$campaign/dataset" \
  --definition FlashInfer-Bench/011_gemm_n28672_k4096 --workload 0-42 \
  --sol-board "$campaign/public/220-kernel.json" \
  --init-kernel "$archive/kernel.py" --prior "$archive/prior/submission.py"
cp "$archive/task.toml" tasks/sol-operator-011/task.toml
cp "$archive/preflight/B200_CAMPAIGN.json" tasks/sol-operator-011/leaderboard/card/prior/
python -m rsi_kernel_tune prior build tasks/sol-operator-011

env -u FK_TARGET_SMS uv run --no-project --with triton==3.6.0 --with numpy \
  python "$archive/preflight/compile-seed.py" "$archive/kernel.py" \
  "$campaign/dataset/FlashInfer-Bench/011_gemm_n28672_k4096/workload.jsonl"
```

Direct WSL SSH to the development B200 returned connection timeout (exit 255).
The staged run awaits the verified SSH route. The shared native GPU lock is
keyed on `REMOTE_WORKDIR=/home/solbench/solbench-rsi` and `FK_GPU=0`.
The official dispatcher and authenticated quota check are also pending.
This preflight produced zero teacher turns, student decisions, new B200 runs,
and new official evaluation IDs.

## Nebius startup

The verified Nebius SSH alias reaches an NVIDIA B200 with compute capability
10.0. The first Forge job acquired the shared GPU lock and read back the
requested 1500 MHz SM and 3996 MHz memory clocks. It failed in the NCU
availability check because the leaderboard generator had omitted
`eval/ncu_probe.py`. The generator now packages the existing probe with all
new leaderboard cards. This file only checks access to NCU counters.
The frozen correctness evaluator and timing implementation are unchanged.

The compile replay also completed for all 43 dispatches using Triton 3.5.0,
the development host's Triton release.
[SM100 compile results with Triton 3.5.0](compile-seed-3.5.json)
