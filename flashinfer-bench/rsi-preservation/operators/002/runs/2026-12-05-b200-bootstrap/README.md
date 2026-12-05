# Operator 002 B200 bootstrap · 2026-12-05

Native RSI run `sol-operator-002_261205-214323-cc66` was created from the preserved kernel and the official SOL-ExecBench FlashInfer-Bench dataset. The task uses gpt-6.2-sol at medium effort in both roles. Each role passed a separate launcher smoke test. Those tests supplied a fixed reply prompt and produced no optimization guidance or student decisions. The full loop is waiting for B200 SSH access.

## Official evidence

- The preserved seed has SHA-256 `c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837`. It matches [submission.py](../../../../../002_fused_add_rmsnorm_h4096/submission.py) and official B200 result #106240, which was correct with 14/14 timed and SOL 0.840895. The main scoreboard also records full pass #107423 at 0.798396 for a different artifact.
- The latest archived trial #107844 timed 13/14 at 0.732161. Its batch-170 workload returned `RUNTIME_ERROR`. The highest-scoring incomplete trial #107464 timed 13/14 at 0.739104 with `RUNTIME_ERROR` at batch 7. Both exported errors have empty detail. Other recent incomplete trials missed batch 79 or 11,832. These are replay targets and do not establish a common cause.
- The public B200 v1.1 leader on December 5 was #108191 at 0.907405. It was 0.066510 above the best archived full pass. Account-specific submissions beyond the archive require the campaign's official credentials. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/211/B200)
- In dataset order, the 14 frozen batch sizes are 7, 1, 34, 170, 14,418, 11,832, 64, 16, 10,827, 8,804, 63, 79, 14,509, 15. Every case has BF16 inputs and one BF16 output, H=4096, FP32 residual addition and normalization, and epsilon 1e-5. The destination-passing entry point is `run(hidden_states, residual, weight, output)`. It writes only `output`.
- The frozen judge checks each workload over 10 input rounds, uses 0.01 absolute and relative tolerance with at least 99% matched elements, and checks output shape, dtype, finite values and zero-output sanity. Timing uses the v1.1 cold-L2 protocol and the board's workload baselines. [Official dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [NVIDIA submission guide](https://research.nvidia.com/benchmarks/sol-execbench/blog/submission-guide)

## Restore the task

Run from the repository root with the shared read-only campaign dataset and kernel record available. Both were cross-checked against the independently retrieved official dataset row and NVIDIA kernel API.

```bash
run_record=flashinfer-bench/rsi-preservation/operators/002/runs/2026-12-05-b200-bootstrap
operator=flashinfer-bench/rsi-preservation/operators/002
PYTHONPATH=src python3 -m rsi_kernel_tune init sol-operator-002 \
  --leaderboard sol-execbench --dataset /home/zcz/solBench/.campaign/dataset \
  --definition FlashInfer-Bench/002_fused_add_rmsnorm_h4096 --workload 0-13 \
  --sol-board /home/zcz/solBench/.campaign/public/211-kernel.json \
  --language triton --init-kernel "$operator/current/kernel.py" \
  --prior "$operator/current/prior/baseline-b200.json" \
  --prior "$run_record/B200_EVIDENCE.json"
cp "$run_record/task.toml" tasks/sol-operator-002/task.toml
```

The two evidence inputs are the shared warmstart prior. The coordinator retains the older teacher artifacts outside the new student workspace. The native launcher assigns the teacher-only paths and renders the student prompt. Once the B200 route is verified, use SSH delivery on GPU 0 and the shared remote work directory so the framework takes the common remote lock. Set the route in the local environment before `forge run`.

Direct SSH returned a port-22 connection timeout. Official evaluation requires the campaign dispatcher and its account capacity checks. The published standalone policy permits five concurrent submissions and stages reveal delays after the first five of each UTC day. No new candidate was run, submitted, or promoted.

## GPU-free checks

The repository upload validator accepted the preserved seed. The generic target check compiled its inline CUDA for SM100a and could not infer the fallback's pointer types. [compile_seed.py](compile_seed.py) reproduced the native NVRTC compilation using the actual `sm_100` and C++17 flags, then compiled the fallback with BF16 pointers and three concrete stride layouts. [seed-sm100.json](seed-sm100.json) records the cubins and source digest.

To repeat the source-only compilation with the CUDA toolkit, Python 3.12 and uv installed, run the following.

```bash
run_record=flashinfer-bench/rsi-preservation/operators/002/runs/2026-12-05-b200-bootstrap
PATH=/usr/local/cuda/bin:$PATH \
LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
uv run --no-project --python 3.12 --index https://download.pytorch.org/whl/cpu \
  --with torch --with cuda-python --with triton==3.9.0 \
  python "$run_record/compile_seed.py" \
  flashinfer-bench/rsi-preservation/operators/002/current/kernel.py
```

These checks establish source syntax, submission shape and toolchain compilation. Runtime correctness and performance require the GPU.
