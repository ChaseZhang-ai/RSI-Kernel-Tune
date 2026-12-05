# Operator 002 B200 bootstrap · 2026-12-05

Native RSI run `sol-operator-002_261205-214323-cc66` was created from the preserved kernel and the official SOL-ExecBench FlashInfer-Bench dataset. The task uses gpt-6.2-sol at medium effort in both roles. Each role passed a separate launcher smoke test. Those tests supplied a fixed reply prompt and produced no optimization guidance or student decisions. The independent teacher then authored the [opening milestone](milestone.md). The full loop is waiting for B200 SSH access.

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

The two evidence inputs are the shared warmstart prior. The coordinator retains the older teacher artifacts outside the new student workspace. The native launcher assigns the teacher-only paths and renders the student prompt. Once the B200 route is verified, use SSH delivery on GPU 0 and the shared remote work directory so the framework takes the common remote lock. Set the route in the local environment before launching the run.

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

The repository's board validation, policy, agent-backend, agent-context, compile-check, campaign-plan, leaderboard-runtime and role-exposure suites finished with 161 passed and 4 skipped using Python 3.12, CPU PyTorch, NumPy, safetensors and the CUDA 13.3 toolkit.

The two incomplete B200 trials' aligned paths also compiled offline using Triton 3.9.0 with `ASTSource` and `GPUTarget("cuda", 100, 32)`. The four pointer arguments were `*bf16`, with `tt.divisibility` set to the path's alignment below. Both used one pipeline stage.

| Official trial | Batch | JIT entry | Compile-time arguments | Runtime scalar | Alignment | Warps | Cubin bytes |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| #107844 | 170 | `_dense_rows` | `width=4096, rows=1` | `batch: i32` | 16 | 4 | 32,936 |
| #107464 | 7 | `quartile_rows` | `BLOCK=4096, PARTS=4` | None | 32 | 8 | 24,256 |

The exact hashed sources are in [#107844](../../submissions/7513e8bf7b8ec5d5e42bd9da5c1214b60faac1523297a96ac6d8710d9cfa0e07/submission.py) and [#107464](../../submissions/d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc/submission.py). Compiling them with this toolkit leaves the official runtime failure stage unresolved.

## Reference provenance

- The checked-in [operator measurements](../../../../../../reports/flashinfer-bench-results/002_fused_add_rmsnorm_h4096/README.md) document a 14/14 GB300 run and the vector-width and row-grouping sweeps. The small-batch sliced layout and large-batch single-row layout were selected with those GB300 measurements. Their ranking on the development B200 remains to be measured.
- The [Apache-2.0 direct Triton RMSNorm reference](../../../../../../kernel_library/kernels/sol-example-triton-rmsnorm/meta.json) is the pre-residual comparison in the local kernel library. The [SM100 BF16 register-liveness note](../../../../../../hw_kb/cuda/sm100/rmem_bf16_widen_transient.md) describes a mechanism that can be checked using per-kernel register and spill metadata. Its tested timing spread does not establish a speedup for this operator.
- The preserved seed attributes output slicing and grouped CTAs to the public CompoundingKernel artifact. Current architecture limits were checked against NVIDIA's guide. No new external code was added. [CompoundingKernel operator archive](https://huggingface.co/spaces/QianQu/CompoundingKernel-Explorer/tree/902d2bb9bf575e602877eee80227070e0cd2e325/kernels/FlashInfer/002_fused_add_rmsnorm_h4096) · [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/)

## Teacher handoff

The shipped Codex backend ran a separate gpt-6.2-sol medium teacher turn and returned without a reported refusal or fallback. Its milestone passes both ordinary and authoring-mode validation. The teacher asks the student to remeasure the exact full-pass control on all 14 workloads and isolate the seed's runtime stages at batches 170 and 7. If fresh B200 data shows register pressure on the large-row path, the teacher proposes measuring the effect of a later weight load against the control.

The native dry run validated the staged milestone, source and device window, declared B200 scoring baseline, separate agent commands, and existing phase-product admission. The teacher milestone is the only reused phase product supplied at launch. The student decision and current hardware results are pending. Commit `81af9a8` carries the original bootstrap record.

For the staged first launch, pass the existing teacher milestone through the native driver's explicit resume path. This admits the milestone without importing a prior trajectory. Run this from the repository root with the verified SSH route configured in the local environment and the repository's Triton dependencies installed.

```bash
PYTHONPATH=src python - <<'PYTHON'
from rsi_kernel_tune import launch, runs

run = runs.open_run(".artifacts/sol-operator-002_261205-214323-cc66")
raise SystemExit(launch.drive(run, launch.load_machine(), resuming=True))
PYTHON
```

Further restarts of a started run use the usual `forge run <run-dir>` command.
