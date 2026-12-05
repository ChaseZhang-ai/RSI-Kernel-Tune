# Operator 019 RSI bootstrap, 2026-12-05

FlashInfer-Bench `019_mla_paged_prefill_causal_h16_ckv512_kpe64_ps1` is SOL-ExecBench kernel 228. The warmstart is the exact source from official B200 v1.1 submission 107558, which timed all 38 workloads at 0.970082 SOL and 48.527 µs. Its SHA-256 is `c18c0fe162bb24f1da478c2b351a623b9fe3983f6514824e119b34804eeed0c0`. The archived RSI producer commit is `667560c4ce311035b8c4fe424d5be36fc0546b83`. The public leader on December 5 was 103897 at 0.992937 SOL and 15.986 µs. The operator branch starts from `bef6779a571ac1d7210a86d2d32e6d9999e8a068`. [Shared role evidence](agent-evidence.md) · [Public B200 board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/228/B200)

The card consumes the exact public FlashInfer-Bench Parquet workload definitions (SHA-256 `89d1feacf02b6f8c07ec8d67a9dbb2c531652251095a7f762f2bc296f6a1fe74`) and all 38 FlashInfer trace 1.0 safetensors metadata blobs. The native card matched every workload to its official B200 baseline and SOL latency in order. The card has eight positional inputs and two preallocated outputs, BF16 attention and FP32 base-2 log-sum-exp. It checks both outputs over ten rounds with `atol=rtol=0.01`, a required matched ratio of 0.99 and matching negative infinity allowed. The timing gate uses ten warmups and fifty cold-L2 CUPTI samples with shifted addresses. The repository's signature and board file validators passed on the exact seed. [Official Parquet](https://huggingface.co/datasets/nvidia/SOL-ExecBench/resolve/main/data/FlashInfer-Bench.parquet) · [FlashInfer trace 1.0](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace/tree/1.0)

## Recreate the native task

Run from the operator clone with the shared campaign dataset and public board cache available. `forge` denotes the repository CLI (`PYTHONPATH=src python3 -m rsi_kernel_tune` also works). The snapshot uses an unsealed board card and the verified local candidate as its warmstart. The role context below contains public board data and sanitized aggregate findings. Teacher-only artifacts stay in the native run's teacher context.

```sh
op=flashinfer-bench/rsi-preservation/operators/019
archive="$op/runs/2026-12-05-bootstrap"
shared=/home/zcz/solBench/.campaign
forge init rsi-fb-019 --leaderboard sol-execbench \
  --dataset "$shared/dataset" \
  --definition FlashInfer-Bench/019_mla_paged_prefill_causal_h16_ckv512_kpe64_ps1 \
  --workload 0-37 --sol-board "$shared/public/228-kernel.json" \
  --init-kernel "$op/current/kernel.py" --language triton
mkdir -p .artifacts/operator-019/tasks
mv tasks/rsi-fb-019 .artifacts/operator-019/tasks/
task=.artifacts/operator-019/tasks/rsi-fb-019
cp "$op/current/task.toml" "$task/task.toml"
forge prior build "$task"
cat "$archive/agent-evidence.md" >> "$task/prior.md"
```

`forge new` creates an operator-specific run ID and snapshots the task. Both agent roles use `gpt-6.2-sol` with medium reasoning through the shipped Codex backend. The designated B200 development endpoint uses native SSH delivery, `FK_GPU=0` and `REMOTE_WORKDIR=/home/solbench/solbench-rsi`. The native lock is `/home/solbench/solbench-rsi/.gpu0.lock`. The official submission dispatcher reads the service's account policy and usage before uploading.

## GPU-free verification

The targeted repository suites passed 267 tests for the agent backend and policy, card generation, warmstart, job locking and board submission validation. The target compile-check suite passed 17 tests with Torch, Triton and CUDA 13.3's `nvcc` available. The local solution JSON exporter embedded the seed byte for byte as `kernel.py::run`. The board upload uses the validated single-file `submission.py`.

The SM100 replay executes the seed's host dispatch using lightweight stand-ins for the public tensor shapes and the B200 SM count. It compiles the resulting Triton specializations to cubins without allocating GPU tensors or executing GPU instructions. Use an environment with Torch and either `fbtriton==3.7.1` or upstream `triton==3.5.0` to reproduce the respective result.

```sh
python "$archive/check_sm100.py" "$op/current/kernel.py" \
  "$shared/dataset/FlashInfer-Bench/019_mla_paged_prefill_causal_h16_ckv512_kpe64_ps1/workload.jsonl"
```

The `fbtriton==3.7.1` wheel reported `triton.__version__ == 3.7.0+fb.beta` and produced all 26 cubins. The largest static shared-memory allocation was 221,736 bytes per CTA. Upstream Triton 3.5.0 produced 16 of 26 cubins. Each of its ten failures was a 64×64 two-stage `_prefill` specialization with a `ttng.wait_barrier` descriptor error. [fbtriton results](sm100-fbtriton-3.7.1.jsonl) · [Upstream Triton results](sm100-triton-3.5.0.jsonl)

## Round status

Direct SSH to the shared B200 timed out twice with exit 255. A verified route and the commander's official dispatcher are pending. The native run `rsi-fb-019_261205-215224-fb8d` is in the `created` state. The teacher milestone, student decision, runtime experiment and official evaluation for the first new round are pending. The archived score belongs to the seed. [Reference and provenance review](reference-review.md)
