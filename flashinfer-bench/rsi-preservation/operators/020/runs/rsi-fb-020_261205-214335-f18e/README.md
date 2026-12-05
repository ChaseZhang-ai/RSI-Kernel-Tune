# Operator 020 B200 preflight

The native RSI run targets NVIDIA SOL-ExecBench v1.1 kernel 229. It uses the frozen destination-passing interface, all 19 official workloads, and the benchmark clock and correctness protocol. The restored card uses all 19 official routing trace files. The two Codex roles are configured independently with `gpt-6.2-sol` at medium effort. The framework revision is `bef6779a571ac1d7210a86d2d32e6d9999e8a068`.

## B200 results

| Submission | SOL | Timed workloads | Evidence |
| --- | ---: | ---: | --- |
| 103278 | 0.991855 | 19/19 | Public rank 1 on December 5, 2026, at 0.152767 ms |
| 106686 | 0.932883 | 19/19 | Exact warm start, SHA-256 `74989d7b871da2f56140eefa81153d42f9c1f3ee01f9316dfca995ebcc244231` |
| 107613 | 0.931619 | 19/19 | Archived full result |
| 107841 | 0.883864 | 18/19 | Archived partial result. Runtime error on `b8f4f012-a32e-4356-b4e1-7665b3d598af` |

The public page gives the SOL bound as `1.000000` at `0.110279 ms`. The leader's score is `0.991855`. [NVIDIA B200 board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/229/B200)

The seven-token workload in submission 107841 has local expert offset 192 and routing factor 2.5. The source diff lowers the down-projection pipeline depth from three to two for lengths of at least 2048. The seven-token workload uses the same sparse configuration under both binaries. The archived error has no diagnostic text. Retain 106686 and replay both exact sources through the same B200 card before attributing a cause.

## Frozen card and offline checks

The official definition uses 256 experts, 32 local experts, a 7168-wide hidden state, a 2048-wide intermediate state, and 128-element FP8 scale blocks. The judge checks the BF16 output shape, dtype and finiteness, uses seed 200 across ten rounds, and requires at least 99% of output elements within `0.01 + 0.01 * abs(reference)` for each workload and round. Timed jobs require the board's 1500 MHz SM and 3996 MHz memory clocks and use the cold-L2 CUPTI kernel span.

The upload validator accepted the seed and integrity lint returned a single informational environment-read finding. The generic `forge target compile-check` encountered unresolved placeholder Triton signatures. `compile_sm100.py` captures the launches from the host `run` with meta tensors, then compiles the pointer types and constants for SM100 with assumed 16-byte pointer alignment. It compiled 24 distinct launch specializations covering all 19 workloads with Triton 3.6.0. The archived partial candidate 107841 compiled 25 specializations with Triton 3.6.0. Its seven launches for the failed workload gave the same compiler summaries as the seed. These checks give compiler results only.

The CPU routing summary applies the public Torch selection rules to the public logits and bias. It records local occupancy and cutoff ties, which can differ across tie-breaking implementations. At T=7 the trace has 7 local routes over 7 active experts. At T=14107 it has 16,064 local routes over 32 experts. The summary measures neither the Triton implementation nor the projections.

The source dataset used `data/FlashInfer-Bench.parquet` with SHA-256 `89d1feacf02b6f8c07ec8d67a9dbb2c531652251095a7f762f2bc296f6a1fe74`. The trace blobs came from FlashInfer Trace. [SOL-ExecBench dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench) · [FlashInfer Trace dataset](https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace)

Run the target check against the `eval/leaderboard/problem.json` produced by `forge init --leaderboard sol-execbench --workload 0-18`, using the seed from `../../current/kernel.py`.

## Independent preflight candidate

An independent session using the shipped RSI Codex backend proposed bounding the down-projection grid for T>80. The handoff contains the invariants, falsification tests and full-coverage acceptance criterion. [Teacher guidance](teacher-guidance.md)

The student implemented the decision in a separate Codex session. For T>80, eight CTAs per effective SM stride over each active row tile and its 56 column tiles. The per-tile math and DPS signature match the seed. The candidate passed upload validation and integrity lint returned an informational environment-read finding. All 24 SM100 launch specializations compiled with Triton 3.6.0. Its persistent down projection uses 57,608 bytes of compiler-reported shared memory. A CPU enumeration also verified exact-once coverage in 16 cases. The candidate is held for B200 verification. [Candidate](candidate.py) · [Student decision](student-decision.md) · [Compilation record](candidate-sm100.json)

Archived submission 107613 used a device-strided grid for both projections, four CTAs per effective SM, and only at T≥2048. It passed all 19 workloads and scored 0.931619, below the seed's 0.932883. The new candidate tests the down projection alone at eight CTAs per effective SM and includes T=901. The archived aggregate leaves the individual effects unresolved. Use 106686 as the paired baseline and 107613 as a scheduling control. [Archived 107613 source](../../submissions/e3cb7dd1b59b133b10e3b8267b66bf4ce0ceb2a4fe79b8a4c61b3d744cc0f68a/submission.py)

The collection source uses the MIT-licensed AKO4X indirect routing and block-scale promotion reference. The GB300 evidence compares native FP8 sparse dispatch and compact long-workload FP16 lowering under the same FP8 weight and FP32 scale ABI. Use this history to choose mechanisms and B200 comparisons. [Collection source](../../checkout/020_moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048/submission.py) · [AKO4X provenance](../../../../../../kernel_library/kernels/ako4x-moe-fp8-block-scale-fused_routing_v2/meta.json) · [GB300 report](../../../../../../reports/flashinfer-bench-results/020_moe_fp8_block_scale_ds_routing_topk8_ng8_kg4_e32_h7168_i2048/README.md)

The focused repository suite passed 297 cases with the duplicate-archive-member warning from its rejection test. The broader suite was stopped after an existing calibration fixture failed on the GPU-free host. `test_the_driver_collects_a_probe_and_reports_the_ones_that_fail` reproduced in isolation because calibration requires a GPU name.

```bash
OMP_NUM_THREADS=2 pytest -q tests/test_agentbackends.py tests/test_agent_policy.py \
  tests/test_board_validate.py tests/test_board_policy.py tests/test_leaderboard.py \
  tests/test_leaderboard_runtime.py tests/test_target_compile_check.py \
  tests/test_warmstart_init.py tests/test_job_lock.py tests/test_integrity_lint.py
```

## GPU and official evaluation

The initial direct SSH route timed out. After the shared B200 route was verified, native run `rsi-fb-020_261205-214335-f18e` resumed through the shared `flock` queue and reached the remote NCU smoke. Job `1796479073` confirmed NVIDIA B200 at the required 1500/3996 MHz clocks, PyTorch 2.9.0+cu130, and an available CUPTI Python import. The smoke exited with `python3: can't open file 'eval/ncu_probe.py': [Errno 2] No such file or directory`. The generated card had omitted the repository's NCU smoke file, so the active run continued with the timing-only fallback. The operator-local task now includes the unchanged repository smoke file for the next launch.

The candidate also compiled all 24 launch specializations offline for SM100 with Triton 3.5.0, the version on the development B200. [Triton 3.5 compiler record](candidate-sm100-triton-3.5.json)

The full-workload candidate check was queued separately as `benchx_261205-215825-13cf` with the same remote lock. Its cold-start job `1796479106` failed while loading the trace input. `safetensors.torch` imports `packaging.version` and raised `ModuleNotFoundError: No module named 'packaging'`. A read-only import check with the same remote environment reproduced it with safetensors 0.7.0. NumPy, PyTorch, Triton, and CUPTI were present. The shared environment was left for the coordinator to repair. The dispatcher credentials were pending at this checkpoint.

The full-card evaluation job `1796479376` and the native runner’s NCU job `1796479317` encountered the same missing import before producing a candidate verdict. The resumed run skipped initial distillation because the interrupted launch had marked it started. A fresh native run, `rsi-fb-020_261205-220831-b367`, was snapshotted with the restored NCU probe and the same board protocol to restore teacher-first ordering.

Fresh-run smoke `1796479841` passed. It read B200 clocks at 1500/3996 MHz and returned three `gpu__time_active.sum` rows from the shipped test kernels. The resumed run also produced a teacher recovery milestone with the correctness-first phase and explicitly unmeasured projection counters. [Native teacher milestone](native-milestone.md)

The coordinator restored the matching Python 3.12 headers and installed `packaging` 26.4. A read-only import check then passed with `safetensors.torch` in the shared venv. Candidate retry `benchx_261205-221745-9865` had already queued its cold-start job `1796480266` with an isolated copy of the same packaging version inside the job tree. The clock script, problem file, judge, and timing helper compare byte-for-byte with the original card. The supervisor returned exit 3 to drain these in-flight jobs before another iteration.

After the queue advanced, locked job `1796480076` passed the shared Triton/PyTorch environment probe. The old native recovery run passed seed launch smoke `1796480231` without a numerical comparison. I checkpointed that driver at workspace commit `2732269` to keep the fresh teacher-first run as the only live native driver. The separate candidate cold-start probe `1796480266` completed in **3.353 s** on the locked B200. The full benchmark coordinator resumed after the supervisor gate opened.

The fresh teacher-first run passed locked profiling preflight `1796482126`. Shared queue time consumed its one-hour budget before any student iteration completed. The next native snapshot gets a three-hour wall-clock budget and retains the same two meta-round limit, workload judge, and timing contract.

The full-card retry job `1796482309` acquired the locked B200 after most of its 1980-second runner allowance had passed. Workloads `wl0` through `wl14` reported `PASSED`, and 14 workloads printed CUPTI kernel spans. The runner deadline interrupted the remaining workloads before it emitted the card verdict. The result is partial development evidence. The next attempt reuses the standard card and exact candidate with a job-local 3600-second allowance for the shared queue. [Partial B200 evidence](candidate-b200-partial.json)

Standard full-card retry `1796484428` passed **19/19 workloads** on the shared B200 at 1500/3996 MHz. All 19 were timed with the card’s CUPTI kernel-span timer. Device geomean was **0.4439 ms**, with development-card mean SOL **0.9320**. A matched seed comparison is pending. [Full B200 evidence](candidate-b200-full.json)

The matched seed was the exact source behind submission 106686. Locked job `1796485079` passed and timed all 19 workloads at **0.4452 ms** geomean and **0.9317** development SOL. The candidate reduced geomean latency by **0.29%** in this comparison. Latencies fell **2.42%** and **3.11%** at T=14107 and T=11948 respectively, while T=901 remained at **0.9086 ms** in both runs. Each source has one matched reading. The round retains the seed pending repeated B200 evidence. The card’s optional fresh-input recheck was skipped and its auxiliary timer comparison was unavailable. [Per-workload comparison](b200-seed-comparison.json)

The current native run `rsi-fb-020_261205-232258-6a6a` uses the validated teacher milestone above. The generated leaderboard card has no source-oracle field for initial distillation, so the earlier native teacher artifact was installed before the first student decision.

Paired confirmation `1796485763` ran seed, candidate, candidate, seed under one B200 GPU lock. All four evaluations passed and timed 19/19 workloads. Both seed geomeans were **0.4451 ms** and both candidate geomeans were **0.4437 ms**, a **0.31%** reduction. Over the two readings per source, median latency fell **2.45%** at T=14107 and **3.15%** at T=11948. The candidate is selected as the next local development warm start. Official evaluation and native acceptance of the exact candidate remain pending. [Alternating confirmation](b200-abba-confirmation.json)
