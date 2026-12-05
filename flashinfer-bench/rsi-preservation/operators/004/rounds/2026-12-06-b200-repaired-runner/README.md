# Operator 004 after the evaluator hold

The supervisor reopened optimization and assigned `nebius-b200-8` GPU 4. Forge run `rsi-fb-004_261206-030205-b2e3` is a fresh snapshot with the unchanged exact warmstart and 25-workload card. It uses watchdog and profiler repair `487026c` and timer calibration `e4628a7`. The [previous run](../2026-12-06-b200-rsi/README.md) remains stopped with its evidence intact. The current task uses separate Codex teacher and student sessions at `gpt-6.2-sol` medium effort.

The live B200 v1.1 tenth-place entry remained submission `42406` at **0.712437 SOL** and 4.307 µs when rechecked after the hold. The prior best local reading is **0.6551 SOL** and 5.5 µs with 25 passing and timed workloads. A locally qualifying source must also pass the coordinator's exact-file evaluator replay before the dispatcher can score it. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

Forge job `1796497332` completed the standard Nsight Compute smoke on GPU 4. This confirms that the profiler runs under the repaired delivery. The smoke did not exercise the optional performance-monitoring sections that failed before the hold.

A local PyTorch 2.9 CPU run found that the integrity snapshot test still expected the earlier wording for an oversized CUDA-event window. The repaired timer still reported the expected `suspicious` verdict. The test now checks the calibrated diagnostic wording plus the existing verdict. Targeted validation passed 99 tests with one skip.

```bash
uv run --no-project --with pytest --with 'torch==2.9.0+cpu' \
  --index https://download.pytorch.org/whl/cpu -- python -m pytest -q \
  tests/test_direct_delivery.py tests/test_integrity_recheck.py \
  tests/test_integrity_snapshot.py tests/test_leaderboard_runtime.py
```

The earlier depth trials reduced shared allocation at the existing CTA counts and regressed the affected workloads. Triton's published Blackwell experiments identify tile assignment, partial-wave imbalance and software pipeline depth as interacting effects. The vendor guide lists the SM100 register and shared-memory caps needed to screen a candidate geometry. These are research references. Their example geomeans and resource assumptions are not operator 004 measurements. [Triton persistent kernel tutorial](https://triton-lang.org/main/getting-started/tutorials/gluon/persistence.html) · [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)

[Exact warmstart job `1796497754`](warmstart-1796497754.json) passed and timed **25/25** on GPU 4 at **5.5 µs** and **0.6548 local SOL**, compared with **5.5 µs** and **0.6551** before the repair on the same GPU. It used the original [warmstart source](../../current/kernel.py), the repaired card SHA-256 `e0dd03fce29e914396f9ff1342b8ff5928334e326ce224af55982b0242ded321`, 1500/3996 MHz clocks, and CUPTI spans. Fresh-input correctness and reference stability passed, global state was clean, and the advisory calibrated timer check reported `ok`. Its raw CUDA-event window was 7.1 µs, its calibrated window was 4.0 µs, and the matching CUPTI span was 2.9 µs. These advisory figures refer to the integrity probe, while the full-card device result uses CUPTI timings across all 25 workloads.

Reproduction from the initialized repaired Forge run, with the current supervisor gate open and GPU 4 active.

```bash
PYTHONPATH=src python3 -m rsi_kernel_tune.submit rsi-fb-004 submit \
  --base-dir .artifacts/rsi-fb-004_261206-030205-b2e3 \
  --branch campaign-baseline-rsi-fb-004-repaired --mode all
```

The independent teacher completed with exit 0 and a clean check. Forge accepted milestone v1 without violations, SHA-256 `1b9bc03524d536a8ba27a929b5f5a61bdd49a2118e6bce07fc38e5a3a4c0a64a`. It preserved the warmstart's short and middle paths and prioritized an isolated K-order trial on both large presets first. It calls for adjacent stage changes only when compiler resource checks and a GPU producer-lead probe justify them. Forge launched its separate student session. [Accepted M1 guidance](teacher-m1.md)

The student ran [the launch smoke](m0_launch_smoke.py) from workspace commit `6e4d2e3801d2d0c281253ce8b6a3fd9bc87ca85b` (probe SHA-256 `fc6ad56db0f1e2cec24276e81d87c5ffdb94d724bd312dce6e21e2419b1898ac`). GPU 4 job `1796498398` completed with `PROBE PASS max_diff=n/a`. It synchronized all 25 card launches, four offset medium-M inputs, and two ragged large-M calls using a reduced grid to exercise output-slot reuse. This code verifies completion and launchability. The exact warmstart job above provides the numeric and timing evidence.

The student's [M0 portability candidate](triton-short-middle-control.py) replaces the native GEMV and CTA-local split-K CUDA with Triton implementations and keeps rotated K, large tiles and pipeline depths. Workspace commit `973891a56996ac3d332f5353128b0a0bc5072472` and source SHA-256 `ecffc63c378dfaaa9f2a334e91228792af8dee990f949ef4ac29c8001df7f1cb` produced [GPU 4 job `1796498463`](triton-short-middle-1796498463.json). All 25 workloads passed and were timed. The candidate reached **5.9 µs and 0.6392 local SOL**, versus **5.5 µs and 0.6548** for the repaired-run warmstart. The medium workloads at M=172, 289, 492 and 952 slowed from 4.5, 5.3, 6.3 and 9.0 µs to 5.2, 7.1, 8.9 and 10.1 µs. The large medians were within 0.1 µs of the warmstart. Forge's first-green gate accepted the implementation as runnable. For campaign selection, the exact warmstart still leads. This trial leaves the K-order hypothesis unmeasured.

Three [post-repair profiler jobs](profiler-fallback-jobs.json) recovered usable stall ledgers on the M0 control. All three still encountered the installed Nsight Compute version's missing `PmSampling_WarpStates` section. The repaired fallback collected without that section. The M=16,294 job `1796498773` recorded 697 samples for `_staged` and 96.7% ledger coverage. The optional combined time-resolved timeline remains unavailable. These are profiler samples from the control, separate from the full-card CUPTI measurement.

The supervisor briefly reported the assigned GPU unavailable during the D0.5 teacher audit on December 6 around 03:30 China Standard Time. It showed zero live jobs. The controller and its teacher process were stopped at the existing M0 workspace commit. [The interrupted teacher text](teacher-m0-audit-checkpoint.md) was preserved with milestone SHA-256 `3df5da78729702c27e3a2e80edb21b32967b40938681552fdae60a442604cdbd`. Native milestone validation returned no violations. The interrupted turn had no completed meta decision or new GPU verdict. The supervisor subsequently reopened the gate, and strict host-key SSH confirmed B200 GPU 4, compute capability 10.0, and the shared environment file before resumption.

After resumption, the student's [first D0.7 probe](d07_staged_schedule_attempt1.py) at workspace commit `fdc466e4fd063b8c03d17c19e11355e0ae386a9f` (SHA-256 `f4128718314f97b98ecce893579c33503f37eeb8f49b4fb04136f8807d6cfd05`) measured three beats of issue lead at M=8828 and confirmed shared allocation and zero spills. The [GPU 4 probe job](d07-staged-schedule-1796499309.txt) stopped at the PTX matcher, which looked for `tcgen05.wait` in the drain. This is a probe verdict. The earlier exact warmstart and the student's M0 candidate still have complete independent numeric results.

The student fixed the PTX matcher by requiring labels to occupy a complete line and explicitly checking the drain's `tcgen05.wait::ld` and conversion opcodes. The [revised probe](d07_staged_schedule.py) is workspace commit `387de95f05e1a34672a67e6d5dc88f7ef51ab967`, SHA-256 `9afe811840f2c9f2fb75d979f57524f253b7df308c244e415582a224e82284a5`. [GPU 4 job `1796499665`](d07-staged-schedule-1796499665.txt) passed both presets and reported zero numeric difference. Instrumented launch grids of 138 and 128 and diagnostic grids of four reported three and five beats of lead respectively. The compiler showed zero spills, 196,852 and 196,884 bytes of shared memory, and PTX virtual control liveness below the comparison caps in all three roles. These are schedule diagnostics for the inherited rotating traversal. No timing for the ascending candidate was collected by this probe.

At 03:42 local time the GPU health gate closed again. This time strict SSH corroborated it with a port-22 connection timeout. Forge and its student session stopped with zero live jobs after the successful D0.7 probe. The local checkpoint preserves a comment-only student draft plus its patch. [Sanitized access evidence](gpu-access-0342.json)
