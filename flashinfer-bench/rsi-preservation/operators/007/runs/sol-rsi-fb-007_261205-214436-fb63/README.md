# Operator 007 B200 preparation

The native run `sol-rsi-fb-007_261205-214436-fb63` was created on 2026-12-05 from framework commit `bef6779a571ac1d7210a86d2d32e6d9999e8a068` with the archived `current/kernel.py` seed, the official NVIDIA definition, all 43 workloads, and the repository evaluator. The task uses independent Codex teacher and student turns at `gpt-6.2-sol` medium effort. The student works offline. The board gate still uses the theoretical device target of 0.0060404858 ms from the preserved task.

The live B200 v1.1 rank-one entry was ForgeKernel #67783 at 0.624955 SOL and 0.012207 ms. NVIDIA lists 1.000000 as the theoretical bound. Public trial #107418 is the strongest archived campaign seed by coverage. It timed 42/43 and reported partial SOL 0.410859, with `RUNTIME_ERROR` for M=32 (`5230e6ed-48b8-4765-bc9f-a7cdaabed615`). Latest archived campaign trial #107948 timed 40/43 and reported partial SOL 0.360346, with errors at M=24, 32 and 72. Recent public B200 trial #112050 reported 0.533859. [Board](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/216/B200) · [Official dataset](https://huggingface.co/datasets/nvidia/SOL-ExecBench)

`run(A, B, C)` writes FP16 `A @ B.T` into the supplied destination, with `N=K=4096`. The frozen SOL judge applies `|candidate-reference| <= 0.01 + 0.01 * |reference|` with a 0.99 matched fraction per workload. The scored run requires 43/43 correctness and CUPTI timings with a cold L2.

## Decisions and evidence

- The [teacher handoff](teacher.md) came from the shipped Codex backend using a scoped copy of the exact seed and public or archived numerical evidence. It calls for comparing the unchanged seed and a library control in fresh B200 processes, with the first failing stage recorded for each.
- An independent offline [student turn](student.md) chose D0.1 and produced the [PyTorch DPS control](control.py). The experiment is a separate preparation turn because native GPU delivery was pending. The original student reply used Markdown labels that the native turn parser rejected. The candidate and decision are archived without a native trajectory entry. Control SHA-256 is `15452ca5c89915cd5f58f1704be9b730e1089d7fcac9841de287b47e7f25f42d`.
- Seed SHA-256 is `da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda`. The [offline SM100 compile](seed-sm100-compile.log) used stock Triton 3.6.0 and the archived `m0_smoke.py` launch-capture helper against the rebuilt card. It tested dispatch for 43 workloads plus the strided fallback and compiled 17 distinct specializations. The largest uses 204,900 bytes of dynamic shared memory and 512 tensor-memory columns. WSL had no `cuobjdump`, so register counts and static shared memory are absent from the log. No CUDA kernel was executed by this check.

The control passed upload validation, integrity lint, and the SM100 static target check. The [CPU guard check](control-cpu-guards.log) used PyTorch 2.15.0+cpu and the frozen judge. For each test, only columns 0 and 13 of A were nonzero, with values 2 and −1. The corresponding B columns held a row sequence modulo 31 and the constant 3. All checked outputs matched the analytical result exactly and preserved NaN destination guards, including a stride-2 test at M=35. The slower randomized CPU sweep was stopped after two workload passes.

The focused agent-backend, role-policy, board-policy, upload-validation and integrity lint suite passed 151 tests. The broader test run reproduced an existing calibration-fixture failure on the GPU-free host (`test_the_driver_collects_a_probe_and_reports_the_ones_that_fail` reports no GPU name).

## B200 replay

After delivery is verified, run the supported `forge bench` entry point against the regenerated `sol-rsi-fb-007` card with the archived seed and then with `control.py`. Use `--workloads 22,23,28,29 --repeat 2` for M=80, 72, 32 and 24, including the three failed shapes from #107948 and an adjacent timed shape. Then use `--workloads all` for both sources. All jobs must share the campaign’s SSH work directory and GPU lock. Use the native run for subsequent optimization decisions and preserve the public `submission.py` until a complete improvement is validated.

Direct SSH from WSL timed out. The shared dispatcher has yet to provide an authenticated `forge board whoami` result, so the current account quota remains unverified. This record has no new B200 correctness or timing result and no new official evaluation ID.
