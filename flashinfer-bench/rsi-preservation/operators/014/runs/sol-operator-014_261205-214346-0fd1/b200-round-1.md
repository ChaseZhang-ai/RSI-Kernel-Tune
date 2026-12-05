# Native B200 startup and first milestone

Run `sol-operator-014_261205-214346-0fd1` reached GPU 0 through the campaign SSH runner and shared GPU lock. Its entry detected NVIDIA B200, PyTorch 2.9.0 with CUDA 13.0, and CUPTI Python. It locked and verified 1500 MHz SM and 3996 MHz memory clocks. All measured runs and profiler requests use the shared lock.

The optional profiler startup job 1796479073 returned `can't open file 'eval/ncu_probe.py': [Errno 2] No such file or directory` because the original generated card lacked the probe. Forge fell back to timing-only mode. The next local task card has the unmodified shipped probe, and the active frozen evaluator remains byte-identical to its templates.

The job environment probe 1796479133 then reached `safetensors/torch.py:5`, where `from packaging.version import Version` raised `ModuleNotFoundError: No module named 'packaging'`. The coordinator reproduced the import failure, reported it for shared-environment coordination, and restored the import with packaging 26.4 through Forge's per-run `submit.local.toml` environment override. The override sources the campaign environment and adds a dependency directory scoped to this run. The shared Python installation and GPU lock are unchanged.

## Independent agent work

The initial Codex student turn reported exhaustion because the restored card had no milestone. Independent teacher diagnose and patch turns delivered [the first milestone](teacher-milestone-v1.md), SHA-256 `ec347b072ce5056508b719a44a00296b2b63d3ee829ce375a9ff2e5cebdb3cc2`. It prioritizes reproducing the archived workload 22 failure, checking all destination writes, and applying the full frozen numerical and timing gates. Both roles are configured as separate Codex sessions with `gpt-6.2-sol` at medium effort.

The student authored the [launch-only probe](d01_seed_smoke.py) at native commit `bb1d8e4`. Job 1796479675 was queued before the per-run dependency override and loaded 0/30 workloads because of the missing package. Job 1796479955 at `619647a2dc2cfaa7a3ecde58f8676bca8d673ffc` used the repaired environment and completed the launch-only smoke on all 30 workloads. Workload 22 launched first and completed. The student recorded D0.1 at `937687b3b4bcebb90828ff614edb4013e6f90cef`. The decision retained the exact seed source for full evaluation, so its SHA-256 still matches archived submission 107612. Forge queued frozen full evaluation 1796480329. It reached the B200 judge and passed correctness and CUPTI timing on wl0 through wl6. The 1,980-second SSH transport deadline, which includes the shared-lock wait, terminated the judge about 38 seconds after GPU entry. The remaining 23 workloads were unobserved in that job and the full numerical gate remains incomplete. [Partial job record](b200-job-1796480329.json)

## Additional seed checks

- The offline SM100 compiler replay produced 25 cubins for all 30 dispatches with Triton 3.5.0, matching the shared runner's Triton version. Every PTX target was `sm_100a`. The maximum shared requirement was 65,544 bytes per CTA in the dense specialization.
- Run `python sparse_ownership.py` from the repository root with NumPy and safetensors, using the restored card described in [the bootstrap record](README.md). The coordinator's host model matched the causal rule for all 18 sparse workloads against the official indptr arrays. For workload 22 it assigned one owner per row to 36 visible and 10,107 empty rows. The check covers integer ownership in the host model.

The campaign gate returned `pause` after the transport failure was recorded. The coordinator paused the native controller and verified that the separate runner for queued follow-up NCU job 1796482322 remained alive. The blocked full-workload validation is recorded for campaign coordination. Candidate staging awaits a distinct source with complete correctness evidence.

## December 6 evidence and campaign cutoff

The queued NCU job 1796482322 finished after the checkpoint. It profiled eight launches of `_one_query` on the first workload, wl0, with 32 CTAs, 128 threads per CTA, 48 registers per thread, and 2,048 bytes of dynamic shared memory per CTA. Median NCU GPU active time was 6.480 µs. The profiler sampled only wl0. The full numerical and timing gate remains open. [B200 profiler evidence](b200-ncu-1796482322.json)

The eligible B200 v1.1 fifth-place entry is 67218 at 0.989596, with 30 workloads. This was the previous campaign threshold. The supervisor still reports the lock-wait transport timeout as blocking. [Ranked snapshot](top-five-2026-12-06.json) · [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/223/B200?evaluation_stack_version=v1.1)

## Current top-ten target

Under the revised campaign goal, the eligible rank-10 entry is 77722 at 0.984755 SOL with 30 workloads. The seed remains the strongest preserved official B200 source at 29/30 timed. The interrupted local full judge timed 7/30 on that same source. The archive has no distinct source with complete B200 coverage and timing to stage. [Current ranked snapshot](top-ten-2026-12-06.json) · [NVIDIA B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/api/leaderboard/kernel/223/B200?evaluation_stack_version=v1.1)

For the next substantive decision, take a complete seed reading on the shared B200. Run the candidate with the same frozen workloads, clocks, compiler stack, and cold-L2 CUPTI timing, then repeat matched comparisons to establish the observed run-to-run spread. Keep the strongest measured source if the change regresses or falls within that spread. Preserve per-workload measurements and the disposition on both paths. Stage a distinct candidate only after 30/30 workloads pass and time and local SOL reaches the live cutoff. The central dispatcher handles official scoring and acceptance.
