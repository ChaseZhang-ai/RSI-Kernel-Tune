# Operator 022 B200 startup and M0 recovery

Native RSI run `sol-022_261205-214432-6d4b` on 2026-12-05. Framework checkout `d056812`. Both roles are independent Codex sessions requested as `gpt-6.2-sol` at medium effort. The eight-workload task uses SM100 as the development and submission target. The warmstart is the exact source from #106855, SHA-256 `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61`.

- Locked SSH job 1796479082 detected NVIDIA B200 and read back SM 1500 MHz and memory 3996 MHz. The generated leaderboard card lacked `eval/ncu_probe.py`. The optional NCU startup check fell back to timing-only mode.
- Locked SSH job 1796479193 reached the frozen card's NCU entry. On PyTorch 2.9.0+cu130 with Triton 3.5.0, GCC failed building the Triton runtime's `cuda_utils.c` with `fatal error: Python.h: No such file or directory`. Python 3.12.3 reports `/usr/include/python3.12` as its include directory. Both `python3.12-dev` and `libpython3.12-dev` were absent at the subsequent read-only package check. The shared environment was left untouched.
- The initial student turn exhausted at iteration 0 because the card had no source distillation input and no milestone. The independent teacher diagnosed G1 at M0 and recovered the workflow with the archived [first milestone](milestone.md), which passes the repository's milestone validator. The next student turn submitted the M0 launch probe as job 1796479726. It was waiting on the shared GPU lock at this checkpoint.
- Run `sol-022_261205-220544-f351` is a separate recovery lineage with a teacher-only source oracle and the original shipped NCU probe restored in the local task. Its first GPU job 1796479551 collected actual `gpu__time_active.sum` counters from the PyTorch NCU smoke probe. That probe establishes profiling availability for the follow-up.
- An offline SM100 archive compile with the host's Triton version (3.5.0) reproduced the one-row and four-row PTX equality between #107480 and #107618. Only the eight-row specialization changed. This confirms the compiler comparison from the reference review for both stock compiler versions.

This checkpoint contains teacher guidance and launch diagnostics. The student had no completed correctness gate, and no distinct candidate or official submission ID was produced.

## Header recovery and supervisor checkpoint

Student probe 1796479726 subsequently ran through the shared lock and confirmed the dependency failure on the actual launch path. GCC could not include `Python.h` while building Triton's `__triton_launcher.c`, so the process exited before a probe verdict. This was an environment failure, with zero correctness or timing results from the probe.

For an operator-only fallback, the matching Ubuntu 24.04 Python 3.12.3 development package was extracted without installing anything in the shared environment. A GCC syntax check successfully included `Python.h` through that private include path. The campaign coordinator then installed the matching system headers. Operator 022 restored the shared launcher environment for subsequent runs.

The first controller was checkpointed with its queued Forge job 1796480161 left in place. The source-aware second run `sol-022_261205-220544-f351` continued with its shared job 1796480010. The supervisor held new iterations while those two jobs drained. The local Codex launcher now checks the operator gate immediately before starting each new agent session.

The source-aware recovery job 1796480010 successfully profiled `_rmsnorm` after installation of the shared headers. On the representative batch 7, the seed launched seven CTAs with 128 threads each. NCU reported 21 registers per thread, 0 B static and 16 B dynamic shared memory per CTA. This was a profiler run for a single workload. It did not run the full correctness gate or the board timing protocol.

The source-aware run then stopped with `no_ref_baseline`. The leaderboard card declares the official architecture reference `T_b`, and its source-distillation path also requires a separate library timing reference. The existing teacher-authored M0 milestone is the continuation point with the leaderboard's original timing and correctness configuration.

At the queue checkpoint, job 1796480161 had been waiting on the shared lock for more than 11 minutes. The same lock holder appeared across repeated checks, and 38 jobs were observed waiting behind the lock. A sanitized infrastructure issue was filed with the campaign coordinator. The prepared continuation retains the correct shared environment with the installed Python headers and the repository's optional NCU probe.

## Gate reopened

At 23:11 China Standard Time the coordinator had cleared the stale-holder issue and the operator gate returned `run` with zero live GPU jobs. The original job 1796480161 was terminal. Its frozen payload predated the NCU probe restore and again reported the missing file before the job deadline. The same native run resumed from the validated M0 milestone using the shared `env.sh` and GPU 0 lock. Replacement startup job 1796483465 carries the shipped NCU probe restored in run-tree commit `8fe2fd4`. The exact seed still matches evaluation #106855.

The first measured run kept D0.1 and later exhausted its time budget. See the [measured M0 archive](measured-m0/README.md) for the exact source, launch test, independent teacher follow-up and B200 results. The tested bytes match the prior official seed. The local median score of 0.6427 is below the new fifth-place cutoff of 0.750804.
