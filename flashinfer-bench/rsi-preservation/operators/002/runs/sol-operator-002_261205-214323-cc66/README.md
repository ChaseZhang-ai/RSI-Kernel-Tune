# Operator 002 · Native B200 round

The [teacher milestone](../2026-12-05-b200-bootstrap/milestone.md) was admitted into native run `sol-operator-002_261205-214323-cc66`. Teacher and student launchers use gpt-6.2-sol with medium effort. Forge delivered jobs over the shared Nebius B200 GPU-0 SSH queue. The card read back the required 1500 MHz SM and 3996 MHz memory clocks. Job logs show NVIDIA B200 CC 10.0, PyTorch 2.9.0+cu130, Triton 3.5.0 and CUPTI Python available.

## M0 student probe

The independent student kept the archived seed byte-identical to official submission #106240 and wrote [seed_smoke.py](workspace/notes/seed_smoke.py) in workspace commit `eaa486c`. It uses dense BF16 fixtures for all 14 official batch sizes and an additional strided BF16 fixture. It synchronizes each launch and uses an untimed profiler trace to verify kernel count and CTA geometry.

Forge GPU job `1796479511` executed the dense launch loop through all 14 batch sizes. At the strided case, Triton generated `__triton_launcher.c` and GCC failed with `fatal error: Python.h: No such file or directory` while searching `/usr/include/python3.12`. The job ended before it emitted a probe verdict or profiler comparison. This is an environment build failure. The student did not change the kernel or run the official workload timing in this job.

## Profiling setup

The card generator omitted the repository's existing `eval/ncu_probe.py` from this run's snapshot. Its NCU capability command in job `1796479075` failed with `[Errno 2] No such file or directory`. The subsequent native NCU entry in job `1796479154` passed the launch preflight. The operator-local task card for future snapshots now includes the existing probe helper from `src/rsi_kernel_tune/card_template/eval/ncu_probe.py`. The live run's judge, timer and kernel were left as frozen.

The first GPU round remains in progress. This snapshot contains no new correctness verdict, SOL estimate or official result.
