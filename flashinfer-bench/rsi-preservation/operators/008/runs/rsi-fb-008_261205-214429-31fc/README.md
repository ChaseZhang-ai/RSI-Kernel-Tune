# Operator 008 B200 run rsi-fb-008_261205-214429-31fc

This run uses the frozen 43-workload SOL card and shared B200 GPU 0 through Forge SSH delivery. The nested RSI seed commit is `b58c13f` and its kernel is byte-identical to official evaluation `107453`. The coordinator branch started this work from `b559511`.

The student stopped at its initial turn because the generated warmstart had no milestone. The native teacher diagnosed G1 in a separate session and wrote [the milestone](milestone.md). It defines a grouped direct GEMM, FP32 split-K handoff and single-row reduction. The repository's milestone validator accepted the teacher output, and Forge reopened the student loop. The Codex backend requested GPT-6.2 Sol at medium effort for both roles.

## Development preflight

- Job `1796479068` reached the shared B200 and read the requested **1500/3996 MHz** clocks. The optional capability probe could not start because the generated operator card omitted `eval/ncu_probe.py`. Future cards can copy the existing `src/rsi_kernel_tune/card_template/eval/ncu_probe.py` into the card's `eval/` directory.
- Job `1796479113` acquired the shared lock and reached the candidate-launch path. Triton 3.5.0 invoked GCC for `cuda_utils.c` with `-I/usr/include/python3.12`, and GCC failed at line 6 with `fatal error: Python.h: No such file or directory`. PyTorch 2.9.0+cu130 and CUPTI were visible. Forge classified its preflight as ready even though the underlying NCU launch failed.
- The seed passed offline SM100 compilation under local stock Triton 3.5.0 across all eight specializations emitted by the 43 workload shapes. This confirms code generation for the seed and leaves the host JIT dependency as a separate runtime requirement.

The official baseline remains evaluation `107453`. Candidate promotion requires full-workload correctness and measured B200 results from the native run.

## Student experiment

[Student smoke candidate fda2f9f](attempts/fda2f9f/README.md) is a distinct submission source from the native implementation turn.
