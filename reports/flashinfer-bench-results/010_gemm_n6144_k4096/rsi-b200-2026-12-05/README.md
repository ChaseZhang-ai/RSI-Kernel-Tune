# Operator 010 shared B200 experiments

The run restarted on the shared Nebius B200 through the native Forge SSH runner and its shared GPU lock. The card verified 1500 MHz SM and 3996 MHz memory clocks. The 43-workload SOL-ExecBench v1.1 card, FP16 destination contract, numerical gate, and CUPTI clock protocol remain in use.

## Archived seed on the development B200

The exact seed from official trial 107431 failed in the development environment. The cold-start job 1796479229 stopped building Triton's CUDA launcher because GCC could not find `Python.h`. Evaluation job 1796479475 then reached Gluon compilation and stopped at M=256. Triton 3.5.0 rejects the seed's `TensorMemoryLayout(..., col_stride=1)` call, and the grouped card stopped before processing the other 42 workloads. The locally observed API takes `block`, `unpacked` and optional `cta_split_num`. This run supplied no device latency or SOL score. The existing fbtriton 3.7.1 cross-compile evidence covers a different compiler. [B200 seed result](seed-b200.json) · [SM100 cross-compile evidence](../rsi-restart-2026-12-05/sm100-cross-compile.jsonl)

## Native run setup

Run `sol-010-rsi_261205-214528-6560` first found that the generated card lacked the repository's `eval/ncu_probe.py`. The native meta loop recovered from a missing initial milestone and produced teacher guidance. The student committed a stride-aware FP32-accumulating Triton GEMM as `54d750aa5fc8a71f36722c4f4d76270cb8dce936`, pending the full card run at this checkpoint.

For subsequent runs the task includes the repository's unmodified NCU probe. The distinct published GB300 implementation is a teacher source, while the student starts from the exact 107431 seed. A generic `_launch` function name in the published source collided with the public KB's `gdc_launch_dependents` identifier in the framework's lint. A teacher-only copy renames that local helper and passes the native lint. A reverse-rename AST check verifies that the copy preserves the implementation. The published source and identical archive files are covered by the native student source restrictions.
