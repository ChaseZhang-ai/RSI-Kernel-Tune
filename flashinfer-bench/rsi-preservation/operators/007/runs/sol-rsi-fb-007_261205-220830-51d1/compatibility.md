# D0.1 compiler compatibility evidence

After the verified header overlay, the unchanged seed in the locked B200 cold-start probe still failed. Stock Triton 3.5.0 rejected `TensorMemoryLayout`'s `col_stride` argument. The four-workload job reproduced the failure on its first workload (M=80). The failure occurs during seed lowering before GPU launch. It does not explain the old official fbtriton-only M=32 error.

The separate student preparation turn added feature-detected legacy TMEM and warp-specialization paths. On stock Triton 3.5 the draft's `unpacked=False` caused `bitwidth must be <= 16 for packed tensor memory` for the FP32 accumulator. The coordinator changed that compiler-probe arm to `unpacked=True`. This version compiled 17 isolated SM100 specializations on stock Triton 3.5.0 with local Python 3.12 and PyTorch 2.9 CPU, covering dispatch for all 43 workloads plus a strided fallback. Fixture and probe results are compile evidence only. The same probe source compiled 17 specializations each on stock Triton 3.6.0 and official compiler distribution fbtriton 3.7.1. Those results establish compiler coverage for the archived source only. The probe SHA-256 is `8b233ddfdb7eec658dd7434b91e60e86cebf1a2d58b5c49f6257da49b6a78d71`. Test exact bytes in the native run before retaining or reporting any runtime gain.

`stock35_compat_probe.py` is an unvalidated prior candidate available to the native RSI student. The student owns the actual delivery and GPU tests. The frozen evaluator and timing rules are unchanged.

`cross-check.py` reproduces the compiler test when run from the repository root with the native card present under `tasks/sol-rsi-fb-007`, the selected Triton distribution active and its `cuobjdump` on `PATH`. Pass `stock35_compat_probe.py` as the argument.
