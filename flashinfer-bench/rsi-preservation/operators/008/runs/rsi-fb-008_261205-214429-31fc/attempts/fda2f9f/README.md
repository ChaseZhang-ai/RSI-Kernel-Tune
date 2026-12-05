# Student smoke candidate fda2f9f

- Native RSI commit `fda2f9fe8c420ce3950a6222f0bbeb0759987bab`
- Kernel SHA-256 `873c932e36e32fc8a8431a0cd940b8ca8c9e18793665536d86c912c292e39e97`
- The student separated the seed's launch regimes into direct GEMM, swapped-operand split producer with FP32 merge, and single-row vector reduction. The direct and split kernels specialize row-tail masking. Tile dimensions retain the teacher's starting configuration.
- The [student smoke probe](notes/m0_smoke.py) checks launch completion, CUPTI grid geometry and cancellation across FP32 split partials. Forge submitted it under the shared GPU lock as job `1796479815`.
- Full card coverage yielded 14 distinct launch specializations. All 14 passed [offline SM100 code generation](compile-sm100-triton35.json) on stock Triton 3.5.0. The static export integrity check returned zero findings. The candidate remains experimental pending native B200 correctness and timing.

[The locked GPU smoke job](b200-smoke-result.json) failed before a workload verdict. GCC could not find the Python 3.12 header while compiling Triton's generated launcher. The same dependency independently failed in the earlier preflight on the seed.

From the repository root, with the official workload JSONL available:

```sh
operator=flashinfer-bench/rsi-preservation/operators/008
candidate="$operator/runs/rsi-fb-008_261205-214429-31fc/attempts/fda2f9f/kernel.py"
PYTHONPATH=src python "$operator/runs/bootstrap-2026-12-05/check_seed_sm100.py" \
    "$candidate" "$SOL_DATASET/FlashInfer-Bench/008_gemm_n4096_k14336/workload.jsonl"
```
