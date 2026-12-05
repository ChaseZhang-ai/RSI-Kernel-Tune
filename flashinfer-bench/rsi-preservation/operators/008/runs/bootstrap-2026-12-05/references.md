# Reference evidence for operator 008

## Official B200 history

| Source | Evaluation | Coverage | Reported SOL | Observed outcome |
| --- | ---: | ---: | ---: | --- |
| [Preserved Triton seed](../../current/kernel.py) | 107453 | 43/43 | 0.303160 | Full official pass. M=1 uses a vector reduction, M=2–256 uses swapped-operand split-K with an FP32 merge, and larger M uses direct grouped GEMM. |
| [Portable collection source](../../../../../008_gemm_n4096_k14336/submission.py) | [106594](../../earlier-evaluations/optimization/result.json) | 40/43 | 0.413696 | Three missing timing activities. The source uses a persistent warp-specialized TMA/MMA/epilogue pipeline, split-K for selected shapes and a strided fallback. |
| Same portable SHA-256 `da009679c98dac2fcd039887936af33a697313021af00a5b6dc0ae009e3aed99` | [106605](../../earlier-evaluations/retry/result.json) | 38/43 | 0.398696 | Coverage varied across official evaluations of identical source. |
| [Later TMA candidate](../../submissions/41c789bfff9e254bce0870add5645de61686fbc12e27aa60d165f20981c69539/result.json) | 106689 | 38/43 | 0.399310 | Five runtime errors at M=144, 208, 2053, 2379 and 8192. |
| [Triton split workspace variant](../../submissions/ac193350d1afdf0917b6dc9c1ccdbfc9b56cdd3eb6dc34c5edd9c636b8aafc6e/result.json) | 107670 | 41/43 | 0.341692 | Two runtime errors at M=40 and 184. |

The incomplete scores belong to their original evaluations. The only verified promotion point in this set is evaluation 107453. At M=8192, candidates 106689 and 107783 share the workload UUID `86b21a3d-66e2-4837-9e15-948f282ed2df` and returned a runtime error. The archived grader details leave the failing stage open. The portable source's two evaluations explicitly distinguish at least one missing-activity outcome. A reproduced launch and synchronized numerical result on SM100 can identify which checks to follow with a separate CUPTI replay. [UUID-level B200 ledger](b200-evidence.json)

The collection follow-up passed all 43 workloads on GB300 using two Triton versions. It saw a benefit from split-K at M=8 and 70, while the same intervention regressed M=176, 2379 and 8192 on GB300. The tests bracketed single- and two-launch paths and found no local reproduction of the recorded B200 activity loss. These measurements are useful for choosing SM100 comparisons. [GB300 follow-up](../../../../../../reports/flashinfer-bench-results/008_gemm_n4096_k14336/followup/README.md)

## Reference paths and provenance

- The collection source names neighboring GEMM 010 for its producer/MMA/epilogue partitioning, Triton Gluon examples for warp specialization and epilogue subtiles, CompoundingKernel for operand swapping, and the repository's H100 GEMM for resident tile scheduling. Its preserved README records the implementation history. [Collection development evidence](../../../../../../reports/flashinfer-bench-results/008_gemm_n4096_k14336/README.md)
- The local kernel library preserves an Apache-2.0 inline CUTLASS GEMM example from the pinned SOL evaluator and an Apache-2.0 Triton H100 FP16 implementation. Their manifests identify the source and license. [CUTLASS example manifest](../../../../../../kernel_library/kernels/sol-example-cutlass-gemm/meta.json) · [H100 GEMM manifest](../../../../../../kernel_library/kernels/forgekernel-gemm-gemm_fp16-h100/meta.json)
- Triton documents persistent GEMM tile scheduling, warp specialization and 2-CTA Blackwell matmul. CUTLASS 4.4.2 documents SM100's hardware-assisted dynamic cluster scheduling. These references describe different mechanisms to compare against the measured 008 routes. [Triton persistence](https://triton-lang.org/main/getting-started/tutorials/gluon/persistence.html) · [Triton multi-CTA](https://triton-lang.org/main/getting-started/tutorials/gluon/multicta.html) · [NVIDIA CUTLASS cluster launch control](https://docs.nvidia.com/cutlass/4.4.2/media/docs/cpp/blackwell_cluster_launch_control.html)

The bootstrap card's shared prior contains the full-pass seed and sanitized workload results. The coordinator keeps archived RSI milestones and source comparisons outside that prior. Independently generated teacher guidance can carry relevant observations through the native student handoff.
