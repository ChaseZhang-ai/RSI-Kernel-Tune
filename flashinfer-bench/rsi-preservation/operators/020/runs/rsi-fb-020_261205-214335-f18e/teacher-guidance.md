# Operator 020 preflight on B200 SM100

The live leader supplied for this preflight is submission **103278**, with **0.991855 SOL** and **0.152767 ms**.

| Official B200 ID | Archived status | Timed | SOL | Workload result |
| --- | --- | --- | --- | --- |
| **106686** | `COMPLETED` | **19/19** | **0.932883** | No failed workloads. Best full result in the supplied archive and the source seed. |
| **107841** | `COMPLETED` | **18/19** | **0.883864** | Sole failure was `RUNTIME_ERROR` at T=7 (`b8f4f012-a32e-4356-b4e1-7665b3d598af`). The archived grader gives no detail. |

The sole source effect in 107841 was reducing the down projection pipeline from three stages to two for T≥2048. T=7 is outside that condition. The incomplete SOL score cannot establish the change's performance effect. The current offline evidence establishes neither GPU correctness nor performance for the proposal below.

## Mechanism

Starting from 106686, use a bounded, device-strided grid for the **down projection only** at T>80. Reuse the plan's active row-tile count to enumerate the work on device, across all 56 output-column tiles per active row tile. Size the grid using the device's SM count and allow multiple waves, following the seed's persistent SwiGLU pattern. Keep the existing per-tile computation and pipeline depth. This avoids dispatching the full capacity grid and requires no host readback or fixed B200 SM count.

The supplied routing has **56 of 258**, **341 of 3,019**, and **520 of 3,559** row tiles active in the seed's projection grids at T=901, 11,948, and 14,107 respectively. These are the target regimes. Use the 16 workloads at T≤80 as controls on the seed's direct path.

**Invariant.** Visit each planned row-tile and output-column-tile pair exactly once and mask expert tail rows. Preserve grouped selection, cutoff tie handling, and normalization over all eight selected experts before filtering by local offset. Accumulate every local contribution with the seed's FP32 scaling and accumulation, then write BF16 into the caller-provided output under the full 19-workload DPS ABI. All-local routing includes all eight contributions. All-remote routing writes zero to every output element, including when reusing a prefilled destination.

**Smallest falsification tests.** On GPU, check T=7 against the seed and reference as the archived failure sentinel. Check T=901 for mixed routing and partial expert tiles, and exercise a grid width that leaves a partial final stride. Check T=11,948 for repeated strides and routing with cutoff ties. Compare with the reference at grader tolerance since FP32 atomic addition order can vary. At T=81, force all eight selected experts onto the local shard, then entirely off it, reusing a nonzero-prefilled destination to expose missed or stale writes. Compare paired end-to-end timings with 106686 and run the full 19-workload grader before promotion.

Defer another down projection stage-depth sweep until a complete paired result is available. Defer replacing FP32 scatter atomics with a token-wise gather, which changes the reduction path and adds intermediate traffic.

| Decision | Advance when | Otherwise |
| --- | --- | --- |
| Test the down projection grid change | Edge cases pass, all 19 workloads pass and time under DPS, and paired measurements show a repeatable board-level gain over 106686 | Retain 106686 |
