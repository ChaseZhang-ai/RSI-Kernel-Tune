# B200 local evaluator replay

These clock-locked NVIDIA B200 replays used the `a9fa0804` launch-fix evaluator image with CUDA 13.0, PyTorch 2.9.0+cu130 and Triton 3.7.0+fb.beta. Latencies are local evaluator measurements. The [workload CSV](b200-local-replay-workloads.csv) identifies each result by the candidate's full source SHA-256 and the workload UUID.

| Operator | Source SHA-256 prefix | Workloads passed and timed | Geometric mean latency |
|---|---|---:|---:|
| 018 · MLA paged decode | `6188a4876296` | 47/47 | 24.602 µs |
| 019 · MLA paged causal prefill, split refinement | `72b016970ee6` | 38/38 | 48.220 µs |
| 019 · MLA paged causal prefill, control | `c18c0fe162bb` | 38/38 | 46.664 µs |
| 020 · FP8 block-scaled MoE | `a8fded5410c6` | 19/19 | 428.746 µs |

The 019 split refinement passed all 38 workloads and was 3.3% slower than the control by replay geomean. Its local SOL was 0.9704, below the campaign's submission cutoff at the time. For the next candidate, use the exact control hash and compare matched workload latencies before deciding whether to promote a split-path change.

For the shared benchmark tooling, keep the locked CUPTI samples as the primary timing evidence. The operator branches include fixes for compressed Nsight Compute reports, remote benchmark watchdogs and CUDA event-window calibration. [Profiler and watchdog changes](https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/commit/5949c19005fcbd4a330122e302803b0f308bf3cf) · [Advisory timer calibration](https://github.com/ChaseZhang-ai/RSI-Kernel-Tune/commit/603bcc3432a10f6408e97b18c5236fb71610521a)
