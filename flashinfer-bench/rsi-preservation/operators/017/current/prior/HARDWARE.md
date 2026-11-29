## B200 optimization objective and resource limits

Maximize official FlashInfer-track SOL on NVIDIA B200 (compute capability 10.0, SM100/SM100a, 148 SMs). The four local GB300 GPUs (B300 class, CC 10.3, 152 SMs observed) are the only development hardware available. Use them for correctness, compatibility and diagnostic profiling. Use official B200 SOL, full workload coverage, and official competitor scores to judge gains and decide where to iterate. Use official B200 scores for all candidate ranking and promotion decisions. Use the B200 profile for throughput, occupancy, bandwidth and latency estimates.

Treat the B200 limits as ceilings on **every** candidate and tuning sweep, including on B300. Choose effective tiles, pipeline stages, warp counts, registers, tensor-memory allocations and scratch space within these limits, and account for concurrent CTAs in the same SM:

- Shared memory: 48 KiB static/default per CTA, 227 KiB per CTA with opt-in, and 228 KiB total per SM. Count dynamic memory, padding and pipeline buffers together.
- Registers and residency: 65,536 32-bit registers per SM, 255 per thread, up to 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM. A CTA has at most 1,024 threads. Use the strictest effective occupancy limit for the chosen configuration. The portable thread-block cluster limit is 8 CTAs. Require explicit SM100 support and opt-in to consider up to 16.
- Tensor memory: respect the SM100 512-column total (256 KiB per SM). Include all simultaneously resident tensor-memory allocations and obey target allocation granularity.
- HBM: use 180,000,000,000 bytes as the B200 capacity budget, including inputs, outputs, reference/harness allocations, PyTorch and native workspaces. The local PyTorch allocator is capped at this budget in the benchmark and profiler harness. Account for native allocations that bypass PyTorch separately and leave runtime headroom.
- Persistent grids, split counts, and per-SM workspaces must use the B200 scheduling limit locally. Read the framework's `FK_TARGET_SMS` override (148 locally), clamp it to the real queried count, and use the real queried count when the override is absent on the grader. Apply the cap when autotune heuristics or library plan wrappers size these resources. Keep submitted code portable and derive the device architecture at runtime.

Teacher: propose and rank B200 hypotheses. Price the tradeoffs with B200 occupancy, throughput and memory limits. Compare against the best known official B200 result and identify which comparisons still need official evaluation. Use B300 evidence for correctness and to diagnose where a hypothesis behaves differently. For each resource-sensitive proposal, state the chosen B200-safe bounds and what evidence would falsify the hypothesis.

Student: enforce the B200 bounds in the implementation and in tuning ranges before benchmarking. Check compiled kernel resource metadata where available. Keep the correct SM100 path for every official workload. Use SM103 only for building the local run, and cross-check the exported source for SM100. Report selected bounds, local tests, and risks that still require official B200 evidence. Keep the card's inputs, correctness checks, workload coverage and timing protocol intact.

Technical references: NVIDIA Blackwell Tuning Guide and CUDA Compute Capabilities for CTA/SM limits, PTX ISA tcgen05 Tensor Memory for SM100 TMEM, and NVIDIA HGX components for the advertised B200 HBM capacity.

### Normalize every hardware budget to B200

The physical development GPU is GB300/B300 (SM103). The sole optimization objective is the official SOL-ExecBench B200 score (SM100). For the same operation, data type, sparsity and instruction path, normalize validated capacity to B200 = 1.0. If the local capability is 1.5, use at most 1.0 in every design, heuristic and tuning model. Apply the stricter physical resource limit where it can be enforced. A B300 timing or a ratio derived from one is a local diagnostic. Use the official B200 workload result to rank candidates.

Identify packed INT4, native INT4, and NVFP4 explicitly. NVIDIA's published 1.5× Blackwell Ultra FP4 inference example concerns floating point. For an INT4 path, confirm the actual SM100 instructions and limits for that workload. Keep the comparison qualitative if the B200 rate is unknown. Do not infer a B200 score from a device-wide multiplier.

When a promising official submission misses a workload, use the reported failing workload UUIDs to reproduce its shapes, strides, dtype, alignment and runtime prerequisites. Fix those cases with a correct SM100-compatible implementation or a fallback selected by general input properties. Prioritize complete B200 coverage and retain the fastest verified full B200 artifact while exploring distinct repairs.
