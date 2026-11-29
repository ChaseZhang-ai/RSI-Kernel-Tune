## Development GPU and grading target

Local development uses the four NVIDIA GB300 devices (B300-class GPU, compute capability 10.3, 152 SMs). The official FlashInfer collection runs on NVIDIA B200 (compute capability 10.0, target SM100/SM100a, 148 SMs). The local evaluation locks graphics at 1500 MHz and verifies 3996 MHz memory clocks. Local results are comparative evidence, and official B200 runs establish the score and full workload coverage.

For the teacher, price hypotheses against the original kernel on the same locked local GPU. Check whether tensor-core formats and instruction variants, TMA and tensor-memory layout, limits on shared memory, SM-count-dependent persistence, and SFU or bandwidth gains transfer to SM100. Distinguish unsupported compiler and architecture paths from missing timing records.

For the student, use the device's queried capability and SM count for resource-sensitive launch decisions. Build the local target for SM103 and cross-check the final source against SM100. Preserve a genuine compatible route when an SM103 capability is unavailable on B200. Compile device-specific sources at runtime and ship portable source. Measure the complete official workload group with the frozen card, and use NVIDIA B200 results for comparisons to public scores.


Local compiler qualification matters as well as the GPU architecture. The probed
development stack has PyTorch 2.10.0 and stock Triton 3.6.0. The B200 profile lists
PyTorch 2.9.0 and fbtriton 3.7.1. Use the pinned target profile and treat a stock
Triton SM100 cross-compile as a compatibility check with its own scope. Distinct
FBTrition APIs and tile constraints must also pass official B200 validation.
FP4-heavy and exp-heavy workloads warrant extra care when interpreting speedups.
