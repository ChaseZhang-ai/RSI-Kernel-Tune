**Operator 016 · next trial.** Start from the archived Triton 3.5 descriptor source (0.9183/0.9184 SOL, both 15/15). Change only `_LONG_CONFIGS[4096]` from `BN=128` to `64`. Keep dispatch, fallbacks, and the general-ragged DPS ABI, including bottom-right masking, empty and fully masked rows, and base-2 LSE. [Measured control](../2026-12-06-large-tma-triton35/b200-repeat.json)

The two-stage K/V ring should save 64 KiB per CTA. Offline, verify SM100 compilation on Triton 3.5/3.6 and check whether shared memory, TMEM, and registers permit two resident CTAs. Extra residency could hide waits, but narrower tiles nearly double TMA, barrier, and softmax loop trips.

On leased B200 GPU 0, alternate full control and candidate runs twice. Use all 15 workloads, verified 1500/3996 MHz, seed 200, 10 warmups, 50 iterations, and cold-L2 single-call CUPTI kernel spans. Skip auxiliary GPU probes before benchmarking. Reject if two CTAs cannot fit, correctness drops below 15/15, or both long medians (about 696 and 488 µs) and aggregate SOL fail to improve reproducibly. The two long workloads alone cap SOL near 0.934, below 0.943486.

**Future only.** Keep the 96-CTA short grid and bucket each query tile by its last row’s causal KV bound (16/32/64 for 34 tokens). Test whether less staging and MMA lower all five 34-token medians on repeat.
