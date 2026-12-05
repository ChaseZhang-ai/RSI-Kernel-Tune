# B200 replay evidence, 2026-12-05

The public B200 v1.1 rank-one result is 0.942632 SOL, submission 110039. The optimization goal is full official coverage and then a higher official score. This snapshot supersedes the older ranking in the archived campaign evidence. The development target is now physical SM100. Archived GB300 timings apply to the exact sources and device in their records.

The installed seed is identical to official submission 107707 (SHA-256 `0164ff2db94fef7ccf7de8616c7d8e5b60b2af2e9f9e7256f43a3a5e7a39342c`). It reported 0.814879 SOL with 44/48 workloads timed. The latest archived B200 result, 107804, reported 0.782132 with 43/48 timed after a shared masked index lookup change. Both report a generic runtime error on `wl12`. That case uses the same grouped direct tile as passing control `wl11` in 107707. Other matched controls in that trial are `wl9`/ `wl10` (grouped direct, 64-token tile), `wl33`/ `wl36`, and `wl39`/ `wl44` (packed producer and merge, 256-token chunk). These workload labels identify reproducibility probes.

Offline Triton 3.5.0 compilation produced SM100 cubins for all 15 distinct typed signatures selected by the seed across the full workload set. The maximum shared memory was 36,864 bytes per CTA. The compile used meta tensors and no runtime alignment hints. The runtime stage responsible for the recorded failures is unresolved.

Use unchanged official judge and timing for evaluation. Treat cold compile, individual launch completion, correctness, warmup and CUPTI collection as separate diagnostic stages. Any kernel dispatch must use general input properties and support the full operation. Use the card's full workload coverage as the candidate gate and exact-source official B200 results for score claims.
