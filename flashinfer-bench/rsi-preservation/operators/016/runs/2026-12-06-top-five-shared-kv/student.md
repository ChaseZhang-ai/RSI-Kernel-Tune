Implemented the short-path KV-sharing prototype in [submission.py](submission.py). `_single_sequence` now maps each CTA to two query tokens and eight query heads sharing one K tile and one V tile. It retains runtime query and KV lengths, the 16/32/64 KV buckets, independent tensor strides, and the existing causal mask and scale. Fully masked rows with nonempty KV still produce BF16 NaNs and FP32 base-2 LSE of `-inf`. The singleton, tiny, packed, and descriptor paths were preserved.

Python bytecode compilation passed, and 28,968 mocked dispatch cases passed. Prototype SHA-256 is `a0a62d4274b086f9645104289c8216114be4da3915f6c518860dbaa18c79d9e5`.

The five targeted workloads each go from 96 to 68 CTAs. That cuts duplicated KV staging but may reduce SM coverage. Runtime masks and the new head-to-row layout can also change register pressure and shared-memory exchanges. The coordinator’s offline SM100 probe should confirm HMMA for both dots and one staged K/V tile per CTA in all three buckets, including strided inputs.

After the offline probe passes, Forge can run correctness checks for independent strides, odd query tails, fully masked rows, empty KV, and repeated offsets, then run one full-card trial at verified 1500/3996. Accept only if workloads 2, 8, 9, 12, and 13 all improve and full-card ΔSOL reaches **+0.012**. GPU correctness and timing remain unverified.
