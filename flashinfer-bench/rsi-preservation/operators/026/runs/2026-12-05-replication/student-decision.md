Committed one local trial in `kernel.py`. Batches **8–18 inclusive** use eight slices with 16 warps, the seed’s circular indexing, and one fused kernel launch. The public API, precision operations, and dispatch outside that range are unchanged.

- Parent (#106239) `abc679a270af0737a611f93f0fca67601e8eca35`
- Candidate `31cd563a39bf02dc46035a44083e837a374a2a1f`

`py_compile` and `git diff --check` passed. A CPU dispatch probe verified one launch per call for batches 0–1100, including the 1/2, 7/8, 18/19, and 32/33 boundaries. The circular-indexing check verified that each slice sees all 7,168 columns exactly once, including wraparound, and masks all 1,024 tail lanes. The slices wrote each output once and matched the full-row CPU calculation.

At batch 18, the launch geometry increases from 72 to 144 CTAs. Actual SM coverage, GPU numerical agreement, latency, and score remain unverified. On B200, compare SM coverage in matched four- and eight-slice runs at batch 18, time the full operation across the trial range including aggregation, and validate all eight scored groups against the seed. Reject the trial if any contract or correctness check fails, if in-range timing shows no reproducible gain, or if the matched full score regresses.
