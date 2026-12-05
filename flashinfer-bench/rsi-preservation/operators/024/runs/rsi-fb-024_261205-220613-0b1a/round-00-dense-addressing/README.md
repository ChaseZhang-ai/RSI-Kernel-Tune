# Dense row addressing, native decision D0.1+D0.2

The independent teacher's [milestone](milestone.md) and the student's [decision](student-decision.json) produced the exact [submission source](submission.py) at native workspace commit `7dc4ae2f1f252e91d68d5c5041c09a481010d12f`, SHA-256 `7f4ffb6928a881c8e33d31cf586af3bd59a5d36f75db928f3c6e7d4c871c3c02`. The dense route shares an address calculation and removes the row offset for batch 1. The general route uses the supplied independent strides.

Locked B200 job `1796490506` passed and timed 7/7 with a 5.1 µs geometric mean and local SOL **0.6909**. The seed also measured 5.1 µs over three confirmations. The board's B200 v1.1 rank 5 on December 6 was QiMeng-KernelAgent at **0.800261 SOL**, excluding the SOL Bound. The addressing candidate falls below the dispatcher cutoff. [Per-workload measurement](b200-job-1796490506.json) · [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)

The [replay test](test_addressing.py) passed in the Triton CPU interpreter on the five small dense batches and on strided input, weight, and destination with a padding canary. Run `OMP_NUM_THREADS=1 python test_addressing.py` with Torch and Triton installed. The locked native full-card job exercised both GPU streaming variants.

The generated milestone set the internal stop threshold to the board's 9.170 µs scoring baseline. Forge stopped on that machine-readable field despite the 0.6909 local SOL. The task's separate 1.2134203 µs device target remains the internal optimization target for continuation. Only full-workload local SOL against the live rank-5 cutoff governs dispatcher eligibility.

The already-queued locked replay completed 7/7 with local SOL below rank 5. The controller was checkpointed while the detached replay continued. After the replay, I restored only the run-local milestone's `target_ms` to the frozen task's 1.2134203 µs value. The archived teacher milestone records the original text. [Locked replay](b200-replay-job-1796491848.json)

## Top-ten recheck

The campaign now targets rank 10. NVIDIA's December 6 B200 v1.1 cutoff was **0.786506 SOL** (Geometric). Neither candidate run qualifies. The five measurements of the exact #106629 control span **0.6901–0.6911** local SOL, while both addressing measurements lie inside that observed range. All seven runs used the same native workload card, the 1500/3996 MHz clock lock, and the cold-L2 CUPTI kernel-span timer. The measured device geometric mean was 5.1 µs in every run at the card's reporting precision. The addressing experiment establishes no repeatable gain. Keep #106629 as the comparison seed. [Controlled comparison](rank-ten-comparison.json) · [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/233/B200)
