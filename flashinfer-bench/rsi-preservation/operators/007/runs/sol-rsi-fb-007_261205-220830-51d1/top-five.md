# Top-five B200 target and D0.1 replay

The December 6 public B200 v1.1 leaderboard places Infinigence AI #60974 fifth at **0.591850 SOL**, excluding the synthetic bound. Its 13.178 µs geomean is descriptive. The promotion criterion is 43/43 correctness, 43/43 measured CUPTI timings, and a full-card local SOL at or above the live cutoff for the exact pushed standalone source. The central dispatcher checks the cutoff again before spending an official evaluation. [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/216/B200)

The native student committed [the D0.1 diagnostic](notes/d01_seed_replay.py) at `0bbfd88` and queued forge job `1796480285` before the supervisor hold. It finished on the Nebius B200 at 1500/3996 MHz. All ten unchanged-seed launches failed during stock Triton 3.5 lowering at `TensorMemoryLayout(..., col_stride=1)`. All ten PyTorch control launches passed the diagnostic's numerical and requested-destination checks and recorded cold-L2 CUPTI times. These are focused diagnostic results. [Per-replay evidence](d01-seed-replay.csv)

To reproduce, put the diagnostic at `notes/d01_seed_replay.py` in the native board-card workspace seeded with the exact #107418 candidate. Use the existing locked runner with `cmd:python3 notes/d01_seed_replay.py`. The script verifies the seed hash and runs each arm twice in a fresh process.

The standalone two-repeat control bench returned no aggregate because its second job `1796480131` reached the shared runner deadline after starting M=72. The first 4/4 result in the [focused control record](control-subset.md) remains valid. The stock compiler failure observed here does not diagnose the earlier official M=32 failure on fbtriton.

The independent [top-five teacher handoff](top-five-teacher.md) sets bounded intermediate- and small-M experiments for the native student after D0.1. The existing hard gate for correctness and timing applies to each proposed source.

The top-five snapshot was superseded by the [top-ten campaign target](top-ten.md) on December 6.
