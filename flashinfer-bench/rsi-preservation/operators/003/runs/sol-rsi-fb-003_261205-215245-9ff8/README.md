# Shared B200 seed replay

The native Forge run uses separate Codex teacher and student sessions at requested model `gpt-6.2-sol`, medium effort. Its comparison is the exact archived #106583 seed and uses the frozen card for all eight workloads.

The first locked B200 control job, 1796479100, passed 8/8 and recorded 0.6809 mean SOL in the local evaluator. Batch 539 scored 0.5158 and was the weakest workload. The aggregate CUPTI kernel span was 7.6 µs. The repeats and agent decisions follow this control checkpoint. [Sanitized result](seed-baseline.json)

Preflight job 1796479064 reached the B200 and locked 1500/3996 MHz. It exited 2 because the leaderboard scaffold omitted `eval/ncu_probe.py`. The run continued through the native timing-only path. The operator's preparation script now includes the repository's shipped NCU probe for subsequent run snapshots.
