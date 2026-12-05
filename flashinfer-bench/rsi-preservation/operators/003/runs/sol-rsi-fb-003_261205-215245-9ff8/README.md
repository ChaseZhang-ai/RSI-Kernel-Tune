# Shared B200 seed replay

The native Forge run uses separate Codex teacher and student sessions at requested model `gpt-6.2-sol`, medium effort. Its comparison is the exact archived #106583 seed and uses the frozen card for all eight workloads.

The first locked B200 control job, 1796479100, passed 8/8 and recorded 0.6809 mean SOL in the local evaluator. Batch 539 scored 0.5158 and was the weakest workload. The aggregate CUPTI kernel span was 7.6 µs. Jobs 1796479304 and 1796479569 also passed 8/8 at mean local SOL 0.6807 and 0.6805. Forge archived job 1796479100 as the device-time control. [Sanitized result](seed-baseline.json)

Preflight job 1796479064 reached the B200 and locked 1500/3996 MHz. It exited 2 because the leaderboard scaffold omitted `eval/ncu_probe.py`. The run continued through the native timing-only path. The operator's preparation script now includes the repository's shipped NCU probe for subsequent run snapshots.

After baseline measurement the KB leak lint stopped startup with code 8. It inferred `reference` from the generic upstream filename and matched two unrelated KB notes. The resumed run uses a byte-identical copy with an operator-specific basename. The student policy excludes the original and the copy. The existing lint passes with the specific filename, and the replay uses the measured baseline. Native run checkout commit `421e846` records the NCU probe and oracle setup.

On resume, probe job 1796479904 collected NCU counters under the shared lock. Environment job 1796480090 passed after almost 33 minutes of lock wait. The seed-specific NCU preflight, job 1796482064, reached Forge’s 1,980-second SSH deadline while waiting for the lock. Its log contains no benchmark execution. Forge then entered teacher distillation with the measured seed timing. This run retained its original one-hour configuration; subsequent run snapshots allow three hours because the shared lock wait counts against the local wall-clock budget.

The independent Codex teacher authored a valid v1 milestone on the measured baseline. It separates single-launch ownership and FP32 dataflow from memory-width/cache experiments and packed FP32 arithmetic. The native driver stopped at its expired budget before a student turn. [Teacher milestone](teacher-milestone-v1.md) · [Teacher turn](teacher-turn.json)

The continuation used a three-hour native-loop budget and reused the hardware-counter smoke and successful environment check for this same device and card. Its optional environment preflight was disabled for the continuation; candidate correctness, timing, and NCU jobs still go through Forge’s shared SSH lock. The independent student delivered commit `fc26d7d`. All four exact SM100 launch specializations compiled. Full-card job `1796484712` was queued when this checkpoint was recorded. [Student decision](student/turn-000.json) · [Compile evidence](student/target-compile-000.json)
