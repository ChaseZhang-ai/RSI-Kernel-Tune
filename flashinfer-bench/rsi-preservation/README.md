# FlashInfer RSI preservation snapshot

This snapshot preserves one RSI workspace per FlashInfer operator. Its index gives the archived rounds, source commits and official B200 export counts for each operator.

The [2026-12-08 operator handoffs](operator-handoffs-2026-12-08.md) link to the latest candidate code, measurements, failed trials, and next experiments on all 26 operator branches. The [B200 local replay notes](campaign/b200-local-replay.md) include workload-level timings and shared evaluator findings.

- `operators/NNN/current/` contains the current task source and B200 campaign context.
- `operators/NNN/runs/` contains native RSI milestones, student decisions, tests, notes, and saved workspace changes.
- `operators/NNN/commits/` contains source from locally recorded RSI commits.
- `operators/NNN/submissions/` contains exact candidate exports and their available B200 evidence.
- `campaign/` contains B200 constraints, collection reports and orchestration code.

This archive includes substantive rounds. Repeated startup attempts without work products are represented in the inspected round counts. The pod retains the complete runtime history and original workspaces.
