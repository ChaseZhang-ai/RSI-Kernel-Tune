# Eight-warp 34-row tier

The [independent teacher diagnosis](teacher-diagnosis.json) aligned the final performance rung with the run's explicit device target. Optional stall jobs yielded no report, so the teacher used the available benchmark and structural evidence. The [updated milestone](milestone.md) preserves the existing small-route and cache-policy experiments.

The [student decision](student-decision.json) changes batch 34 from four warps to eight and retains the `(34, 4)` grid. Native commit `912438052876895d6c9e333362033dcf1e81e9b9` contains the [exact source](submission.py) and the [patch](34-row-warps.patch) applies to the six-row trial. The student observed an increase from 16 to 32 bytes of shared memory per CTA in its offline CC 10.0 compile comparison.

Locked B200 GPU 2 job `1796494680` passed and timed all seven workloads at **0.6867 local SOL**. The exact #106629 same-device seed scored **0.6879**, and the six-row parent scored **0.6880**. The trial and seed measured **5.2 µs** across the full group and **2.8 µs** at batch 34 at the card's precision. The trial establishes no repeatable gain and stays below the observed 0.786506 rank-10 cutoff. [Trial result](b200-gpu2-job-1796494680.json) · [Same-device control](../round-01-alignment/b200-gpu2-seed-job-1796493893.json)

Replay through the frozen card's locked full-group `all` job on B200 at verified 1500/3996 MHz clocks. Use the cold-L2 CUPTI device window and require numeric correctness and timing for all seven workloads. Scope any profiling intended to verify the changed launch to batch 34.
