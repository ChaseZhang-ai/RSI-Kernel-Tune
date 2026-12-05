# Default cache policy for streaming activation loads

The [student tested](student-decision.json) the default L1 policy for the streaming activation load in both large-batch specializations under D1.2 in the [independent teacher milestone](../round-04-34-row-warps/milestone.md). The student checked that the offline B200 PTX retained 32-byte accesses and the predicated odd-tail store. Native commit `3de0a82b6a0411d8ab0af2d2c1437c2add4b0fae` contains the [exact source](submission.py). The [patch](activation-cache.patch) applies to the eight-warp 34-row trial.

Locked B200 GPU 2 job `1796494822` passed and timed 7/7 workloads at **0.6888 local SOL** and **5.2 µs** across the group. The exact #106629 same-device seed scored **0.6879** at **5.2 µs**. The streaming workloads measured 25.3 and 20.4 µs, compared with 25.4 and 20.5 µs for the seed. The single measurement does not establish a repeatable gain and remains below the observed 0.786506 rank-10 cutoff. [Trial result](b200-gpu2-job-1796494822.json) · [Same-device control](../round-01-alignment/b200-gpu2-seed-job-1796493893.json)

Replay through the frozen card's locked full-group `all` job on B200 at verified 1500/3996 MHz clocks. Use the cold-L2 CUPTI device window and require full correctness and timing coverage. For a load-policy comparison, profile or inspect compiled device code on both large-batch specializations.
