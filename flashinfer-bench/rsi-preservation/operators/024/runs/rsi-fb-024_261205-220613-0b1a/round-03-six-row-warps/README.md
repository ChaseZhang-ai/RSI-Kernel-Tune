# Four-warp six-row tier

The student extended the four-warp configuration from batch 1 to batch 6 with four output shards. The [patch](six-row-warps.patch) applies to the previous singleton variant. Native commit `bdf46c3c44d2963f666b8e063fb4a789ca9cf97e` contains the [exact tested source](submission.py). The [student decision](student-decision.json) follows the small-route lever in the [independent teacher milestone](milestone.md).

Locked B200 GPU 2 job `1796494091` passed and timed all seven workloads at **0.6880 local SOL**. The exact #106629 same-device control scored **0.6879**. Both measured **5.2 µs** across the group and **2.7 µs** at batch 6 at the card's precision. The four-warp singleton-only variant measured 0.6885 under the same protocol. This trial does not establish a repeatable gain and remains below the observed 0.786506 rank-10 cutoff. [Trial result](b200-gpu2-job-1796494091.json) · [Same-device control](../round-01-alignment/b200-gpu2-seed-job-1796493893.json)

Replay the exact candidate through the same frozen card's locked full-group `all` job. That job includes the BF16 numeric gate for all seven workloads and cold-L2 CUPTI timing at the verified 1500/3996 MHz clocks.
