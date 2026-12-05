# Four-warp singleton experiment

The independent student's D1.1 variant selects four warps for batch 1 and preserves the four output shards. The exact tested source is [submission.py](submission.py), native commit `5895df4ded2904e644728ece7da8d1cf4ed759a1`. The [patch](singleton-warps.patch) reproduces the source change from the previous archived alignment candidate. The native [teacher milestone](milestone.md) and [student decision](student-decision.json) record the allowed lever and the exact evaluation.

Locked development job `1796493946` on the assigned B200 GPU 2 passed and timed 7/7 at **0.6885 local SOL**, below the observed **0.786506** rank-10 cutoff. The exact #106629 control on that device scored **0.6879**. Both measured **5.2 µs** over the group and **3.0 µs** at batch 1 at reporting precision. Both ran the same frozen workload group with 1500/3996 MHz clock readback and cold-L2 CUPTI spans. The singleton change did not establish a repeatable gain. [Variant measurement](b200-gpu2-job-1796493946.json) · [Same-device control](../round-01-alignment/b200-gpu2-seed-job-1796493893.json)

Reproduce using an isolated copy of the native card with this exact source at `kernel.py` and Forge's locked `all` mode for the complete group.
