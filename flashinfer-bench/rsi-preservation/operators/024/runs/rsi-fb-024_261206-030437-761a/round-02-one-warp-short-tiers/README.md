# One warp per CTA for the short tiers

The [student tested](student-decision.json) a one-warp collective on all three contiguous short-batch dispatch tiers with the previous shard counts. The streaming path stayed at its prior configuration. Native commit `d376e366d9819de33a30b42b2e64d80feb2b3b8d` contains the [exact source](submission.py). The [patch](one-warp-short-tiers.patch) applies to the packed-stream alignment trial. D1.1 in the [independent teacher milestone](../teacher-milestone-v2.md) guided this comparison.

Locked B200 GPU 2 job `1796499393` passed and timed **7/7** at **0.6760 local SOL** and **5.4 µs**. The same-card exact seed scored **0.6875** at **5.2 µs**. All five short workloads slowed at the card's reporting precision compared with the previous source. The streaming timings stayed within 0.1 µs. Reducing coordination to one warp increased per-lane work enough to regress the affected workloads in this configuration. [Trial result](b200-gpu2-job-1796499393.json) · [Parent trial](../round-01-packed-stream-alignment/b200-gpu2-job-1796499258.json) · [Same-card seed](../b200-gpu2-seed-job-1796497492.json)

Replay through the repaired card's locked full-group `all` job on SM100 at verified 1500/3996 MHz clocks. Require cold-L2 CUPTI timing and numeric correctness on all seven workloads. Use a short-workload NCU job to verify the tested launch width.
