# Contiguous and strided short-row addressing

The [student decision](student-decision.json) specializes contiguous row addressing, keeps 64-bit offsets on the strided path and makes BF16 round-to-nearest-even explicit. Native commit `781840c4dc82446e84cb8e7bad2c8d5df4c4241e` contains the [exact source](submission.py). The [kernel patch](dense-stride-split.patch) applies to the exact #106629 warmstart. The student followed D0.1 and D0.2 of the [independent teacher milestone](../teacher-milestone-v1.md).

Locked B200 GPU 2 job `1796498451` passed and timed **7/7** at **0.6887 local SOL** and **5.2 µs**. The repaired-card seed scored **0.6875** at **5.2 µs**. This trial establishes no repeatable aggregate gain and remains below the 0.786506 rank-10 cutoff. [Trial result](b200-gpu2-job-1796498451.json) · [Same-card seed](../b200-gpu2-seed-job-1796497492.json)

The independent milestone used board baseline parity as the driver's stop. That would stop a seed-level result before optimization. After the student submitted this candidate, the coordinator restored the frozen task's **4.4 µs** timing threshold and the campaign's top-ten admission objective in the run-local milestone. The independent experiment choices and recorded evidence were preserved. [Exact run-local correction](coordinator-target-correction.patch)

Replay through the repaired card's locked full-group `all` job on SM100 at verified 1500/3996 MHz clocks. Require cold-L2 CUPTI timing and numeric correctness for all seven workloads. Use the [student's row contract probe](../m0-row-contract-probe.py) to exercise independent strided storage and check destination canaries.

The independent row contract probe also passed on this exact changed kernel in locked GPU 2 job `1796498541`, with `max_diff=0.0` and intact strided destination canaries. [Exact candidate probe evidence](b200-gpu2-stride-probe-job-1796498541.json)

The teacher's first-green audit collected a valid stall ledger for batch 16254 in locked job `1796498673`. The repaired fallback resolved all 1,061 PC samples. Its largest stall classes were long scoreboard (40.7%), short scoreboard (18%), and barriers (16.3%). Use this profile to prioritize hypotheses. Full-workload scores still come from the CUPTI timing jobs. [Scoped NCU evidence](b200-gpu2-wl4-profile-job-1796498673.json)
