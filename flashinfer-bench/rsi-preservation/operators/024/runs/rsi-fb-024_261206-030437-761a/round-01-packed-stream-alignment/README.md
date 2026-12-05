# Packed streaming alignment predicate

The student combined the three alignment checks into one pointer-OR predicate and encoded the existing streaming stage count alongside the row and warp tile. The packed 32-byte memory operations and two FP32x2 square-accumulation chains were preserved. Native commit `39cb226f3a0ff4f7dfead86b94efe1c08e7787bd` contains the [exact source](submission.py). The [patch](packed-stream-alignment.patch) applies to the contiguous and strided short-row trial. [Student decision](student-decision.json)

The independent [teacher audit](../teacher-first-green-audit.json) added an issue-order and register live-set analysis to the [revised milestone](../teacher-milestone-v2.md). Before the student delivery, locked job `1796499162` passed all eight assertions in the [stream contract probe](m0-stream-contract-probe.py), including even and odd packed forms, the odd-tail canary, 32 registers, zero spills, and the expected PTX instructions. [Probe readings](b200-gpu2-stream-probe-job-1796499162.json)

Locked B200 GPU 2 job `1796499258` passed and timed **7/7** at **0.6870 local SOL** and **5.2 µs**. The repaired-card exact seed scored **0.6875** at **5.2 µs**. The trial shows no gain at the card's aggregate timing precision. It remains below the observed rank-10 cutoff of 0.786506. [Trial result](b200-gpu2-job-1796499258.json) · [Same-card seed](../b200-gpu2-seed-job-1796497492.json)

Replay the exact source through the repaired card's locked full-group `all` job on SM100 at verified 1500/3996 MHz clocks. Require cold-L2 CUPTI timing and numeric correctness for all seven workloads. Use both streaming sizes for packed-code verification.
