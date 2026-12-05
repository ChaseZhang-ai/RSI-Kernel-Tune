# Student iteration 0 after restart

On restart, Forge ran startup probes and opened student iteration 0 again. The earlier all-mode result remains archived under [student-i0](../student-i0/README.md). This attempt started from that candidate and changed the partition scratch constants and widened slot indexing before multiplication.

Forge job `1796499352` passed and timed all 38 workloads. The device geomean was 8.7 µs and the local SOL score was 0.9810. Forge recorded a correctness-phase `KEEP` for source commit `51b3732ebacb45a770a5a1654cf15496ead5939f`. The B200 score repeated at the seed's precision, so the warmstart remains the performance baseline. [Measured result](full-b200-result.json) · [Native student decision](native-student-decision.json)

The milestone's initial latency target equaled the board scoring-reference geomean. As a result Forge commenced its native parity confirmation at 8.7 µs. The local controller stopped before further confirmation jobs and allowed the existing job to finish. The coordinator applied a 5.187 µs native proxy derived from the measured seed and the modeled gap to rank 10. The original teacher milestone and the precise metadata amendment are archived. [Campaign threshold](../campaign-target.json) · [Milestone amendment](../campaign-target.patch)
