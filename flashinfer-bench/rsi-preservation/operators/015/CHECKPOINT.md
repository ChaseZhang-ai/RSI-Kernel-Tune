# FlashInfer operator 015 research checkpoint

December 8, 2026 (Asia/Shanghai). Operator `015_gqa_paged_prefill_causal_h32_kv8_d128_ps1`, SOL kernel 224, B200 SM100. The campaign target is top ten on B200 v1.1. The last archived rank-10 snapshot was **0.988595 SOL** on December 6, 2026 (submission 107718). [Archived cutoff](runs/rsi-fb-015_261205-233720-beff/top-ten-cutoff.json) · [NVIDIA leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/224/B200)

## Measured results

All three full development runs below used the same repaired card, 38 workloads, cold-L2 CUPTI kernel spans, and B200 clocks locked at 1500 MHz SM and 3996 MHz memory.

| Forge job | Exact source and result | Correct and timed | Local mean SOL | Device geomean |
| --- | --- | --- | --- | --- |
| `1796497647` | [Warmstart](runs/rsi-fb-015_261205-233720-beff/warmstart-b200.py) · [Result](runs/rsi-fb-015_261206-030508-350c/repaired-b200-seed.json) | 38/38 | 0.9810 | 8.7 µs |
| `1796498853` | [Split scratch and FP32 recurrence variant](runs/rsi-fb-015_261206-030508-350c/student-i0/submission.py) · [Result](runs/rsi-fb-015_261206-030508-350c/student-i0/full-b200-result.json) | 38/38 | 0.9810 | 8.7 µs |
| `1796499352` | [Widened split indexing variant](runs/rsi-fb-015_261206-030508-350c/student-i0-resumed/submission.py) · [Result](runs/rsi-fb-015_261206-030508-350c/student-i0-resumed/full-b200-result.json) | 38/38 | 0.9810 | 8.7 µs |

The resumed trial's native `KEEP` records correctness. The warmstart remains the performance baseline. The paired `wl0` probe measured 4.0 → 3.9 µs, a 2.56% change inside its 3.52% noise floor. The scoped split dataflow probe passed on a late-page impulse and a synthetic partition tail. [Student decision](runs/rsi-fb-015_261206-030508-350c/student-i0-resumed/native-student-decision.json) · [Paired probe](runs/rsi-fb-015_261205-233720-beff/wl0-lever-pricing.json) · [Split probe](runs/rsi-fb-015_261206-030508-350c/student-i0/split-dataflow-result.json)

## Failed and interrupted evaluations

- Historical official evaluations 106734 and 107942 timed 37/38 and 35/38 workloads respectively. The missing workloads reported runtime errors. Both official archives have an empty verified SOL field. [106734](submissions/de8dde4acf322a94165b4528f6ee68c64782eaa6fbc59e96cfc46b05c3bb79d3/result.json) · [107942](submissions/ee474bbc64232b39b5f0bdc13612b4dc2c4b14d793072358e483ac55d4725c4e/result.json)
- Forge confirmation `1796499625` stopped after 11 correctness checks when the remote host closed the SSH connection (exit 255). The supervisor paused the lease and the controller checkpointed with zero jobs in flight. Job `1796499352` is the last complete measured trial. [Sanitized failure](runs/rsi-fb-015_261206-030508-350c/student-i0-resumed/confirmation-transport-failure.json)
- The first native milestone used the board scoring baseline as its stop threshold, which triggered an early parity confirmation. The active milestone uses a 5.187 µs **modeled proxy**. Submission qualification uses mean SOL. [Original teacher guidance](runs/rsi-fb-015_261206-030508-350c/teacher-milestone-v1.md) · [Target amendment](runs/rsi-fb-015_261206-030508-350c/campaign-target.patch)

## Untested hypotheses and handoff

1. Resume native run `rsi-fb-015_261206-030508-350c` once the supervisor permits work and the assigned B200 lease is verified. Keep the independent teacher and student roles. Use the repaired warmstart, the active milestone amendment, and the same full card and timing protocol.
2. Test empty-prefix store geometry and its dispatch cutoff first. Use `wl16` and `wl25` to isolate large output fills, and check `wl2`, `wl31`, `wl28`, and `wl7` for broader effects. Compare full and mixed tile correctness before timing. Next, test KV staging depth and split-KV width or worker budget on `wl37` with a fused-grouped control. These are hypotheses from the teacher guidance. The score-gap model estimates 0.988103 even if the six largest deficit rows alone reach their published SOL timings. [Workload analysis and model](runs/rsi-fb-015_261206-030508-350c/README.md#modeled-gap-to-rank-10)
3. Compare each distinct candidate with the warmstart. Require a repeatable gain and full correctness and timing. Refresh the official tenth-place cutoff. At or above it, replay the exact standalone bytes on the official evaluator stack before staging through the central dispatcher.

The December 8 sync consolidated the existing evidence. The most recent GPU work in this checkpoint was performed on December 6.
