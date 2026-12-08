# Blind FlashInfer-Bench campaign (branch `sol-bench-flashinfer-blind`)

Target: rank 1 on the public SOL-ExecBench **FlashInfer-Bench** leaderboard (B200), for each of
its 26 operators.

Constraint that shapes everything: the development host has **no B200** (an RTX 3060 only), so
local performance evaluation is unusable. The board's own evaluation is the only oracle: submit a
`submission.py`, read back the per-workload latency/baseline/speedup/S table, iterate.

Method: RSI-Kernel-Tune's own rules (milestone-first, one decision row at a time, gates,
always one step past the reference), with the gates closed on board evidence instead of a local
GPU job. 52 campaign folders, two agents each (one teacher, one student).

Layout — one directory per campaign folder, each self-contained and written only by its owner:

```
flashinfer-bench/blind/opNNN{a,b}/
  submission.py    current best kernel (byte-exact as submitted)
  BEST.json        score, submission id, sha256, history
  NOTES.md         what worked, what failed, why
  MILESTONE.md     the frozen M0 architecture, the measured model, the row log
```

The canonical per-operator files under `flashinfer-bench/<op>/submission.py` are the campaign's
starting seeds and are not overwritten here; the best blind-campaign kernels live beside them.
