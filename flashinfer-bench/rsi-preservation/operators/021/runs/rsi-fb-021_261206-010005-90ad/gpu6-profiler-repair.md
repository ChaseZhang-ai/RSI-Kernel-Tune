# Nsight Compute fallback on operator 021

Native stall-pricing job 1796497755 used the repaired profiler tooling from `8090dc3` on `nebius-b200-8` GPU 6. Its mode was `cmd:python3 notes/stall_price_run.py --pm`. The job locked the B200 at 1500 MHz SM and 3996 MHz memory.

Nsight Compute rejected `--section PmSampling_WarpStates` because this installation has no section matching that name. The repaired helper retried without PM sections. It collected and read `stallprice.ncu-repz`, pooled 181 PC samples from eight launches, and emitted a diagnostic bundle. The stall ledger requires 500 samples, so this run recorded `STALL-FAIL reason=too-few-samples`. The PM timeline remained unavailable for this invocation. The compressed-report discovery and import path worked on this card.

The primary locked CUPTI measurements and correctness results use a separate job. See [the validated repaired evaluation](gpu6-iter-5-repaired-timer-b200.json) and [its confirmation](gpu6-iter-5-repaired-confirmation-b200.json).

The workload-scoped native repeat (1796497953, `wl8`, batch 520,128) imported its compressed report and produced the stall ledger, segment ledger, and role-exposure reading for the D1.3 source. It collected 2,549 samples from `_rmsnorm_contiguous` with 98.9% ledger coverage. PRMT instructions accounted for 56.73% of sampled stalls, predominantly long scoreboard. This attributes sampled stalls to instruction sites and can reflect dependencies on earlier producers. The compiled stream already contains a packed `FMUL2` instruction. The PM sampling timeline continued to report the unavailable section.
