# Nsight Compute fallback on operator 021

Native stall-pricing job 1796497755 used the repaired profiler tooling from `8090dc3` on `nebius-b200-8` GPU 6. Its mode was `cmd:python3 notes/stall_price_run.py --pm`. The job locked the B200 at 1500 MHz SM and 3996 MHz memory.

Nsight Compute rejected `--section PmSampling_WarpStates` because this installation has no section matching that name. The repaired helper retried without PM sections. It collected and read `stallprice.ncu-repz`, pooled 181 PC samples from eight launches, and emitted a diagnostic bundle. The stall ledger requires 500 samples, so this run recorded `STALL-FAIL reason=too-few-samples`. The PM timeline remained unavailable for this invocation. The compressed-report discovery and import path worked on this card.

The primary locked CUPTI measurements and correctness results use a separate job. See [the validated repaired evaluation](gpu6-iter-5-repaired-timer-b200.json) and [its confirmation](gpu6-iter-5-repaired-confirmation-b200.json).
