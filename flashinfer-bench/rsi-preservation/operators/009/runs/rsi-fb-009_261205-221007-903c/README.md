# Operator 009 native source distillation setup

The repaired card's locked B200 Nsight Compute probe returned metrics in **1796479807**. The import check **1796480018** and NCU launch check **1796480465** passed. The first attempt stopped at `no_ref_baseline` before any new kernel turn because the generated leaderboard card did not supply a measured library reference for source distillation.

Forge's native baseline importer archived the full-card Nebius warmstart evaluation **1796479989** as the measured implementation reference. Its 25 workload names, locked clocks, exact source hash and CUPTI timing basis were checked against the frozen card before import. The official scoring baseline and the configured device-time target continue to come from the same task card. The source mode's oracle and admitted warmstart are byte-identical, so the operator uses the built-in exemption for oracle-derived generic KB tokens. Static KB lint and agent visibility checks still run.

The run was resumed through the supervisor after the blocked profiling preflight completed. The resume uses the original shared environment and shared GPU lock. No distinct candidate source or official evaluation was produced by this setup.
