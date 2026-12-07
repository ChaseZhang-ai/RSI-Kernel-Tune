# Operator 005 native B200 run

Run `sol-campaign-005_261205-215901-de1d` uses the [frozen task](task.toml), framework commit `a4b51e89aff931360875bb463206316e7c58df44`, and the exact warm start tied to official submission 106581. The warm-start SHA-256 is `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51`.

The SSH runner successfully acquired the shared GPU 0 lock and verified an NVIDIA B200 at SM 1500 MHz and memory 3996 MHz. The remote interpreter reported PyTorch 2.9.0 with CUDA 13.0 and Triton 3.5.0. CUPTI, CUDA bindings, NVRTC, and safetensors imported successfully. Plain Nsight Compute collected `gpu__time_active.sum` in job 1796479147. The runner’s job-environment check in job 1796479391 and its NCU launch preflight in job 1796479640 completed.

The original staged run, `sol-campaign-005_261205-214427-8ae2`, exposed two setup issues. Forge’s generated card lacked the existing `eval/ncu_probe.py`, and the loop governor rejected a zero-hour budget. The corrected card copies the repo’s probe and uses the archived one-hour, two-meta-round budget. The card’s correctness and timing paths use their original code.

The [M=1 NCU profile](ncu-wl0.json) recorded eight launches of the seed’s `gemv_direct<2>`. Its median active interval was 4.128 µs in the profiler, with 34 registers per thread and zero local-memory sectors. This is a representative-workload NCU diagnostic.

## Checkpoint during the supervisor hold

The separate Codex student session at iteration 0 reported `EXHAUSTED` because the milestone and decision ledger were empty. The kernel remained byte-identical to the warm start. The native driver entered teacher diagnostics and submitted its profiling jobs. The [optional stall report](ncu-compatibility.json) identifies the shared Nsight Compute format mismatch observed on job 1796479927.

The campaign supervisor held operator 005 while its two queued GPU jobs drained. Job 1796480090 is a full CUPTI test of the exact seed. Job 1796480182 is a teacher diagnostic on the live native run. This checkpoint precedes the first candidate and carries only preflight results.

## Partial seed run

After a long shared-lock wait, job 1796480090 passed six workloads and timed five before the SSH runner’s 1,980-second wall deadline. The [partial CUPTI record](seed-b200-partial.json) carries each observed workload result. The supervisor reopened with one active job, and the local coordinator resumed its native run.

## Teacher milestone

The independent Codex teacher diagnosed G1 at M0 and authored the accepted [milestone](milestone.md). It gives the student two foundation decisions. First qualify the exact destination-passing warm start on all workloads, then certify the seed’s fused reduction and writeback topology. The separate student session has started the first decision. The [role ledger](agent-turns.json) records the requested model and successful turns observed by this checkpoint.

The student implemented [D0.1’s probe](m0-smoke.py) and submitted it as locked job 1796482814. Its [decision record](student-smoke-decision.json) identifies the authored and Forge delivery commits. The kernel in the delivery still matches the exact warm-start hash. The probe’s scope is launch coverage.

## Student smoke result

Job 1796482814 returned `PROBE PASS` after launching and synchronizing every official workload and one strided, unaligned case. Its [result](seed-b200-smoke.json) records the captured counts separately from launch completion. Torch Profiler captured a single CUDA activity on each workload from wl1 through wl16 and zero activities on wl0. The independent [M=1 NCU result](ncu-wl0.json) observed the seed’s GEMV launch. The launch probe supplied no numerical error or board-style timing measurements.

## Full numerical seed qualification

Job 1796484489 evaluated decision D0.1 at delivery commit `91c4f84add5d0375b3a7fde6b8dfc2b737216a3d`. The byte-exact seed passed all 17 workloads on the shared B200 with a 7.3 µs CUPTI device geomean. The card calculated a local SOL estimate of 0.676800. The [full result](seed-b200-full.json) records each workload and the applied tolerance. The three TMA workloads at M=901, 11948, and 14104 had local SOL estimates of 0.4019, 0.3264, and 0.3326 respectively. Official result 106581 remains the historical board evidence for this source.

Forge recorded D0.1 as `KEEP` and classified the result as the first numerically correct checkpoint. The [student ledger](student-decisions.json) records the exact decision and commit. The native framework entered its foundation audit next.

The independent teacher’s [foundation audit](milestone-audit.md) added D0.3 to measure issue and wait order and segment register budgets on the clustered and tiled routes. The [teacher ledger](teacher-decisions.json) records the accepted patch. The loop reached its budget after accepting the patch and entered final confirmation of the seed. D0.2 and D0.3 remain open.

All three [confirmation replicates](seed-b200-confirmation.json) passed the 17-workload numerical gate. Their CUPTI geomeans were 7.3, 7.4, and 7.4 µs on one B200, with a median of 7.4 µs. Forge queued the separate correctness monitor afterward.

## Completed round

The [round outcome](round-outcome.json) records Forge’s budget stop and its separate correctness monitor. All nine applicable stress profiles passed, with zero alarms. The integer-edge profile was inapplicable. The approved seed is the confirmed source and matches the historical official submission byte for byte.

After the supervisor returned `run`, Forge resumed the same lineage from the accepted audit with one live native process. The continuation disables the optional stall ledger whose report format was incompatible. The concrete proof paths and the full-group correctness and CUPTI timing gates are intact.

## Top-five campaign checkpoint

The live B200 v1.1 ranked [snapshot](top-five-cutoff.json) gives a fifth-place cutoff of **0.734492 SOL**. The measured seed estimate is 0.6768, a local gap of 0.057692. Eligibility requires numerical correctness and time for every workload on distinct source. The dispatcher rechecks rank five before an official upload.

Student D0.2’s [Kineto probe](d0.2-kineto-probe.py) synchronized all workloads and observed one kernel on every case except the M=1 GEMV. Its count gate failed. The student switched to [direct CUPTI capture](d0.2-cupti-probe.py) on the same source hash and queued the retry. The [probe record](d0.2-probe.json) carries both exact delivery commits and job IDs.

The direct CUPTI retry in job 1796491756 passed. It captured exactly one kernel for every official workload and the strided case, with zero unassigned activities. D0.2 changed only the probe and notes. Forge kept it using D0.1’s existing timing for the same source and advanced to D0.3.

## Top-ten campaign checkpoint

Rank ten is **0.716581 SOL** on the [ranked B200 v1.1 snapshot](top-ten-cutoff.json). The confirmed seed’s 0.6768 local estimate is 0.039781 below the cutoff. All measured full-group deliveries in the resumed native lineage still use the seed digest. The comparison reference remains the three seed confirmations on the same B200. Score changes within measurement noise preserve that reference.

## Dedicated GPU migration

The Forge controller checkpointed D0.3 while old-host job 1796492664 waited for its shared lock. Forge stopped that queued job. The supervisor then activated the assigned B200 at GPU index 5, and the same native lineage resumed. The rewritten delivery metadata selected the assigned B200 at GPU index 5. Its first NCU preflight, job 1796493578, succeeded with the board’s clocks locked. The [migration record](gpu-migration.json) and the [D0.3 probe](d0.3-segment-probe.py) identify the exact tree and interrupted test.

On the dedicated B200, [seed job 1796493849](seed-b200-gpu5.json) passed and timed 17/17 at 7.3 µs CUPTI geomean. Its local SOL estimate was 0.6764. The auxiliary timer consistency subcheck reported a Python argument mismatch. The standard board-style CUPTI window produced all 17 timings. This seed measurement establishes a same-device comparison for later candidates.

The [D0.3 diagnostic](d0.3-segments.json) also passed on GPU 5 and recorded issue/wait and register evidence for the existing source. It did not change the candidate.

Forge kept D0.3 and closed M0 after [job 1796494022](seed-b200-gpu5-repeat.json) passed and timed 17/17 on GPU 5 at 7.4 µs. The two same-device seed runs differ by 0.1 µs. The [probe patch](d0.3-gpu5-probe.patch) applied with `git apply --unidiff-zero` to the archived initial D0.3 probe reproduces the exact revised test used for the passing scoped diagnostic. Both evaluations exercised the original seed.

## First optimization decision

After M0 closed, the independent teacher authored [D1.1](milestone-m1.md). It holds the descriptor path fixed and sweeps compiler-managed staging at M=901. The teacher requires evidence that staging actually changed, register and spill limits, paired B200 timing, and the full 17-workload correctness gate. The separate student turn took over the decision on GPU 5.

The [D1.1 stage sweep](d1-stage-sweep.json) on GPU 5 measured M=901 against depth 4 in five paired groups per setting. Depth 5 improved all five pairs, saving a median 2.320 µs versus a 0.255 µs noise allowance. Depths 2 and 3 regressed by paired medians of 37.248 and 8.864 µs. Each requested setting realized its reported staging depth and showed zero spill sectors. The [exact probe](d1-stage-probe.py) records compilation and timing. Whole-group qualification remains a separate measurement.

The five-stage [candidate](candidates/5f035bba2e6805ee6e2b71aa322d1ff08b050366e5238d3b7146185770a42ac3/submission.py) passed and timed all 17 workloads in job 1796494754. Its [full-group evidence](candidates/5f035bba2e6805ee6e2b71aa322d1ff08b050366e5238d3b7146185770a42ac3/measurement.json) records 7.3 µs CUPTI geomean and 0.6782 local SOL on GPU 5. At M=901 it measured 23.1 µs, versus 25.5 µs in both matched seed jobs. The full-group geomean remains within the seed’s 7.3–7.4 µs range. Retain the confirmed seed as the group baseline. The local score is below the live top-10 cutoff of 0.716581.

Both additional five-stage candidate confirmations used GPU 5 and passed and timed 17/17 at 7.3 µs. Forge kept D1.1 in its lineage and closed the first optimization gate. The confirmed full-group geomean still overlaps the exact seed range. The candidate and paired results remain available as evidence for the next teacher decisions.

After the student closed M1, the native teacher transaction returned `REVERT_PATCH` for no measurable full-group gain. Forge restored the seed workspace and prior milestone. The exact five-stage source, its repeated full-group readings, and the reproducible positive result at M=901 remain archived for a later combined change.

After the rollback, the teacher [opened a clustered-path experiment](milestone-m1-cluster.md). It asks the student to scope wait PCs to the exact compiled seed and move independent work ahead of a measured wait only when dependency and resource checks allow it. Paired timing and the full-group numerical gate determine acceptance.

The clustered patch reused the completed D1.1 and M1-gate labels from the reverted staging sweep. The student reported exhaustion at the seed checkpoint and the driver marked the new patch `HOLD_PATCH`. The [decision checkpoint](cluster-decision-checkpoint.json) records the conflict. There is no clustered candidate or new performance measurement from this patch.

## Campaign hold

Forge held the local controller for the campaign-wide pause and let the in-flight correctness monitor finish. Three end-of-round timing replicates on the exact five-stage source each passed and timed all 17 workloads at 7.3 µs. The detached correctness-monitor job 1796495687 finished successfully, with passing card results in all ten invocations. The driver’s final monitor review is pending on the held controller. The native patch remains reverted, and the candidate remains below the dispatch cutoff. The [checkpoint](campaign-pause.json) records zero active GPU jobs and the retained assignment.

After the hold cleared, Forge completed its monitor review for job 1796495687 with status `ok`. That run stopped at its meta budget. The new repaired-card run keeps this lineage’s evidence in this directory.
