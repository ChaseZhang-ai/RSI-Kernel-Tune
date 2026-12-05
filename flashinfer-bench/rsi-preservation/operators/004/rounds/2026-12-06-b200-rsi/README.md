# Operator 004 B200 RSI round

Native run `rsi-fb-004_261205-221556-9d3f` completed initial distillation with an independent Codex teacher using `gpt-6.2-sol` at medium effort. The launcher recorded exit 0 and a clean refusal check. Forge accepted milestone v1 with zero schema violations and started a separate student turn using the same model and effort. The authored milestone SHA-256 is `47401ab9860e9f183fb89ea830e34b81f78d97efdb230daddbe0f2c6da476f31`.

The teacher proposed a single-launch dispatch with vector contraction for short M, CTA-local FP32 split-K for medium M, and a full-width descriptor GEMM for large M. The initial gate freezes layout, launch topology, numerical semantics, and bounded destination stores. The next phase prices stage depth separately for the split-K and descriptor routes. The teacher called out M=34 and neighboring cutoff and tail cases for mechanism checks, followed by all 25 workloads for acceptance. The guidance labels cross-compilation and compiler resource estimates separately from B200 measurements. This summary records the student-facing guidance. The teacher-only source remains in the run's declared oracle path.

Forge measured the declared eager PyTorch correctness implementation in jobs `1796484156`, `1796484729`, and `1796485330`. Its archived device geomean was **10.6 µs** over all 25 workloads using job `1796484156`. The [unchanged CUDA/Gluon warmstart](../2026-12-05-b200-preflight/warmstart-1796484336.json) provides the separate development performance baseline at **5.5 µs**, with all 25 validated. The architecture scoring reference and the task's target remained the card's published values.

## Student vector tail probe

The independent student implemented [a vector GEMV mechanism probe](vector_tail.py) in workspace commit `afb0b523407399bb615337ced3c4a097b802fb94`. It used one-hot weights, poisoned input padding and sentinel output rows at M=1, 5, and 6. It also checked the Triton IR for unmasked accesses on full tiles and masked accesses on the partial tile. Forge job `1796486452` printed `PROBE PASS max_diff=0.0` on B200 under the shared lock. The probe SHA-256 is `8670855207878b7c7a780b0829be678392eb82776c7f5f8177133d1bd08ac451`. This probe exercises a component and has no leaderboard latency or submission ID.

## Student split-K probe

The student's [CTA-local split-K probe](split_tail.py), workspace commit `f073e1375d95a4e6e12bdeac80c8eca744adc505`, tested M=34, 64, 93, 128, 289, and 952. Forge job `1796487394` passed both the exact-output and IR-lowering checks on B200. The compiler reported zero spills at all six presets, with 16–32 KiB shared memory and 40–94 registers per thread. The probe SHA-256 is `69a1c848a41bc602226c93ac0d06fad5d89ff696c36338b9fb7799398b94fde1`. The kernel still needs a complete standalone candidate and the 25-workload gate.

## D0.3 integrated scaffold

The student committed the [integrated vector and split-K routes](d03-scaffold.py) as `c8812c6bb937ea1192b5714c15684cfb5aab5ce5`. The standalone file hash is `78ef4943c8a5daffbfde5b942280a321dd3d3f5ef88bd17ba4b22cb6084b89cb`. Forge's [group job `1796487887`](d03-1796487887.json) passed and timed the first seven workloads, then reached the deliberate descriptor placeholder at M=16294. The candidate failed full-workload validation. On the timed prefix the warmstart was faster, including 3.5 vs 5.9 µs at M=34 and 9.0 vs 15.5 µs at M=952. The artifact records this scaffold decision and partial measurements. It was not promoted, staged, or officially submitted.

## Student descriptor-copy probe

The student's [descriptor-copy probe](descriptor_copy.py), workspace commit `939bf052de9b4a79b32a0fd4ce31d03a2efb97fe`, verified both TMA operand loads and zero-filled A tails at M=8828, 8832, 14915, 14976, and 16294. Forge job `1796489483` printed `PROBE PASS max_diff=0.0` on the locked B200. The probe also checked for paired TMA copy instructions in the generated PTX for both tile sizes. The source SHA-256 is `c28f1330f3c114db23389487a4d9b9201943fac6ece0bce482c7ce4b03670acd`. This probe measures descriptor-copy behavior independently of the accumulator and output epilogue.

## First run checkpoint

Forge reverted D0.3 after the failed group job. The student's next decision restored the complete one-launch graph, using the one-stage CTA-local FP32 split-K merge and a three-stage descriptor GEMM with masked FP16 output stores. The [restored scaffold](completed-scaffold.py) is workspace commit `0fd3a80c022a6731ba1df3e87f1b5273d72a6f01`, SHA-256 `7fb37f1a072346f3695a67dc67d3e00edac6ba7ad5419a64d6b4a0824df28312`. The run reached its budget after three recorded decisions, with zero `KEEP` decisions. The restored source reached `SCAFFOLD`, so its full-workload evaluation is still pending. The exact warmstart remains the validated baseline, and no candidate was staged for official evaluation.

## Full-workload comparison

[Standalone Forge job `1796490493`](completed-1796490493.json) replayed the archived restored source under the same locked B200 judge as the warmstart. It passed and timed **25/25** workloads at **8.0 µs** geomean, compared with **5.5 µs** for the warmstart. Every workload was slower at the evaluator's reported precision. The descriptor route completed M=14915 and M=16294 at 23.6 and 24.8 µs, versus 19.5 and 20.6 µs for the warmstart. This source was archived without promotion or an official queue entry. For the next round, keep the measured native routes and price one change to the large-M route while retaining full-workload coverage.

The supervisor allowed follow-up run `rsi-fb-004_261206-011847-d0b4`. That run starts from the verified CUDA/Gluon warmstart, includes the full B200 comparison in its frozen prior manifest, and reuses the separately measured eager PyTorch reference from the same card and machine. The earlier local controller was checkpointed after the slower scaffold result. Its already submitted smoke job `1796490833` retained its adoption record and continued under the shared lock. Only the follow-up native run remained active.

The preserved [dispatch and lowering smoke](m0_smoke.py), workspace commit `ddb9f6612bc9fa714379a64099828479ddd8fe19`, passed for 27 shapes in job `1796490833`. It checked one launch per call, grids, warp and stage counts, and compiler lowering. Its descriptor presets reported 147,504 and 196,656 bytes of shared memory, with zero spills. The full numerical and timing comparison remains job `1796490493`.

## Top-five campaign gate

At 01:30 China Standard Time on December 6, B200 v1.1 ranked submission `109403` fifth at **0.716743 SOL**. The local card reported **0.6539** for the fully timed warmstart and **0.5613** for the fully timed Triton scaffold. Neither qualifies at that cutoff. The active follow-up's independent agent turns receive the updated campaign endpoint and the local measurement summary, while its frozen task card retains the official judge and timing. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

## Top-ten campaign gate

At 01:42 China Standard Time on December 6, the campaign switched to top ten. The live non-reference tenth-place entry was submission `42406` at **0.712437 SOL** and 4.307 µs. The two full B200 measurements remain below the cutoff. No source was staged. The warmstart remains the measured seed for same-protocol comparisons. Future promotions require a repeatable gain. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

Holding the 19 smaller workloads at their warmstart timings, the six large workloads would need a mean local SOL of about 0.695, up from about 0.449. Using the published workload scoring constants, uniformly reaching that per-workload score would require about 7.0–11.0 µs across the six large workloads. Their measured warmstart medians were 14.4–20.6 µs. This is a planning sensitivity based on rounded local timings.

## Focused follow-up teacher

The independent teacher for `rsi-fb-004_261206-011847-d0b4` completed with exit 0 and a clean check using Codex `gpt-6.2-sol` at medium effort. Forge accepted the milestone with zero schema violations and started an independent student turn. Milestone SHA-256 `9925b802d5739ace4b9404512faffa86456abf3d3d6ba45af4a08fcc5ff14126`.

The milestone retains the strong native short and middle routes. It calls for a column-isolation probe on M=34 and M=64, then separate Gluon stage-depth comparisons of 4 versus 2 for the 64-row tile and 6 versus 3 for the 128-row tile. It holds the tile, roles, K rotation, grid, and epilogue constant during each comparison. It requires the complete locked-clock card and a repeatable timing gain before carrying a depth override forward. Compiler resource values and possible occupancy changes are hypotheses to check on B200. The current top-ten threshold is the campaign's staging gate.

The independent student submitted its [native column-isolation probe](variant25_columns.py) in workspace commit `a15be9868610394475231ab5f8626608086ce01e` with SHA-256 `653ce68ad796a467ce07b10edc2b4c6ae110ea12c23d6fb472c194d5a2b5bdc1`. The source's `prior/submission.py` and the exact warmstart contain byte-identical inline native CUDA. Forge job `1796493170` remained queued under the shared lock when the supervisor paused operator 004 for a dedicated GPU assignment. The local controller was checkpointed with the job adoption record intact. No new GPU work was started after the hold.

The supervisor assigned operator 004 to `nebius-b200-8`, GPU 4. The old job was blocked in `flock` and had not begun the benchmark, so the worker stopped that job through Forge before activating the new assignment. The resumed task rewrote its SSH delivery to GPU 4 and the common benchmark workdir. The exact warmstart was queued as job `1796493587` to establish the same-card comparison on the assigned GPU. The canceled old job supplied no probe result.

[Assigned-GPU warmstart job `1796493587`](assigned-warmstart-1796493587.json) passed and timed **25/25** with locked 1500/3996 MHz clocks and CUPTI kernel spans. It recorded **5.5 µs** geomean and **0.6551 local SOL**, close to the previous host's 0.6539. Use this same-device run as the comparison for new candidates. The unchanged warmstart remains below the campaign cutoff and has no new official evaluation ID.

The student revised the probe to alternate which half of each 16-column tile contributes on each output row. [The assigned-GPU probe](variant25_columns_assigned.py) ran exactly at workspace commit `d7ded104b8673a799bf6897515ecd07460e3bd4e`, SHA-256 `9361b068d8e237d3733e6f7229365cc5b65a2607c1a93caec87cf0d680de274b`. Forge job `1796493815` passed with maximum difference zero at M=34 and M=64. The proposed missing-column concern did not reproduce in this targeted test. The warmstart's native route remains the short- and middle-M baseline.

The student's [frozen licensed seed](frozen-licensed-seed.py) moves the existing large launch presets into a table and retains their original 4- and 6-stage settings. Exact workspace commit `4f645f3ef306127c0e91d3611fccb700204827ec` produced [GPU 4 job `1796493930`](frozen-licensed-1796493930.json). The full group passed and timed **25/25** at **5.5 µs** and **0.6549 local SOL**, versus **5.5 µs** and **0.6551** for the same-device warmstart. The refactor supplies a control for stage changes and shows no performance gain at the measured precision.

The independent teacher's M0 audit classified the outstanding evidence as G1 at D0.6. Forge accepted [the D0.7 addition](teacher-m0-audit.md) without milestone violations. It asks the student to certify both staged specializations on B200, including producer and consumer wait epochs, supply-ring wrap, output-slot reuse, and peak live non-accumulator state. The updated milestone SHA-256 is `9f072b97dad716dc3796a25ec238e8f3378379762e9cdd253d428d9d49eb21eb`. The source-derived payloads in the guidance are estimates pending the student's probe.

[The audit's profiler jobs](audit-profiler-jobs.json) show that ordinary NCU collection completed. The three optional stall-sampling jobs produced no report. The installed NCU rejected `PmSampling_WarpStates`, and the collection retry still returned no report. Forge proceeded with the audit using the evidence it had. This limitation supplies no measured stall attribution and has no effect on the full-card CUPTI timing.

The student's [schedule and output-slot reuse probe](staged_schedule.py) was committed at `efea0ae9f0a6b056c7163af1274cddac0b5cd79f` with SHA-256 `f2714abe2ba4c0290072e16acc47c5e056fc37b7844dfec124a1fb6c05b3f95f`. [GPU 4 job `1796494730`](staged-schedule-1796494730.txt) passed exactly at M=8828 and M=16294 on both the card grids and reduced grids that exercise reuse of each output slot. The same compiled image was used for both grids per preset. The compiler reports 196,852 and 196,884 bytes of shared allocation and zero spills for the respective 4- and 6-stage presets. The separate instrumented reuse runs observed up to three and five issues ahead of the corresponding wait. The timing of those instrumented launches and the PTX virtual live-range counts are diagnostic. Physical issue timing and register lifetimes for the uninstrumented card remain unmeasured.

The student recorded D0.7 at workspace commit `7c9a66e2044e7969d546217762938557c7a991a6`. Forge closed M0 using the unchanged control's existing run and the schedule probe. The M0 closure contains no new full-workload timing.

## Large 128-row stage trial

For D1.1 the student [reduced the 128-row Gluon supply ring from six to three stages](large-128-three-stage.py), keeping the 64-row, short and medium routes unchanged. Exact workspace commit `42612c4319a7f645876287877b706377f6d7f99f` and source SHA-256 `5de2c96340f23233da95df91bc9c92068e354cf1daadf19ea3da63094b958ab1` produced [GPU 4 job `1796494866`](large-128-three-stage-1796494866.json). The candidate passed and timed **25/25** at **5.8 µs** and **0.6387 local SOL**, compared with **5.5 µs** and **0.6551** for the exact warmstart under the same protocol. The five affected shapes regressed from **17.2–20.4 µs** to **22.8–26.0 µs**. M=8828, on the untouched four-stage preset, stayed at **14.2 µs**. Retain the six-stage preset. The result establishes the cost of reducing depth at this tile and grid. The optional stall profiler supplied no attribution.

## Large 64-row stage trial

The second D1.1 trial [reduced the 64-row Gluon supply ring from four to two stages](large-64-two-stage.py) and restored the 128-row preset to six stages, isolating the smaller tile. Exact workspace commit `4f6b4cbd62fd70cca144e4eca868a2c55cb75f45` and source SHA-256 `7cf006a1afeba92259e2484e36841e927ff253a3925c4eb648d385f02c15c34c` produced [GPU 4 job `1796495101`](large-64-two-stage-1796495101.json). The full card passed and timed **25/25** at **5.6 µs** and **0.6519 local SOL**. The only changed workload, M=8828, took **18.2 µs** versus **14.2 µs** for the same-device warmstart. The other five large workloads were within 0.1 µs of the warmstart. Keep the four-stage preset. Both isolated trials halved the supply-ring payload and regressed the affected large shapes at their original tile and launch grid. The exact warmstart remains the best measured seed for this round.

## Large-route K traversal

Forge's native meta loop recorded `REVERT_PATCH` for the previous patch because its best remained 5.5 µs. The independent teacher then proposed [D1.3](teacher-k-traversal.md), which compares the inherited CTA-dependent K offset with ascending K starting at zero under the original four- and six-stage presets. Forge accepted the patch with no milestone violations. Patched milestone SHA-256 `9c739cad2e2a793ac3781d1c47f6465ce9b6d777675bc0dcbd0c53912e52c387`. The trial holds ring epochs, tiling, grid, roles and the output drain fixed and asks the student to verify the changed producer sequence on B200. The live tenth-place cutoff remained **0.712437 SOL** when rechecked after the depth trials. [B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/213/B200)

## Campaign pause

The supervisor closed the gate for evaluator parity and reliability work while student iteration 5 was preparing the K-traversal probe. The controller and its student session stopped with no queued or executing operator 004 job. The native workspace retains its previous passing control and the paused probe draft. [The exact draft](staged-k-order-probe-paused.py) passed Python parsing. Its SHA-256 is `fa88bce739ee3efa2b499a3bcdf18fdb8b225a876fc0912f336f821571d87c75`. It has no GPU verdict, timing or submission. The warmstart remains the strongest full-card reading at **0.6551 local SOL**. No candidate entered the evaluator queue.

Optional stall sampling again failed with the same [NCU error and missing report](pm-sampling-1796495396.json) on job `1796495396`. The ordinary locked-clock CUPTI measurements and correctness checks completed on both stage candidates before the hold.
