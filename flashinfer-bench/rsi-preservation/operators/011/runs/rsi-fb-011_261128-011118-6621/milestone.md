# Dense FP16 GEMM milestone

## 0. Problem statement and target

- Scope and signature come from `eval/leaderboard/problem.json` and `window.toml`. The numerical reference is the card's eager matmul.
- [MEASURED] The architecture timing anchor is the official B200 board's `T_b` device geomean, 0.07118616651002772 ms in `arch_baseline.json`. [MEASURED] The configured target is the card's board `t_sol_ms` geomean, rounded to the precision in the run configuration. The architecture verification anchor is the staged full-coverage seed, with a separate local diagnostic signature in the Worked Example.
- [MEASURED] Official B200 submission 107615 scored 0.405368 SOL with full coverage. The public leader is 1.0 SOL (submission 104656, `prior/baseline-b200.json`). Use the official SOL result and coverage for promotion and ranking. Use the RSI device reading for the configured stop check and local diagnostics. The timed call uses preallocated destination storage.
- [ESTIMATE] Hardware ceilings from `prior/HARDWARE.md` and the run policy are for SM100/SM100a B200. The development GPU is SM103. Model dense FP16 capacity at B200 = 1.0, with no Blackwell Ultra multiplier. On the B200, cap each CTA at 48 KiB default/static shared memory or 227 KiB total with opt-in, and each SM at 228 KiB shared memory, 65,536 32-bit registers, 512 TMEM columns, 64 warps, 2,048 threads, and 32 CTAs. Per CTA and thread limits are 1,024 threads and 255 registers per thread. Account for allocation rounding and all co-resident CTAs. Use at most 180,000,000,000 bytes HBM including the harness and native allocations with runtime headroom. Use single-CTA tiles. For persistent scheduling read `FK_TARGET_SMS`, clamp to the queried count, and use the queried count when the override is absent. [ESTIMATE] The B200 scheduling budget and local override are 148 SMs.

target_ms: 0.0395617509
target_window: device

## 1. Problem contract (Math Spec)

- With row-major FP16 inputs A[M,K] and B[N,K], each output C[m,n] is the FP16 result of the dot product of A[m,:] and B[n,:]. The card's reference computes `A @ B.T`.
- Preserve the destination-passing entry point `run(A, B, C)`, the card's shapes, strides, alignment, device and stream semantics. Write every valid output element to the supplied C and preserve the inputs.

## 2. Decision DAG + phase order

| Phase | Decisions in dependency order | Closing gate |
| --- | --- | --- |
| M0 | D0.1 → D0.2 and D0.3. Certify the staged seed's ABI, dispatch and resource topology. | M0-gate |
| M1 | D1.2 follows D0.3 and M0-gate. Test the declared N-width alternative for the single-M-tile persistent regime. | M1-gate |

## 3. Decision details

### D0.1 Destination passing and reduction ownership

- Action — Adopt the staged seed's single-owner output tiles, FP32 reductions with one final FP16 conversion, and direct writes to C.
- Purpose — Preserve the card ABI and numeric behavior with no extra GEMM pass or global partial-result workspace.
- Trigger condition — Establish the contract before certifying any launch path. [MEASURED] Submission 107615 is the full-coverage seed, confirmed by the staged source hash.
- Cost — Each owner keeps its FP32 accumulator live through the K reduction. Store traffic and the conversion occur at tile completion.
- Depends on — None.
- [VERIFY: correctness] The intact suite passes for all card workloads with the original destination and inputs.

### D0.2 Small-row dispatch and precision paths

- Action — Preserve the seed's row-shape dispatch among the row reduction, exact-row pointer GEMM, masked narrow-row pointer GEMM, and weight-first descriptor GEMM, using the seed launch parameters in the Worked Example.
- Purpose — Match parallel work to the row regime and preserve the direct exact-row repair that covers the failed workload.
- Trigger condition — Use the seed predicates on runtime row extent. [MEASURED] B200 submission 107479 reported 0.401863 SOL with a runtime error on the exact-row regression case. Submission 107615 covers that case through its exact-row pointer path.
- Cost — Separate specializations and launch footprints. The exact-row path relies on its row, stride, and alignment contract. The padded descriptor path bounds output writes to valid rows.
- Depends on — ⇐ D0.1.
- [SYNC: none] [GATHER: none] [PHASE: none]
- [VERIFY: correctness] Confirm the regression case's selected symbol and synchronized launch in the GPU probe, followed by its normal per-workload suite verdict.

### D0.3 Persistent resource-topology contract

- Action — Preserve the seed's warp-specialized persistent topology as one M0 contract covering shared-memory access atoms, cross-tile issue and wait order, and each segment's non-accumulator live set.
- Purpose — Overlap the next tile's operand supply with current-tile MMA, and overlap the preceding tile's drain with MMA in the other accumulator slot.
- Trigger condition — Apply whenever the selected dispatch is persistent. One paired operand stage feeds one consumer K slice. The Worked Example gives the seed starting depths and distinguishes the active D0.7 descriptor dispatch from the seed. [MEASURED, official B200 107615] The seed scored 0.405368 SOL with complete coverage. The audit identifies the corresponding persistent machine code and uses official B200 `T_b` in §0 for the device timing anchor.
- Cost — Paired operand rings and the FP16 drain slice occupy shared memory through the CTA. FP32 accumulation stays in alternating TMEM slots through MMA and drain. Bound the register working set per segment as listed in the Worked Example. Check the strictest co-residency limit with B200 allocation rounding. On a spill, check for duplicate readouts, bound the drain to the active slice, then shorten dead coordinates and pre-conversion values. If the spill persists, report the segment, observed peak and spill count for review.
- Depends on — ⇐ D0.1.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- [VERIFY: correctness] Require a GPU probe verdict for the launch resources, paired stage and slot handoffs through wrap, and bounded stores. Match event records and compiled liveness by role and segment. Apply the Worked Example caps to a source-matched specialization and toolchain. Confirm each additional persistent specialization before treating the sampled bounds as applicable.

**Intermediate consumption-path ledger** — None. Every MMA takes external A and B. The following shared buffers are endorsed by the external operand, terminal store and synchronization paths.

| Shared buffer | Write-side → read-side access atoms | Lifetime |
| --- | --- | --- |
| A ring | [MEASURED, seed profile job 1795828915 and archived seed SASS] TMA bulk `UTMALDG.2D` → SM100 FP16 shared-descriptor `UTCHMMA` | Reuse after MMA retires the previous occupant of the paired stage. |
| B ring | [MEASURED, seed profile job 1795828915 and archived seed SASS] TMA bulk `UTMALDG.2D` → SM100 FP16 shared-descriptor `UTCHMMA` | Shares the A stage's lifetime and ready handoff. The descriptor view carries the B transpose. |
| C drain slice | [MEASURED, seed profile job 1795828915 and archived seed SASS] FP16 `STS.128` → TMA bulk `UTMASTG.2D`, fed by width-specific `LDTM` readout and conversion | Retain the shared slice until the store retires its read. Keep one active register slice during the drain. |
| Stage ready/free and slot done/released state | [MEASURED, archived seed GPU probe] TMA and MMA completions plus drain arrival → role-local waits | The prior occupant of the stage or slot owns its reuse signal. |

| Segment | Issue order and wait target [MEASURED, archived GB300 seed probe and disassembly] | Coexisting fragments and bound |
| --- | --- | --- |
| Supply and ring wrap | The measured prologue prefills the starting ring before the first ready wait passes. Carry the ring cursor across tiles. Each free wait targets MMA retirement of the stage's previous occupant, which can be from the preceding tile at a boundary. Issue A then B for the same ready handoff. The next tile's first pair can issue during current-tile MMA. | Operand pairs reside in shared stages. Descriptors, coordinates and handoff state use the supply cap. |
| MMA and slot rotation | The initial slot use has a permit. Later reuse waits for the previous tile assigned to that slot to release it. Each ready wait targets the current tile's matching K slice, which can have been issued during the previous tile. Retirement frees the corresponding stage. The last chain signals tile done. MMA can proceed on the other slot during the preceding tile's drain. | The current pair is in shared memory. Current FP32 accumulation and the preceding result occupy separate TMEM slots. Descriptors, addresses, indices and handoff state use the MMA cap. |
| Drain entry | Wait on the final MMA chain for the exact tile being drained. The adjacent tile may already issue MMA in the other slot. | The completed result stays in TMEM. Coordinates, descriptor and handoff state use the drain-entry cap. |
| Slice conversion and store | Complete the active TMEM read before converting to packed FP16. End each upstream FP32 value's live range at conversion. Shared staging waits for the previous TMA store's read to retire. On a later tile's first slice, that wait targets the preceding tile's final store. A next-slice read may issue after the current slice is staged, including before the current slice's TMA store issues. | One active slice's FP32 and packed FP16 values plus address and handoff state use the cap for that slice width. An earlier slice may still reside in shared memory. |
| Release and exit | Release the tile's slot after staging its final slice and issuing the store. The store can still read shared memory after release. Retire that read before shared-buffer reuse or CTA exit. | Final store data is in shared memory. Handoff and next-tile index state use the release/exit cap. |

### M0-gate

- **Smoke prerequisite.** Obtain a passing whole-machine smoke certificate on the judged tree before submitting this standalone gate. Lower, launch and synchronize each production dispatch across the card. Log the selected kernel on the regression workloads in the Worked Example.
- **Coverage and correctness.** Pass §5 over the full group. Report the device geomean against the official B200 `T_b` in §0 using the matched window. The M0 verdict checks correctness and architecture conformance.
- **Mechanism-verification line** [VERIFY: correctness] Record a passing source-matched GPU probe for D0.3 and dispatch. Check expected entry selection, the B200-safe compiled launch and memory footprint, access atoms, both positive overlap windows, stage and slot wait targets across wraps, bounded stores and the non-accumulator bounds. Include a CTA that reuses its first accumulator slot and a partial row tile. Record disassembly and liveness as probe evidence. A wrong dispatch, wrong atom or wait target, empty overlap window, spill, or exceeded checked segment bound fails conformance.
- **Tensor overlap backstop** [VERIFY: ncu-direct] When NCU is available, require `tensor_pct` at or above the Worked Example's local seed floor in the same diagnostic window. With NCU unavailable, require the direct probe's positive overlap verdict. The floor allows profile spread and catches a material loss of tensor activity.
- **Sync attribution** [VERIFY: ncu-direct] Use `stall_barrier` and `stall_long_sb` from the matched local seed diagnostic to investigate changes in wait placement. Use the direct handoff probe for acceptance.

### D1.2 N-grid wave utilization

- Action — Compare the smaller declared N tile with the seed in the single-M-tile persistent regime on an independent variant of the full-coverage seed. Keep the persistent cap, row and K tiles, buffer ownership, ring depth, accumulator slot count and store slice width at their seed settings.
- Purpose — Give the first persistent work wave enough N tiles to engage every B200 SM and test whether this offsets the remaining tiles and increased A feed.
- Trigger condition — The seed uses fewer CTAs than the B200 cap for this regime and the narrower legal N tile can fill the cap. [MEASURED] B200 submission 107615 leaves a gap to the 1.0 leader. Submission 107742 tested ring depth in a different row regime. Use the seed tree independently for this experiment.
- Cost — More output tiles, more tile handoffs, and more A tile requests. The remaining work can lengthen the tail. B tiles cover the same total N extent. Calculate effective residency with the smaller shared-memory and TMEM footprints, then check compiled resources on SM100 and local launch compatibility. The one-CTA-per-SM bound and exact cost arithmetic are in the Worked Example.
- Depends on — ⇐ D0.3.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]

### M1-gate

- **Coverage and correctness.** Pass §5 on the full group independently of the ring-depth trial. Recheck `wl24` and both sides of the modified dispatch regime with the same card.
- **Mechanism-verification line** [VERIFY: correctness] Record the seed and candidate's actual launch grid from the GPU probe or `grid_size` profiler reading at both targeted boundary cases. The candidate grid must reach the effective SM cap and assign every tile once, with the grid delta and second assignments as calculated in the Worked Example. Confirm the dispatch outside the regime and the compiled SM100 resource bounds. Missing grid expansion or a resource violation falsifies the implementation.
- **Performance and promotion.** Record the full-group RSI device geomean versus the [MEASURED] B200 board anchor of 0.07118616651002772 ms and the configured target in §0 as diagnostic context. [ESTIMATE] On official B200, the affected workloads' geometric mean of latency divided by their per-workload `T_b` should fall relative to the seed, where per-workload readings are available. Require full coverage and an official score improvement over the [MEASURED] seed SOL of 0.405368 for promotion. Retain the seed if the official result fails coverage or fails to improve. File the local correctness and mechanism results for the candidate while the official evaluation is pending.

**Gate rulings for M0 and M1**

- **PASS** — Record the satisfied line and its [MEASURED, job] evidence in one line. Attribute a performance pass with a mechanism miss before closing the gate.
- **DEFERRED** — For an eligible performance line, require a measured pass by the reference in the same resource envelope, measured nonresponse to the gate's own levers with an explanation, and a named receiving gate with a falsification experiment. If the receiving change leaves the metric unchanged, give a final PASS or INFEASIBLE ruling. Correctness and structural conformance require closure at their own gate.
- **INFEASIBLE** — Apply the evidence and stop procedure in §6. The final structural gate must close every deferred item or give that ruling.
- **N/A** — Remove a line when its structural inapplicability is discovered at runtime and record the reason.

## 4. Known dead ends

- [MEASURED, active student trajectory] The first local KEEP is D0.7. A separate M0 architecture verdict has yet to be recorded.
- [MEASURED] The campaign record for B200 submission 107479 identifies the `wl24` launch failure. Retest this workload explicitly if the exact-row dispatch or its prerequisites change. Its passing replacement is the staged 107615 seed.

## 5. Global correctness / performance gate

- [MEASURED] Use the checked-in SOL-ExecBench card protocol and full workload group. `eval/leaderboard.py` and the workload records specify absolute and relative tolerances of 0.01 with at least 0.99 of elements satisfying `|C - ref| ≤ atol + rtol × |ref|` on each judged output. Preserve sanity, integrity, and input checks.
- For timing, preserve the supplied DPS window, input generation, and per-workload timing protocol. Use the group device-time geomean for the RSI target and the official B200 SOL/coverage result for campaign ranking.
- Diagnose a failed grid check through row/N tile counts and the effective SM cap. Diagnose a resource failure through rounded shared-memory and TMEM reservations, CTA threads and rounded register allocation. Diagnose an overlap miss through ready/free and done/released waits. Diagnostically compare local-memory sectors against the seed's spill-free profile. If the grid is correct and official latency rises, check tail assignment and repeated A feed before reconsidering the hypothesis.

## 6. Rules

- Deliver after dependency closure. The staged source already contains the M0 decisions, so certify it and record verified decisions under their IDs. Each gate is a separate row. Before first green, substeps use compile and probe self-checks and are recorded NEUTRAL. After green, record each measured delivery or same-tree reuse, then settle phase acceptance at the closing gate. A multi-decision delivery uses joined IDs and records shared resources and knobs. A revert applies to that recorded combination as a unit.
- Smoke each newly introduced high-risk mechanism individually. If the same delivery bundle fails whole-machine twice in a row, unbundle it and smoke the failing paths separately. If a conservative replacement is needed in response to those failures, record the placeholder and its restoration in the ledger. Clear the placeholder ledger before closing the relevant gate.
- Label measured numbers with their job or input artifact and label resource calculations and predictions [ESTIMATE]. Read the latest official result and pending trials in `prior/B200_CAMPAIGN.json` before delivery. Preserve the fastest confirmed full-coverage B200 seed while the coordinator evaluates distinct correct candidates.
- Allowed reads are the staged `kernel.py`, the supplied `prior/` inputs subject to license, card and harness files, this milestone, and the hardware KB. Use only the current Git branch. Use public references for mechanisms in your own words, with GPU certification for KB examples. The disclosure audit rejects original or equivalent optimized bodies from reference-source paths, other branches or online sources. Keep kernel bodies in the implementation and hardware-interface recipes in the KB.
- For INFEASIBLE, supply a metric-by-metric reference comparison within the same resource envelope and a reachability counter-proof. [ESTIMATE] The driver requires a proven floor above 1.20× the target and a BLOCKED finding. The meta diagnosis is the stop channel.

**Tightness rules for performance metric lines**

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- [MEASURED] The run's card lists 43 workloads, `wl0`–`wl42`, with N = 28,672 and K = 4,096. Use each card-supplied M. The 107615 artifact SHA-256 is `de19cd42c6a4fc66805bf17441f133f9887ebbb7d5481f53e3d7e95631ce8eb5`, matching the staged `kernel.py`.
- [MEASURED] `wl24` has M = 64 and UUID `995bbfe6-34a2-423d-8539-daa8bfa84483`. Submission 107479 returned `RUNTIME_ERROR` on it at 42/43 timed. Submission 107615 timed 43/43. Reproduce the card's contiguous FP16 A[64,4096], B[28672,4096], and C[64,28672] with the original allocation/shift rules. Expect the exact-row pointer GEMM with a 64×64×64 tile, 4 warps and 4 stages, then synchronize and retain the normal correctness verdict.

| Full-coverage seed dispatch | Parameters from staged source [ESTIMATE] for GPU conformance |
| --- | --- |
| M = 1 | Direct GEMV, 4 output columns per CTA, 4 warps, FP32 reduction. |
| M = 16 | Exact-row pointer GEMM, 16×64×128, 4 warps, 1 stage. |
| M = 64 | Exact-row pointer GEMM, 64×64×64, 4 warps, 4 stages. |
| 1 < M < 16 | Masked-row pointer GEMM, 16×64×128, 2 warps, 4 stages. |
| 16 < M < 64 | Weight-first descriptor GEMM, padded M tile 32 or 64, N tile 64, 4 warps. Starting K tile and stages are 128 and 3 for the smaller pad, 64 and 4 for the larger pad. |
| 64 < M ≤ 128 | Persistent N tile 256, operand stages 4, store slice 64, M group 8. |
| 128 < M ≤ 256 | Persistent N tile 128, operand stages 6, store slice 64, M group 8. Submission 107742 tested 4 stages here on a separate tree. |
| 256 < M ≤ 1024 | Persistent N tile 256, operand stages 4, store slice 64, M group 8. |
| 1024 < M ≤ 4095 | Persistent N tile 256, operand stages 4, store slice 32, M group 24. |
| M > 4095 | Persistent N tile 256, operand stages 4, store slice 32, M group 16. |

- [ESTIMATE] Common persistent parameters are M tile 128, K tile 64, a 4-warp drain partition plus one load warp and one MMA warp, and two FP32 TMEM slots. The compiled launch can round up the physical warp count. Use the seed's grouped-M assignment and the capped output-tile count for the persistent grid. Pre-stage up to the ring depth without overrunning the ready/free capacity. The compute wait targets the current K slice. The producer's reuse wait targets retirement of the previous occupant of that stage. The TMEM reuse wait targets the previous tile in that slot. The drain waits for the tile it is storing and waits for the prior shared-store operation before reusing the drain slice.
- [ESTIMATE] The explicit persistent shared payload is `stages × (128 + B_N) × 64 × 2 + 128 × store_width × 2 + (2 × stages + 4) × 8` bytes plus compiler/runtime overhead and rounding. M0 seed payload is at most 213,120 bytes, with two slots using nominally `2 × B_N` TMEM columns. Use `wl39` (M = 2,053) to exercise reuse of an accumulator slot and a partial row tile in the same launch. [MEASURED, job 1795823241] The staged seed's local representative `wl0` (M = 256) profile shows a 148-CTA grid, 256 threads/CTA, 213,124 dynamic and 0 static shared bytes/CTA, 0 local-memory sectors, and median tensor active 38.935%. This is an SM103 diagnostic signature for conformance to the staged seed. The B200 board baseline contains no NCU signature.
- [ESTIMATE] D1.2 changes only `B_N` from 256 to 128 at 64 < M ≤ 128, covering `wl16`–`wl23` and `wl38`. There is one M tile. The N tile count moves from 112 to 224 and the capped grid from 112 to 148, or about 76% to 100% of B200 SM count in the opening wave. The last 76 tiles are second assignments to 76 persistent CTAs. The extra 112 A-tile requests each cover a nominal 128 × 4,096 FP16 elements across the K loop, or 112 MiB of aggregate operand payload before padding removal and cache effects. Check `wl38` at M = 70 and `wl16` at M = 128, and the first neighboring cases `wl24` and `wl15`.
- [ESTIMATE] D1.2 has 147,552 bytes of explicit shared payload and nominally 256 TMEM columns for both slots. Require compiled rounded shared memory of at least the payload and at most 227 KiB per CTA with opt-in, and no more than 512 TMEM columns per SM including allocation rounding. Shared memory alone allows at most one such CTA to reside per SM. Confirm the actual SM100 register, warp and thread allocation fits §0 and that SM103 executes the same dispatch under the B200 cap.

**D0.3 seed schedule and live-set evidence**

- [MEASURED, official B200 `arch_baseline.json`] `T_b` is 0.07118616651002772 ms over the 43-workload device kernel span. `window.toml` defines one call with A and B in and C out. The official anchor supplies timing. The local seed supplies the NCU, access-atom and schedule evidence.
- [MEASURED, GB300 jobs 1795828915 and 1795829301] The `wl0` seed and D0.7 checkpoint respectively read `tensor_pct` 39.025% and 39.72%, `stall_barrier` 9.54 and 9.39, and `stall_long_sb` 22.92 and 22.48 in NCU ratio units. Both had 213,124 dynamic shared bytes per CTA and zero local load/store spill sectors. [ESTIMATE] The diagnostic tensor overlap floor is 35.12%, 90% of the matched seed. The audit confirms identical `wl0` persistent instruction bytes for the staged seed and D0.7 in SM100a and SM103 compile checks. The dense SM100a path uses `tcgen05.mma.cta_group::1.kind::f16`, FP32 TMEM accumulation, and 256 TMEM columns for that specialization. [M0 finish audit](student/notes/m0-finish-audit.md)
- [MEASURED, archived GB300 seed GPU probe] The trace matches the uninstrumented seed output on `wl0`, `wl16` and `wl39`. The respective prologues issued 6, 4 and 4 paired loads before the first ready wait passed. The stage cursor continued across the 64 K slices per tile. With the 6-stage ring, the first pair of tile ordinal 1 reuses the stage of slice 58 in tile ordinal 0. The first MMA of tile ordinal 2 waits for tile ordinal 0's slot release. Ordinals start at zero. [MEASURED, job 1795823991] The `wl39` probe passed across slot wrap with bounded stores on a partial row tile.
- [MEASURED, archived GB300 seed GPU probe] For multi-tile `wl0` and `wl39`, the next tile's paired-load issue led the previous tile's final ready-wait passage by 352–1,152 ns across the first two tile boundaries on CTA 0 in three repeats. The earlier tile's done-to-release interval overlapped the adjacent tile's first-to-last MMA issue interval by 224–6,048 ns. Gate on the order and positive overlap. The durations describe the instrumented seed.
- [MEASURED, archived seed SASS and liveness log] The 64-column and 32-column drain specializations use `LDTM.x64` and `LDTM.x32` respectively. The table gives the maxima of live 32-bit words in the uninstrumented binaries for `wl0`, `wl16`, and `wl37`–`wl41`. These are segment bounds for code with matching live ranges. Apply the B200 allocation ceilings in §0 to compiled resources.

| Segment | General words per lane [MEASURED] | Uniform words per warp [MEASURED] |
| --- | ---: | ---: |
| Supply and free wait | 5 | 23 |
| MMA and release/ready waits | 4 | 40 |
| Drain entry and done wait | 21 | 10 |
| 64-column conversion and store | 87 | 16 |
| 32-column conversion and store | 48 | 16 |
| Slot release and final retirement | 14 | 7 |

- [MEASURED, active D0.7 trajectory and audit] The active checkpoint uses the weight-first descriptor path for 64 < M ≤ 128, with a 128×128×64 tile, 4 warps and 3 stages. Qualify that path independently of persistent ring conformance. The staged 107615 seed used the persistent launch in that regime, which remains the comparison tree for D1.2.
- [MEASURED, latest official B200 submission 107823 and card] At 0.356364 SOL and 39/43 timed, `RUNTIME_ERROR` was reported on `wl23` (M = 72, `1342dfbf-6c83-478b-b221-fc6432fec7a3`), `wl33` (M = 2, `bd3fe06b-2d0d-418b-9f5b-6bc0f6663295`), `wl36` (M = 35, `2bf902f9-da1a-44de-b0e2-7941bef4b717`) and `wl38` (M = 70, `4c7c227f-3c0f-44eb-8e62-6f0fd507f276`). Reproduce the card inputs and record dispatch, synchronized completion and per-case correctness. Check the descriptor launches on `wl23`/`wl38` on the active checkpoint, the masked pointer launch on `wl33`, and the 64-row padded descriptor launch on `wl36`. Treat persistent conformance as a separate check.
- [MEASURED, official B200 submissions 107742 and 107479] Recheck the exact-row pointer dispatch independently on `wl30` (M = 16, `787cce2f-8971-4c13-94a7-860e15cc5f3a`) and `wl24` (M = 64, UUID above). These returned `RUNTIME_ERROR` in trials at 0.37266 and 0.401863 SOL respectively, each with 42/43 timed. Both passed in local job 1795829091. The B200 promotion comparison remains full-coverage seed 107615.
