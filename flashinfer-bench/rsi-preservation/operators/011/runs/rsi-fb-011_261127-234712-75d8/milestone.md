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
| M2 | D2.1 follows D0.3 and closes the schedule and live-set evidence for its M0 seed. | M2-gate |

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

### D0.3 Persistent resource topology and starting schedule

- Action — Preserve the seed's persistent, warp-specialized TMA and SM100 FP16 tensor MMA architecture, its shared operand rings, alternating FP32 TMEM slots and sliced shared-memory drain. Use the seed parameters for M0 and reserve the N-width domain in the Worked Example for D1.2.
- Purpose — Let the producer supply later K slices while the current slice is consumed, and let the drain retire a previous tile while the consumer works on the other slot.
- Trigger condition — Use the persistent row regime in the Worked Example. One shared ring stage holds both operands for one consumer K slice. Use the M0 seed depth for each regime.
- Cost — Operand rings and the FP16 drain tile occupy shared memory throughout the CTA. FP32 slots stay live in TMEM through consumption and drain. Both seed and D1.2 retain a single-CTA work tile and must pass compiled resource checks.
- Depends on — ⇐ D0.1.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- [VERIFY: correctness] A GPU mechanism probe checks the launch footprint and the ready/free and done/released boundaries across wraps using cyclic multi-tile assignments. Use a case in which a CTA reuses its first accumulator slot. Compare the consecutive assigned tiles with the card reference and check the bounded output stores on a partial row tile.

| Shared buffer | Writer → reader | Lifetime and ruling |
| --- | --- | --- |
| A and B operand rings | TMA bulk load → tensor-MMA shared descriptor | From stage ready to consumer retirement. B's mathematical transpose is represented by the MMA operand view. [ESTIMATE] Access families transcribed from the staged seed. |
| C drain slice | TMEM-to-register slice and FP16 shared store → TMA bulk store | Retained through store retirement before reuse. FP32-to-FP16 conversion limits the register live set to the active drain slice. [ESTIMATE] Access families transcribed from the staged seed. |
| Operand ready/free and slot done/released state | Producer, consumer and drain handoffs | Shared barrier state per stage or live slot. The next use waits for the prior use of that same stage or slot to retire. [ESTIMATE] State inventory transcribed from the staged seed. |

Intermediate consumption-path ledger — None. No MMA-produced tensor becomes an operand of a later MMA. The operand rings feed external A and B, and the C slice feeds the terminal store.

Live-set contract — In the supply segment, operand slices remain in the shared ring and producer registers hold descriptor, address and handoff state. In the compute segment, operands are shared and the FP32 result stays in its TMEM slot. In the drain segment, keep at most one active output slice per CTA in registers before shared staging, plus address and handoff state. The compute-side slot can hold the current tile while the done slot drains. Keep full accumulator tiles out of registers and end the upstream slice's live range at conversion. Compiler register allocations are report evidence. For spills, check repeated slice materialization and dead live ranges before escalating a topology mismatch to meta.

### M0-gate

- **Smoke prerequisite.** Obtain a passing whole-machine smoke certificate on the staged tree before submitting this standalone gate. Lower, launch and synchronize each production dispatch at all card workloads. Log the selected kernel and a successful synchronized `wl24` launch in the same job. Smoke checks launch completion. The full gate checks output values.
- **Coverage and correctness.** Pass §5 over the full group, including the exact-row regression workload identified in the Worked Example.
- **Mechanism-verification line** [VERIFY: correctness] The dispatch probe must show the seed's exact-row pointer GEMM on `wl24` and the persistent kernel on the adjacent one-M-tile regime. Check the persistent launch dimensions and compiled operand-ring plus drain/TMEM footprint against the seed and the Worked Example envelope. Require the D0.3 wrap and bounded-store probe to pass. A coincidental numerical pass with the wrong dispatch or a missing handoff fails conformance.
- **Sync attribution** [VERIFY: ncu-direct] Compare `stall_barrier` with the same-tree GB300 seed diagnostic at the Worked Example's profile workload when the card's NCU path is accessible. [MEASURED, job 1795823241] The seed median is 9.515 in the NCU ratio units. [ESTIMATE] Above 11.894 (1.25× median), inspect wait targets and overlap. The direct handoff probe carries sync acceptance. Use the measured tensor activity and spill counters in the Worked Example as overlap and resource diagnostics.

### D1.2 N-grid wave utilization

- Action — Compare the smaller declared N tile with the seed in the single-M-tile persistent regime on an independent variant of the full-coverage seed. Keep the persistent cap, row and K tiles, buffer ownership, ring depth, accumulator slot count and store slice width at their seed settings.
- Purpose — Give the first persistent work wave enough N tiles to engage every B200 SM and test whether this offsets the remaining tiles and increased A feed.
- Trigger condition — The seed uses fewer CTAs than the B200 cap for this regime and the narrower legal N tile can fill the cap. [MEASURED] B200 submission 107615 leaves a gap to the 1.0 leader. Pending submission 107742 changes ring depth in a different row regime. Use the seed tree independently for this experiment.
- Cost — More output tiles, more tile handoffs, and more A tile requests. The remaining work can lengthen the tail. B tiles cover the same total N extent. Calculate effective residency with the smaller shared-memory and TMEM footprints, then check compiled resources on SM100 and local launch compatibility. The one-CTA-per-SM bound and exact cost arithmetic are in the Worked Example.
- Depends on — ⇐ D0.3.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]

### M1-gate

- **Coverage and correctness.** Pass §5 on the full group independently of the pending ring-depth trial. Recheck `wl24` and both sides of the modified dispatch regime with the same card.
- **Mechanism-verification line** [VERIFY: correctness] Record the seed and candidate's actual launch grid from the GPU probe or `grid_size` profiler reading at both targeted boundary cases. The candidate grid must reach the effective SM cap and assign every tile once, with the grid delta and second assignments as calculated in the Worked Example. Confirm the dispatch outside the regime and the compiled SM100 resource bounds. Missing grid expansion or a resource violation falsifies the implementation.
- **Performance and promotion.** Record the full-group RSI device geomean versus the [MEASURED] B200 board anchor of 0.07118616651002772 ms and the configured target in §0 as diagnostic context. [ESTIMATE] On official B200, the affected workloads' geometric mean of latency divided by their per-workload `T_b` should fall relative to the seed, where per-workload readings are available. Require full coverage and an official score improvement over the [MEASURED] seed SOL of 0.405368 for promotion. Retain the seed if the official result fails coverage or fails to improve. File the local correctness and mechanism results for the candidate while the official evaluation is pending.

**Gate rulings for M0 and M1**

- **PASS** — Record the satisfied line and its [MEASURED, job] evidence in one line. Attribute a performance pass with a mechanism miss before closing the gate.
- **DEFERRED** — For an eligible performance line, require a measured pass by the reference in the same resource envelope, measured nonresponse to the gate's own levers with an explanation, and a named receiving gate with a falsification experiment. If the receiving change leaves the metric unchanged, give a final PASS or INFEASIBLE ruling. Correctness and structural conformance require closure at their own gate.
- **INFEASIBLE** — Apply the evidence and stop procedure in §6. The final structural gate must close every deferred item or give that ruling.
- **N/A** — Remove a line when its structural inapplicability is discovered at runtime and record the reason.

### D2.1 Persistent seed schedule and segmented working set

- Action — Certify the staged D0.3 schedule by checking each wait against the tile or slice that satisfies it and pairing each segment with the seed's measured live-set cap in the Worked Example.
- Purpose — Account for cross-tile operand supply and drain overlap within the existing M0 resource topology.
- Trigger condition — Use the persistent seed and a CTA with successive tile assignments that wrap the operand ring and reuse an accumulator slot. [MEASURED] Official B200 submission 107615 scored 0.405368 SOL at 43/43 timed. Submission 107742 scored 0.37266 at 42/43 timed and failed on the exact-row case listed in the Worked Example. Use 107615 as the schedule anchor and check that exact-row case separately. [ESTIMATE] If a later implementation loses either overlap window, restoring the corresponding seed wait placement and fragment lifetimes is a candidate for a separately priced M0 amendment.
- Cost — Supply can occupy the available shared-ring stages while compute and drain hold different TMEM slots. Register work is bounded separately for supply, compute, and each drain segment. If a segment spills, first eliminate duplicate slice materializations, then shorten dead coordinate and pre-conversion live ranges. If spills persist within the seed schedule, report the segment and its measured peak to meta.
- Depends on — ⇐ D0.3.
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- [VERIFY: correctness] Join the GPU event trace and launched-binary liveness report by role and segment. Check the active ring stage and accumulator slot across consecutive assignments. The Worked Example provides the seed signature, observed overlap and non-accumulator caps.

| Segment | Issue order, wait target and overlap [MEASURED, seed GPU probe in Worked Example] | Fragments allowed to coexist |
| --- | --- | --- |
| Supply and ring wrap | At startup the free ring permits a prefill up to its depth, with compute waiting for its first ready pair. Carry the ring position across tile boundaries. For each reused stage, wait for retirement of its previous occupant, including a slice from the prior tile when that stage crosses a tile boundary. Issue A then B against the same ready handoff. The producer can issue the next tile's first pair while MMA is still issuing slices of the current tile. | Current A/B pair and other in-flight pairs in shared stages. Register state comprises descriptors, coordinates and stage handoff state. Use the supply cap. |
| MMA and slot rotation | Before the first MMA of a tile, wait for release by the prior tile that used the same accumulator slot. The first use has an initial permit. Within the tile wait for the ready pair for the current K slice, which can have been issued in the preceding tile's supply window. The MMA chain retires that ring stage, and the final chain signals tile done. The adjacent tile can issue MMA in the other slot while this tile drains. | Shared operand pair, current FP32 accumulator in TMEM, and the preceding result in the other TMEM slot. Register state comprises shared descriptors, slot address, indices and handoff state. Use the MMA cap. |
| Drain entry | Wait for the done signal from the final MMA chain of the tile being drained. At this handoff the next tile may already be issuing work in the other slot. | Output coordinates, descriptor and done handoff state in registers. The completed result stays in TMEM until read. Use the drain-entry cap. |
| Slice conversion and store | Read a single TMEM slice after tile done. Complete its read before converting it to packed FP16 and end each FP32 value's live range at conversion. Stage the slice only after the prior TMA store has finished reading the shared buffer. On the first slice of a later tile that wait targets the preceding tile's final store. The launched seed can issue the next TMEM slice read once the previous slice is staged, including before the previous slice's shared-to-global issue. | One drain slice in registers, with unconverted FP32 values and packed FP16 values from that slice, plus address and handoff state. The earlier slice may reside in the shared staging buffer while the next is read. Use the slice cap for the seed width. |
| Release and final retirement | Release the current TMEM slot after its last slice is staged and its store issued. The final store can still be reading shared memory at release. Retire that read before reusing the drain buffer or exiting. | Final store data in shared memory and handoff and next-tile index state in registers. Use the release/exit cap. |

### M2-gate

- **Coverage and anchor.** Apply the gate rulings above. Pass §5 with the original workload group and record the device geomean against the [MEASURED] B200 board anchor in §0. Apply §5's official B200 ranking to any implementation variant.
- **Mechanism-verification line** [VERIFY: correctness] On the 107615 seed or matching retained evidence, require a multi-tile probe verdict showing both overlap windows, correct wait targets through ring and slot wrap, the segmented live-set caps, and correct bounded stores. Compare the two cross-tile windows against the positive seed intervals in the Worked Example. A wrong target, an empty window, or an over-budget live set falsifies schedule conformance.
- **Tensor overlap backstop** [VERIFY: ncu-direct] For the same seed workload and local profile window, require `tensor_pct` at or above the Worked Example floor when the NCU path is available. Use the direct trace verdict when the profile path is unavailable. Use barrier stalls for attribution.

## 4. Known dead ends

- This segment stopped at iteration zero because the configured milestone was missing. No student trajectory row establishes a measured dead end.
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

| M0 dispatch | Parameters from staged source [ESTIMATE] for GPU conformance |
| --- | --- |
| M = 1 | Direct GEMV, 4 output columns per CTA, 4 warps, FP32 reduction. |
| M = 16 | Exact-row pointer GEMM, 16×64×128, 4 warps, 1 stage. |
| M = 64 | Exact-row pointer GEMM, 64×64×64, 4 warps, 4 stages. |
| 1 < M < 16 | Masked-row pointer GEMM, 16×64×128, 2 warps, 4 stages. |
| 16 < M < 64 | Weight-first descriptor GEMM, padded M tile 32 or 64, N tile 64, 4 warps. Starting K tile and stages are 128 and 3 for the smaller pad, 64 and 4 for the larger pad. |
| 64 < M ≤ 128 | Persistent N tile 256, operand stages 4, store slice 64, M group 8. |
| 128 < M ≤ 256 | Persistent N tile 128, operand stages 6, store slice 64, M group 8. Pending 107742 tests 4 stages here on a separate tree. |
| 256 < M ≤ 1024 | Persistent N tile 256, operand stages 4, store slice 64, M group 8. |
| 1024 < M ≤ 4095 | Persistent N tile 256, operand stages 4, store slice 32, M group 24. |
| M > 4095 | Persistent N tile 256, operand stages 4, store slice 32, M group 16. |

- [ESTIMATE] Common persistent parameters are M tile 128, K tile 64, a 4-warp drain partition plus one load warp and one MMA warp, and two FP32 TMEM slots. The compiled launch can round up the physical warp count. Use the seed's grouped-M assignment and the capped output-tile count for the persistent grid. Pre-stage up to the ring depth without overrunning the ready/free capacity. The compute wait targets the current K slice. The producer's reuse wait targets retirement of the previous occupant of that stage. The TMEM reuse wait targets the previous tile in that slot. The drain waits for the tile it is storing and waits for the prior shared-store operation before reusing the drain slice.
- [ESTIMATE] The explicit persistent shared payload is `stages × (128 + B_N) × 64 × 2 + 128 × store_width × 2 + (2 × stages + 4) × 8` bytes plus compiler/runtime overhead and rounding. M0 seed payload is at most 213,120 bytes, with two slots using nominally `2 × B_N` TMEM columns. Use `wl39` (M = 2,053) to exercise reuse of an accumulator slot and a partial row tile in the same launch. [MEASURED, job 1795823241] The staged seed's local representative `wl0` (M = 256) profile shows a 148-CTA grid, 256 threads/CTA, 213,124 dynamic and 0 static shared bytes/CTA, 0 local-memory sectors, and median tensor active 38.935%. This is an SM103 diagnostic signature for conformance to the staged seed. The B200 board baseline contains no NCU signature.
- [ESTIMATE] D1.2 changes only `B_N` from 256 to 128 at 64 < M ≤ 128, covering `wl16`–`wl23` and `wl38`. There is one M tile. The N tile count moves from 112 to 224 and the capped grid from 112 to 148, or about 76% to 100% of B200 SM count in the opening wave. The last 76 tiles are second assignments to 76 persistent CTAs. The extra 112 A-tile requests each cover a nominal 128 × 4,096 FP16 elements across the K loop, or 112 MiB of aggregate operand payload before padding removal and cache effects. Check `wl38` at M = 70 and `wl16` at M = 128, and the first neighboring cases `wl24` and `wl15`.
- [ESTIMATE] D1.2 has 147,552 bytes of explicit shared payload and nominally 256 TMEM columns for both slots. Require compiled rounded shared memory of at least the payload and at most 227 KiB per CTA with opt-in, and no more than 512 TMEM columns per SM including allocation rounding. Shared memory alone allows at most one such CTA to reside per SM. Confirm the actual SM100 register, warp and thread allocation fits §0 and that SM103 executes the same dispatch under the B200 cap.

**D2.1 seed schedule evidence**

- [MEASURED, GB300 probe rsi-107615-schedule-75d8] The timestamped 107615 probe matched every output element of the uninstrumented launch on `wl0`, `wl16` and `wl39`. CTA 0 issued all 6 starting operand pairs on `wl0` and all 4 on `wl16` and `wl39` before its first ready wait passed. The ring cursor continued across each 64-slice tile. With depth 6, tile 1's first pair reused the stage occupied by tile 0's slice 58, using zero-based local ordinals. Tile 2's first MMA waited on release of tile 0's slot. [MEASURED, job 1795823991] The independent `wl39` wrap probe passed with a partial row tile and intact output guards.
- [MEASURED, GB300 probe rsi-107615-schedule-75d8] On `wl0` and `wl39`, across the first two CTA 0 boundaries in three repeats each, the next tile's first paired load issue marker preceded the prior tile's final slice ready-wait passage by 352–1,152 ns. The interval from prior tile done-wait passage to slot release overlapped the next tile's first-to-last MMA issue markers by 224–6,048 ns. These intervals describe the timestamped probe. Use the order and positive overlap for conformance.
- [MEASURED, GB300 probe rsi-107615-schedule-75d8] The following caps are the maxima of live 32-bit words in the uninstrumented seed's launched binaries for `wl0`, `wl16`, `wl37`–`wl41`. Count general registers per lane and uniform registers per warp separately. The slice count includes transient FP32 readout and packed FP16 values. The running accumulators reside in TMEM. The liveness reader used an offline metadata normalization with instruction bytes verified identical. All sampled launches compiled with zero spills. Apply these caps to seed conformance under the matched GB300 toolchain and apply §0's B200 resource ceilings separately.

| Segment | General words per lane [MEASURED] | Uniform words per warp [MEASURED] |
| --- | ---: | ---: |
| Supply and free wait | 5 | 23 |
| MMA and release/ready waits | 4 | 40 |
| Drain entry and done wait | 21 | 10 |
| Slice conversion and store, width 64 | 87 | 16 |
| Slice conversion and store, width 32 | 48 | 16 |
| Slot release and final retirement | 14 | 7 |

- [MEASURED, job 1795823241] The uninstrumented `wl0` tensor activity median is 38.935% and local load/store sectors are zero. [ESTIMATE] The local overlap floor is 35.04%, approximately 90% of the seed median. It allows normal profile spread and flags a material loss of tensor activity.
- [MEASURED, official 107742 and GB300 probe rsi-107615-schedule-75d8] Submission 107742 reported `RUNTIME_ERROR` on UUID `787cce2f-8971-4c13-94a7-860e15cc5f3a`, which is `wl30` at M = 16. The staged 107615 seed selected the exact-row pointer path, synchronized and matched the card reference with maximum absolute error 0. Use this case to check exact-row coverage independently of the persistent schedule.
