# RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Rowwise BF16 RMS normalization with a learned weight vector, using the frozen card's full FlashInfer workload group. Concrete dimensions and launch parameters are in the Worked Example.
- **References** — `arch_baseline.json` designates the SOL-ExecBench board baseline `T_b` as the timing reference [MEASURED, official B200] `0.0076307186 ms` geometric-mean device time (`cupti_kernel_span`). The frozen definition in `eval/leaderboard/problem.json` is the correctness reference. Use `eval/bench.py` for the whole-card evaluation and `eval/ncu_run.py` for a scoped launch footprint. The installed `kernel.py` matches the verified standalone seed identified in the Worked Example.
- **Hardware** — [MEASURED, job 1795807478] Local GB300 is CC 10.3, with clocks locked to 1500 MHz SM and 3996 MHz memory. The target envelope in `prior/HARDWARE.md` is B200 CC 10.0 (SM100/SM100a), 148 SMs. Use SM103 for local builds and check that the exported source builds for SM100. Apply the card's B200 resource ceilings on both devices. For any SM-count-dependent sizing, use the queried SM count capped by `FK_TARGET_SMS` when set.
- **Equivalence judge** — The run's configured device threshold is the board baseline divided by the effective equivalence ratio of approximately 6.907 [ESTIMATE, derived from the measured baseline and configured threshold]. The official campaign objective is full workload coverage and at least the leader's B200 SOL. The two readings use their respective frozen evaluation protocols.

target_ms: 0.0011047816
target_window: device

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, weight, output)` writes the preallocated output. For a batch of `N` rows and hidden width `H`, the input and output are dense row-major BF16 tensors of shape `(N, H)` and the BF16 weight is a contiguous length-`H) vector shared across rows.
- **Math** — For row `i`, its scale is the reciprocal square root of the mean of the squared elements of that row plus the card's fixed epsilon. Multiply each input element by that row's scale and by its corresponding column weight. Use FP32 for the inputs to the arithmetic, the reduction and the scaling, then round the result to BF16.
- **Write contract** — Preserve the inputs and write all valid output elements. An empty batch returns without a launch.

## 2. Decision DAG + phase order

| Phase | Goal | Decision and closure |
|---|---|---|
| M0 | Establish the verified seed architecture and qualify the full workload group | Root `D0.1`, then `D0.2` on the same kernel, then a separate `M0-gate` row |

## 3. Decision details

### M0 — Establish launch coverage

#### D0.1 — Qualify the seed's row-tiled launch

- **Action** — Qualify the existing Triton/Gluon seed with its one direct launch per nonempty call, independent full-width row reductions and batch-tiered CTA layout, using the frozen card's actual shapes.
- **Purpose** — Establish a runnable, fully covered foundation for independent official B200 trials and localize launch failures by workload before making numeric or performance changes.
- **Trigger condition** — The iteration-zero decision ledger is empty and the latest official variant missed workloads that the installed seed covered. First replay each of the three failed workloads in the Worked Example separately through the installed `run` entry. For each replay, record the workload, compiled specialization, grid, block size, register and shared-memory metadata, and synchronized launch result. Then complete the full-group smoke on the same kernel. If the installed kernel matches the seed, deliver the decision with the probe record on that kernel. On a launch failure, retain the first diagnostic, use the harness's crash-triage probe on that workload and localize the failure before any tuning.
- **Cost** — Hard checks cover the three launch paths and the full card, followed by a separate correctness evaluation. The seed keeps the active row data, FP32 reduction and broadcast weight values in thread registers for the fused call. Compare compiled register and shared-memory use with the B200 residency limits, including concurrent CTAs.
- **Depends on** — None.
- **Resource-topology contract** — CTAs own disjoint contiguous row tiles. The warp layout keeps each row reduction within a warp. The host chooses the seed tier from the batch size. The final partial tile masks invalid row loads and stores. The shared-memory buffer inventory, intermediate consumption-path ledger and cross-kernel ABI are empty. The direct launch uses no tensor memory, clusters, staging pipeline or global scratch. [SYNC: none] [GATHER: none] [PHASE: none]
- **Verification** — [VERIFY: ncu-direct] for the representative launch footprint and [VERIFY: correctness] for the DPS and numeric contract. Use the per-workload GPU smoke verdict for coverage. The three replay cases span distinct seed tiers and exercise both the full-tile and partial-tile specializations.

#### D0.2 — Verify the seed's issue order and register live sets

- **Action** — Complete D0.1's M0 topology contract by certifying the issue order and segmented register live sets of the installed seed in place.
- **Purpose** — Establish which fragments overlap within the fused launch and where the seed pays peak register pressure before later B200 trials.
- **Trigger condition** — Once D0.1's launch smoke succeeds, match every distinct real-workload specialization to its GPU launch record. Record the first input and weight loads, the first warp reduction, reciprocal square root, output pack and store, and any interleaving of those stages. Use the schedule and caps in the Worked Example.
- **Cost** — One scoped probe record can cover the distinct specializations. Register pressure comes from retaining input for the scale, sharing weight across rows and overlapping the fragments listed below. Use the compiled allocation and §5 for residency accounting.
- **Depends on** — ⇐ D0.1.
- **Issue order and overlap** — [MEASURED, job 1795808047 cubins] The first input load precedes the first weight load. Each row's unpack and FP32 square-sum feed its warp reduction and reciprocal square root. The row scale and weights feed FP32 scaling, then each output fragment is packed to BF16 before its store. Ordinary global loads are scoreboard-tracked. The Worked Example records where independent arithmetic is issued after a load or reciprocal square root and before its first use. Explicit asynchronous copy or compute pipelines, cross-role waits and cross-tile overlap are absent. The static schedule establishes the issue windows.

| Segment | Boundary | Fragments allowed to coexist |
|---|---|---|
| Load | Entry through the instruction before the first input unpack | Packed BF16 input and weight fragments, row and column addressing, and tail masks or zero-fill values where applicable |
| Reduce | First input unpack through the instruction before the first reciprocal square root | Packed input awaiting unpack, FP32 input retained for scaling, resident packed weight, per-row FP32 square-sum and shuffle temporaries, addresses and predicates |
| Scale and pack | First reciprocal square root through the instruction before the first output store | Resident input and weights in packed or expanded form, row scales and any unfinished reduction scalars, FP32 products, packed BF16 output, addresses and predicates |
| Store and drain | First output store through the last output store | Packed output awaiting store, output addresses and predicates, and fragments and temporaries for any rows or columns still in reduction, scaling or packing |

- **Segment budget and spill yield** — Apply the Worked Example cap for each segment in live non-accumulator 32-bit GPR words per thread. Count weights, input, products, packed output, addressing and scalar temporaries outside the reduction accumulation. A conversion ends the upstream representation's live range when that fragment has been fully consumed. After the BF16 pack, retire the corresponding FP32 output values. If the probe shows excess liveness or spills, first shorten address and predicate live ranges, then retire conversion operands at their last use, preserving the issue relations. A remaining overrun or spill falsifies the budget and goes back to meta before M0 closes.
- **Verification** — [VERIFY: ncu-direct] for register allocation and local-memory traffic. Attach the GPU probe verdict with matched specialization IDs, the disassembly issue-order and live-GPR readings, and spill metadata. Use the disassembly readings as report evidence for the topology.

### M0 Gate

- [ ] **Entry prerequisite** — Attach a whole-card smoke certificate on this kernel. It must record successful lowering and synchronized launch completion for every real workload, with individually identified PASS verdicts for the three replays in the Worked Example. Report these launch checks as `PROBE PASS max_diff=n/a`.
- [ ] **Architecture conformance** — The replay footprints match the seed grid and block values in the Worked Example. Compiled allocations meet the B200 bounds in §5. Attach the GPU probe readings.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — The representative launch matches the row-tiling footprint and has zero allocated shared memory, anchored to the local seed profile in the Worked Example [MEASURED, job 1795807478]. Check the same workload with the card's NCU entry or a scoped GPU probe reporting equivalent launch and compiled-resource metadata. A mismatch falsifies the row-mapping or resource-topology claim even if the outputs pass.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Attach D0.2's probe verdict. Require zero reported spill words across the compiled specializations [MEASURED, job 1795808047] and zero local load and store sectors on the representative profile [MEASURED, job 1795807478]. A spill falsifies the register-resident schedule even if correctness passes.
- [ ] **Full-card correctness and timing coverage** [VERIFY: correctness] — Submit `M0-gate` on its own for full-card evaluation. Require correctness PASS on every workload, all integrity checks accepted and a valid device timing for every workload, including all three replays. Use the card's complete group and its frozen timing protocol. Close the phase after all checklist lines pass.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| | | | |

The student ledger has no evaluated rows. The Worked Example records prior official failures as replay evidence.

## 5. Global correctness / performance gate

- **Correctness** — Apply the card's SOL checks as written in `eval/leaderboard.py`. The card defaults are absolute tolerance `1e-2`, relative tolerance `1e-2` and required matched ratio `0.99`, with a per-element error bound equal to the absolute tolerance plus the relative tolerance times the absolute reference value. Preserve its finite-output, sanity and integrity checks.
- **Resources** — Use the B200 limits from `prior/HARDWARE.md` for compilation and launch on both systems. Budget candidate and harness HBM together, including native allocations. Use compiled metadata and allocation granularity to calculate residency as the minimum allowed by registers, shared memory, warps, threads and CTAs per SM.
- **Performance** — Use the geometric mean of the complete card's device timings for the §0 stop threshold. M0 acceptance is the smoke, conformance, mechanism, correctness and timing-coverage checklist. Use official full-coverage B200 SOL to select speed-trial results. Local B300 data can validate launch, correctness and mechanism.

## 6. Rules

- **Delivery and evidence** — Keep the gate in its own ledger row. Pre-green construction substeps use a build probe and record NEUTRAL with no whole-machine timing. Measure post-green deliveries per the driver and use its reading reuse for the same evaluated tree. Preserve the watermark outside declared companion groups. When bundling decisions, name every ID in the commit and record the shared budgets and knobs. Attribute a bundle failure to the bundle and unbundle to attribute individual members.
- **Build failures** — Mount high-risk launch mechanisms individually and smoke-test each before adding another. If the same multi-decision bundle FAILs twice in a row, unbundle it and use the policy's temporary conservative fallback only for the suspect mechanisms. Record `[PLACEHOLDER: <id> → <real form>]` and clear each with `[RESTORED: <id>]` before closing the gate.
- **Gate rulings** — Record a clean PASS in one line with measured job evidence. Use N/A only to remove a line found structurally inapplicable at runtime. DEFERRED requires measured reference reachability in the same resource envelope, measured local non-response with an explanation, and a named later gate whose planned mechanism can falsify the attribution. Correctness and structural completion are rigid. Give every deferred line a final ruling at the last structural gate.
- **INFEASIBLE** — Compare against the reference metric by metric. The driver's stop channel is meta diagnosis `cause_class: INFEASIBLE` with BLOCKED reachability and a floor above the target times 1.20 [ESTIMATE, policy threshold].
- **Evidence and freeze** — Mark readings [MEASURED] with the job or official submission and analytic expectations [ESTIMATE] with their derivation. After gate PASS, freeze the signature and topology. Schedule later lever trials through the DAG.
- **Source and harness integrity** — Read the installed seed, card and in-tree harness, milestone, relevant KB and DSL sources, and permitted prior records. Use existing source only where licensed. The provenance record lists the seed's license as unknown. Qualify the seed already installed in `kernel.py` and use the prior file for provenance. Never read the oracle, other branches or prohibited reference source paths, and never copy online code into the milestone, KB or a probe. Treat violations as rejected deliveries. Keep the judge, clock, workload inputs and submission checks frozen.

### Tightness rules for performance metric lines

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

- **Card parameters** — `H = 128`, epsilon `1e-6` and the following batch sizes are fixed by `eval/leaderboard/problem.json`. The replay column gives the seed's expected `(grid X, block X)` and specialization [ESTIMATE, source-derived]. Grid X is the ceiling of batch size divided by rows per CTA. Block X is warp count times 32. The partial specialization applies when the final tile has fewer valid rows than the tile size.

| Workload | Batch rows | Separate launch replay |
|---|---:|---|
| wl0 | 192 | |
| wl1 | 24 | |
| wl2 | 32 | |
| wl3 | 4 | |
| wl4 | 1,088 | |
| wl5 | 136 | |
| wl6 | 2,528 | |
| wl7 | 316 | |
| wl8 | 520,128 | |
| wl9 | 65,016 | |
| wl10 | 396,256 | `(24766, 128)` full tiles |
| wl11 | 49,532 | `(1548, 64)` partial tile, 28 valid rows in the last CTA |
| wl12 | 2,048 | |
| wl13 | 256 | `(64, 64)` full tiles |

| Seed batch range [ESTIMATE, source-derived starting configuration] | Rows per CTA | Warps per CTA | Contiguous elements per lane across columns |
|---|---:|---:|---:|
| 1–512 | 4 | 2 | 16 |
| 513–4,096 | 8 | 4 | 16 |
| 4,097–131,072 | 32 | 2 | 8 |
| Above 131,072 | 16 | 4 | 8 |

- **Representative mechanism anchor** — [MEASURED, job 1795807478] The local seed profile at `wl0` shows grid X 48, block X 64 and zero static and dynamic shared bytes per CTA. Compare launch shape and allocated shared memory on this workload. The compiled register count is report evidence for resource accounting.
- **Issue trace and register anchors** — [MEASURED, job 1795808047] All four SM103 specializations completed on the locked GB300 with zero reported spill words. Match the Triton compilation hashes in that job to their cubins. `nvdisasm` instruction order and live-range counts give the segment boundaries and peak live GPRs below. Use each measured total live peak as a conservative cap on the non-accumulator subset [ESTIMATE, includes any live reduction accumulator]. Counts are 32-bit per-thread GPR words, with predicates and uniform registers reported separately. The hex PCs identify the reduction, scale and store segment starts and the last store.

| Workload and specialization | Segment PCs (reduce / scale / first store / last store) | Load cap | Reduce cap | Scale and pack cap | Store and drain cap |
|---|---|---:|---:|---:|---:|
| `wl0` `b29296eaf65a`, `wl4` `6d750c1a9929` | `0x180 / 0x500 / 0x820 / 0x870` | 21 | 30 | 31 | 16 |
| `wl10` `e6db17ccadbd` | `0x110 / 0x4c0 / 0x840 / 0x850` | 19 | 28 | 27 | 11 |
| `wl11` `16a909d49c26` | `0x2c0 / 0x560 / 0x8a0 / 0x1f80` | 45 | 55 | 63 | 70 |

- **Interleaving by specialization** — [MEASURED, job 1795808047 cubins] In `wl0` and `wl4`, the input loads precede the first weight load. The final weight load at `0x610` issues during scaling, before more unpack and packing work, and the first output store splits the packs. In `wl10`, the input and weight loads all precede the first input unpack, the first reciprocal square root issues before the second row's scale preparation completes, and all packs precede the stores. In `wl11`, the first input load precedes the weight load and the remaining masked input loads are interleaved with the earlier rows' reduction and scaling. The first store issues before the remaining rows' reductions and packs complete.
- **B200 coverage evidence** — [MEASURED, official submissions 106241 and 106726] The installed seed timed 14/14 for 0.64291 SOL. The latest variant timed 11/14 and returned `RUNTIME_ERROR` on `wl10`, `wl11` and `wl13` with empty details. The crash mechanism remains undetermined. See `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`.
- **Post-gate campaign evidence** — [MEASURED, official collection submission 106090] Campaign best is 0.660685 SOL. Its `wl10` and `wl13` scores are 0.485383 and 0.593567. [MEASURED, official submission 104768] The recorded leader is 0.79982 SOL. [ESTIMATE] After M0, the order for separate B200 hypotheses is large-batch memory traffic and CTA mapping on `wl10`, then small-batch CTA coverage on `wl13`. These readings identify trial priorities for later decisions.
