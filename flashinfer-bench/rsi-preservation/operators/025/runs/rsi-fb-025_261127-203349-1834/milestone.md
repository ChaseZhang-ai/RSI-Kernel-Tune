# RMSNorm milestone

## 0. Problem statement and target

- The card evaluates destination-passing RMSNorm on the frozen workload group in `eval/leaderboard/problem.json`. The eager definition supplies the numerical reference. The board scoring baseline supplies the single-call device geomean of 0.014883222483670928 ms [MEASURED, B200 `arch_baseline.json`, CUPTI kernel-span window].
- B200 (SM100) is the official target. Use the locked GB300 (SM103) runner to check implementation and mechanism under the B200 limits in `prior/HARDWARE.md`. The reference archive contains timing and provides no launch, instruction, or register signature.
- The existing device threshold is 13.50% of the archived reference geomean [ESTIMATE, `student/governor_ledger.jsonl` threshold divided by the board baseline]. Judge official progress by full-workload B200 SOL against the campaign scores in Worked Example.

target_ms: 0.0020090193
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes the preallocated BF16 output on the current stream and preserves inputs. Respect the tensors' element strides. Hidden states and output have logical shape `(R,H)`, and the BF16 weight vector of length `H` is shared across rows.
- Compute each row's mean square over all `H` elements in FP32. For each column, multiply its FP32 activation by the inverse square root of the mean square plus epsilon, then by its FP32 weight. Round the result to BF16. The card fixes the width and epsilon in Worked Example.

## 2. Decision DAG + phase order

| Phase | Order | Exit |
|---|---|---|
| M0 | D0.1 → M0-gate | Freeze the fused row topology once smoke, correctness and the named topology checks pass. |

## 3. Decision details

### M0 — Fused row topology

#### D0.1 Establish the launch and resource topology [VERIFY: ncu-direct]

- **Action** — Establish one stride-aware Triton launch per nonempty call, with a CTA-local full-row FP32 reduction and disjoint BF16 output ownership.
- **Purpose** — Keep the statistic and epilogue in one launch and expose more CTAs when a single row supplies too little work. Separate that launch split from the large-batch resource and issue regime.
- **Trigger condition** — Establish and verify the topology at M0. Reuse the existing D0.1 KEEP for matching evidence on the same source. The timing-only B200 reference leaves launch, exchange, schedule and live sets open to the named M0 receivers below.
- **Cost** — Both whole-row regimes use one CTA per row. The singleton regime repeats activation reads and FP32 reduction work in each output-owning CTA. With `P` owners the logical activation and reduction work can scale by `P` [ESTIMATE, independent full-row statistics]. Each CTA uses registers for resident fragments, a scalar shared workspace and CTA-local synchronization. The topology uses zero operator-managed global scratch and zero TMEM [ESTIMATE, CTA-local data flow]. Use the launch and resource bounds in Worked Example.
- **Depends on** — None. Derive the topology from the runnable D0.1 and the frozen card contract.

**Launch split** [ESTIMATE, current Triton source]. The grid is `(R,P,1)` with `W` warps per CTA. Each owner computes the statistic for all `H` columns and writes only its contiguous logical slice of width `H/P`. The row grid is nonpersistent. Keep the singleton split within the effective SM count from the device query clamped by `FK_TARGET_SMS` when set. Empty input returns without launch.

**Consumption-path ledger.** MMA-to-MMA intermediates: none. The ledger below covers the scalar reduction and pointwise paths. [SYNC: none] refers to cross-role supply. The exchange uses CTA-local rendezvous. [GATHER: none] reflects affine row and column access using element strides. [PHASE: none] reflects a single cooperating reduction CTA per output slice.

| Intermediate | Producer → consumer | Residence, lifetime and atom |
|---|---|---|
| Activation and partial square sum | Each lane → local FP32 reduction and warp fold | Activation stays resident through its last scale use. Square fragments end at their fold. Warp-local reduction exchanges registers through shuffles. |
| Warp partials | Warp reduction lanes → CTA scalar reducer | Shared scratch holds one FP32 word per warp until the CTA fold consumes it. Scalar 32-bit shared store on the write face and scalar 32-bit shared load on the read face [MEASURED, local cubins in Worked Example]. |
| CTA sum and inverse RMS | CTA reducer → output-owning lanes | Reuse the scalar scratch for the FP32 sum broadcast. Scalar 32-bit shared store and scalar 32-bit shared load [MEASURED, same cubins]. Scratch dies after the broadcast load. The scaled statistic and inverse RMS are register scalars. |
| Weight and scaled output | Output-owning lane → FP32 weighting → destination | CTA-local register fragments. Singleton weight accesses and output stores are restricted to the owned slice. BF16 conversion ends each weighted FP32 result's live range. |

**Issue order and segmented live-set budget.** The dependencies and coexistence sets below describe the local delivery. Use the per-regime word caps in Worked Example. The order and caps must be verified together for each relevant specialization.

| Segment | Issue order and same-CTA wait target | Permitted coexisting fragments |
|---|---|---|
| Local reduction | Issue activation loads for the current row, then form and fold the squares through the warp-local reduction. In low-row launches issue weights before publishing warp partials so their latency can overlap exchange and scalar normalization. | Resident activation, FP32 square or sum fragment, addressing and predicates, plus the early weight fragment in low-row launches. |
| CTA exchange and inverse RMS | Publish current-row warp partials, rendezvous, fold them, publish the CTA sum into reclaimed scratch, rendezvous, and consume the broadcast. In the streaming launch the first weight load issues after the broadcast rendezvous and before the scalar read. Later weight loads may overlap scaling. | Resident activation, transient FP32 partial or CTA statistic, addressing and predicates, and any in-flight weight fragment allowed by that regime. Flush partial state at the inverse-RMS boundary. |
| Scaling and conversion | Consume inverse RMS and weights for the current row, then convert the weighted fragment to BF16. | Owned activation and weight fragments, inverse RMS, addresses and masks, and transient FP32 scale and BF16 output fragments. An FP32 product's last use is its corresponding BF16 conversion. |
| Store drain | Commit converted fragments to the owned destination slice. | Packed BF16 output and store state. Unfinished fragments may remain live until their own conversion. |

All rendezvous target the current CTA's current row. There is no previous-row handoff, prologue warmup, asynchronous supply chain or MMA overlap [ESTIMATE, current source and local static observations]. If the working set exceeds its cap or spills, first localize it to a segment and check for duplicate live conversions or address temporaries. Then check whether completed fragments can die at their fold or conversion. A confirmed excess with those lifetimes falsifies the bound and leaves the receiver open for meta adjudication.

### M0 Gate — M0-gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness]. Record a same-tree GPU `PROBE PASS max_diff=n/a` that synchronizes the real DPS entry at every card shape. Start with the priority workload in Worked Example and exercise the empty and non-unit-stride controls. Capture the workload and error stage if a launch fails.
- [ ] **Correctness** [VERIFY: correctness]. Require the frozen evaluator's PASS for every workload. The same-tree full-group KEEP can supply this reading.
- [ ] **Mechanism-verification line, receiver M0-gate / Launch** [VERIFY: ncu-direct]. Confirm one fused launch per nonempty call and its expected grid and block dimensions across the three regimes, using isolated GPU launch records. Confirm no launch for empty input and check slice ownership with a GPU probe. An extra launch, missing or overlapping output ownership, or incorrect geometry falsifies the launch split.
- [ ] **Receiver M0-gate / Scalar exchange** [VERIFY: correctness]. Require a probe verdict tied to the launched cubin for each regime. Check that its shared allocation contains only the endorsed warp partials and reused CTA scalar, and that both exchange faces carry scalar FP32 accesses. Record compiled shared bytes and the instruction transcription in the probe report. Additional buffers, a different consumption path or a different access atom falsifies this item.
- [ ] **Receiver M0-gate / Schedule and live set** [VERIFY: correctness]. Require a probe verdict pairing the issue-order and live-range readings from each regime's launched cubin. Check the current-row wait targets, the early low-row and late streaming weight issue windows, the conversion lifetime and the caps in Worked Example. Check compiled registers, shared memory and occupancy against the B200 envelope, with zero spill load/store sectors or zero compiler-reported spills. Missing overlap issue windows, retained converted FP32 fragments, a cap excess or spilling falsifies this item. Keep the static instruction and liveness readings in the report.
- [ ] **Record the gate**. File `M0-gate` on its own row. Record the whole-group device geomean against the archived baseline for context. Smoke, correctness and topology govern M0 closure.

| Ruling | Required evidence or action |
|---|---|
| PASS | Record the observed value or probe verdict with the job and delivery tree. |
| N/A | Show structural inapplicability and record the evidence. |
| DEFERRED | An eligible performance line requires measured reachability in the same resource envelope, measured nonresponse in the current phase and a named receiving mechanism with a falsification test. Where the timing-only reference leaves topology evidence open at first green, run the named M0 receivers before closure. A receiver miss goes to meta for a final ruling. |
| INFEASIBLE | Give the metric-by-metric comparison and measured reachability evidence required by §6. |

## 4. Known dead ends

- The last official trial reported a runtime error on the priority streaming workload and timed an incomplete group [MEASURED, campaign record in Worked Example]. Its generic error status leaves the cause open. The local full-group D0.1 correctness result provides a reproduction control.

## 5. Global correctness / performance gate

- Keep the card inputs, workload coverage, clock settings, correctness and integrity checks fixed. `eval/leaderboard.py` supplies the correctness verdict and tolerance. Preserve the one-call window specified in `window.toml`.
- Report the full-group geometric mean of the cold-L2 CUPTI kernel span against the §0 device target. The device gate tracks that window. Official B200 SOL uses the official grader and requires timing across the full group.
- Treat a missing launch or wrong geometry as a dispatch symptom and spills as a live-set symptom. The B200 reference archive supplies no resource, stall or wavefront bands.

## 6. Rules

- **Delivery and measurement** — Build commits use compile and local probe self-checks. After first green, measure each changed tree once and reuse a same-tree KEEP for a notes-only gate. Gate rows stand alone. Record shared budgets for bundles and join bundled decision IDs with `+`. Revert clear independent regressions.
- **Smoke and recovery** — Smoke-test each newly mounted launch-sensitive mechanism separately. If the same bundle FAILs whole-machine twice in a row, unbundle before retrying. If that trigger requires a temporary conservative form, record the placeholder and restore the contracted form before gate closure.
- **Freeze and evidence** — Freeze the public signature and verified topology at M0. Label observations [MEASURED] with their source and deductions [ESTIMATE] with their basis. Attach job IDs to GPU evidence and the cubin or tree identity to compiled evidence.
- **Sources** — Read the active card and workspace, `prior/` and `hw_kb/triton/sm100/`. Use the unknown-license prior as architecture evidence. Exclude hidden oracle material and unauthorized source trees. Reject copied implementation bodies, copied online code and changes to the protected harness.
- **INFEASIBLE** — Send the metric-by-metric comparison and measured reachability argument to meta. Only meta's INFEASIBLE diagnosis can stop the run on a BLOCKED proof under the POLICY threshold.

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

- **Frozen card** [ESTIMATE, values transcribed from `eval/leaderboard/problem.json`]. Hidden width is 4096 and epsilon is 1e-5. Input, weight and output are BF16.
- **Priority case** [MEASURED, `prior/B200_CAMPAIGN.json`]. B200 trial 107435 reported `RUNTIME_ERROR` for `wl5` (11832 rows, UUID `cfddc087-69e0-4acb-a945-8cc6dff8afcf`) and timed 13 of 14 workloads. The best full-group score is 0.715703 from submission 106242, and the public leader is 0.90406. The active Triton D0.1 has GB300 correctness for all 14 workloads [MEASURED, job 1795811848, tree `1f78519b34e7`]. Its official B200 result is unresolved.

| Workload | Rows `R` | Workload | Rows `R` |
|---|---:|---|---:|
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10827 |
| wl2 | 34 | wl9 | 8804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14418 | wl11 | 79 |
| wl5 | 11832 | wl12 | 14509 |
| wl6 | 64 | wl13 | 15 |

**Starting dispatch and B200 bounds** [ESTIMATE, current D0.1 source and `prior/HARDWARE.md`]. Use one Triton pipeline stage and an ordinary, nonpersistent grid. The shared byte caps below count the whole logical scalar exchange allocation including padding. Apply the strictest B200 residency limit using compiled allocation metadata, including concurrent CTAs. The split fits the 148-SM scheduling cap.

| Row regime | Output owners `P` | Warps `W` | Block threads | Output columns per CTA | Exchange cap (bytes/CTA) | Register cap (GPR/thread) |
|---|---:|---:|---:|---:|---:|---:|
| Singleton | 8 | 8 | 256 | 512 | 32 | 40 |
| 2–256 rows | 1 | 8 | 256 | 4096 | 32 | 40 |
| Above 256 rows | 1 | 4 | 128 | 4096 | 16 | 56 |

**Segment caps** [ESTIMATE, rounded above the observed SM103 live-set peaks below]. Count live 32-bit lane GPR words. Counting the reduction scalar in that total gives a conservative upper bound on non-accumulator words. Account for uniform and predicate state separately in the compiled report.

| Regime | Before first scratch store | First scratch store through inverse RMS issue | Inverse RMS issue through first output store | From first output store |
|---|---:|---:|---:|---:|
| Singleton or small batch | 36 | 36 | 36 | 16 |
| Streaming | 48 | 48 | 52 | 36 |

**Local evidence** [MEASURED, active D0.1 SM103 cubins and GB300 jobs]. Isolate `wl1`, `wl0` and `wl5` for the receivers. Use the same instruction boundaries for the live-range transcription, assigning the first scratch store to exchange, inverse RMS issue to scaling and the first output store to drain. The cached cubins list scalar shared write and read for both faces in each specialization. Profile job 1795811950 directly confirms the `wl0` launch dimensions, 32 bytes of dynamic shared memory, zero static shared bytes and zero spill-load and spill-store sectors.

| Regime | SM103 cubin SHA-256 prefix | SM100 cubin SHA-256 prefix | Live GPR peaks in segment order on both builds |
|---|---|---|---|
| Singleton | `3d2ba886e52f` | `dbd965d90718` | 34, 33, 33, 13 |
| Small batch | `95ce18b32f4d` | `84fbcb695ebc` | 33, 34, 33, 11 |
| Streaming | `179d123ee03a` | `84ee8ebe38b1` | 45, 46, 49, 32 |

The paired SM100 reading [MEASURED, offline cross-compile of the same source with contiguous BF16 tensor strides and aligned pointer specialization] confirms scalar exchange atoms, shared allocations of 32, 32 and 16 bytes respectively, and zero stack or local allocation in all three cubins.

Use the archived readings when the probe ties them to the same specialization and tree. The local footprint guides the M0 checks. An official B200 timing result establishes score and coverage, while SM100 compilation supplies a separate resource compatibility reading.
