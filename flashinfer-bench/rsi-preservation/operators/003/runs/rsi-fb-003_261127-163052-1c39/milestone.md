# rsi-fb-003 milestone

## 0. Problem statement and target

- Operator and scope — Fused BF16 add and RMSNorm over the complete FlashInfer workload group in the frozen card. The dimensions and dispatch parameters are in the Worked Example.
- Equivalence judge — The definition reference and SOL-ExecBench judge in [eval/leaderboard.py](eval/leaderboard.py), with the frozen inputs and destination-passing ABI in [the card](eval/leaderboard/problem.json).
- Architecture timing reference — [MEASURED] The board's scoring baseline has a B200 device geomean of 0.012032396474720137 ms over the full group. The call boundaries match [window.toml](window.toml), and the timer is the single-call, cold-L2 CUPTI kernel span. [Reference baseline](arch_baseline.json)
- Driver stop threshold — The existing run target is the measured reference divided by the configured equivalence ratio (approximately 5.2861×). [MEASURED] Reference input above. [ESTIMATE] Ratio rounded from the reference and the diagnosed threshold. [Run log](../../run.log)

target_ms: 0.0022762462
target_window: device

- Official objective — Meet or exceed the recorded B200 leader of 0.863498 SOL with full coverage. [MEASURED] B200 submission 106583 timed all eight workloads at 0.678822 SOL. The campaign record, local seed and starting kernel agree on the source SHA-256. [Campaign record](prior/B200_CAMPAIGN.json)
- Hardware — Apply the B200 ceilings in [prior/HARDWARE.md](prior/HARDWARE.md) during GB300 development. Use queried device capability at runtime and cross-check the source for SM100. For any SM-dependent split, persistent grid or per-SM workspace, clamp the valid `FK_TARGET_SMS` override to the queried SM count and use the queried count when the override is absent. The seed's grid is workload-derived.

## 1. Problem contract (Math Spec)

- ABI — `run(hidden_states, residual, weight, output)`. The row-major BF16 hidden states and residual have shape `(B, H)`, the BF16 weight has shape `(H,)`, and the caller provides the BF16 output of shape `(B, H)`. The inputs remain read-only.
- For each row, define `s = fp32(hidden_states) + fp32(residual)` and `r = rsqrt(mean_H(s²) + eps)`. The output is `bf16((s * r) * fp32(weight))`, with the weight shared over rows. The add, reduction and scale use FP32 before the final BF16 conversion. The fixed epsilon is in the Worked Example. [Card definition](eval/leaderboard/problem.json)

## 2. Decision DAG + phase order

| Phase | Goal | Order |
|---|---|---|
| M0 | Establish the confirmed full-coverage seed and certify its dispatch before judging the complete workload group. | D0.1 → D0.2 → D0.3 → synchronized smoke certificate → M0-gate |

## 3. Decision details

### D0.1 Fused row contract

- **Action** — Adopt the SHA-matched workspace seed as the runnable foundation, with complete-row FP32 RMS statistics and disjoint output ownership per CTA.
- **Purpose** — Preserve the confirmed coverage and avoid an intermediate ABI or a separate reduction kernel.
- **Trigger condition** — At M0 entry, verify the workspace source against the full-coverage record in `prior/B200_CAMPAIGN.json` and use the checked-in seed as supplied.
- **Cost** — Each replica recomputes the full-row sum of squares. Row values stay live across the local reduction. The aligned path exchanges one FP32 partial per warp through CTA-local scalar scratch used during the reduction. The Triton unaligned path keeps the whole-row reduction within its program and uses compiler-managed reduction resources. The intermediate consumption-path ledger has no MMA operands. The topology uses zero tensor memory and zero cross-kernel workspace. [ESTIMATE, source-derived from the SHA-matched seed]
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Apply the frozen numerical and input-integrity judge over the full group.

[SYNC: none] Warp partials use a local CTA reduction with no cross-role supply pipeline. [GATHER: none] Input addresses are affine in the row and column coordinates. [PHASE: none] The row reduction has no independently scheduled consumer phases.

### D0.2 Seed dispatch and launch geometry

- **Action** — Apply the seed's alignment and batch dispatch, including the explicit coverage-sensitive workload row in the Worked Example.
- **Purpose** — Preserve complete row statistics and exclusive output ownership while exercising the exact seed route for the workload that previously failed on B200.
- **Trigger condition** — Select the seed route from pointer alignment and row count. For replicated routes, apply the seed's cluster-size selection. Exercise the coverage-sensitive workload first in the pre-gate smoke.
- **Cost** — Replicas reread the row inputs and increase the grid size in proportion to their count. Clustered dispatch adds a co-scheduling constraint. Check the compiled resource usage against the B200 ceilings and check concurrent CTA residency using the strictest thread, warp, register and shared-memory bounds. [ESTIMATE, seed topology and B200 envelope]
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] A GPU probe verifies the actual launch configuration and synchronized completion against the Worked Example. Record source identity and observed launch arguments with the probe verdict.

### D0.3 Row-reduction schedule and live-set contract for D0.1

- **Action** — Certify the SHA-matched seed against the paired issue order and live-set limits below on each launch route.
- **Purpose** — Make the shared-statistic handoff and the register cost of retaining row fragments explicit at M0 closure.
- **Trigger condition** — Apply when the seed dispatch is available for M0 smoke. For a cap miss, the first repair candidate [ESTIMATE] is to end dead input or weight-widening lifetimes earlier, then check that BF16 conversion ends each corresponding FP32 output lifetime. If a cap is still exceeded or local spill traffic is present, report the route, segment and live fragments to meta for a ruling before changing the issue order.
- **Cost** — The FP32 row sums span the reduction. Early weights add to the live set on the replicated and masked routes. The CTA fold adds a temporary set of row partials and then replaces it with a single normalization factor. The Worked Example gives the per-route caps.
- **Depends on** — ⇐ D0.1, ⇐ D0.2.
- **Verification** — [VERIFY: correctness] For the M0 smoke, require a probe verdict that checks synchronized completion, BF16 output against the formula and zero compiled per-thread local storage for the native routes and Triton pointer-alignment specializations. Record the compiled issue order, segment live-word peaks and any local-memory instructions beside the probe verdict as report evidence.

| Segment | Issue order and wait target [MEASURED] | Fragments allowed to coexist [MEASURED] |
|---|---|---|
| A · Input and lane fold | On the native routes, issue hidden and residual loads ahead of the FP32 add and square chains. The replicated routes also issue the output owners' weight loads ahead of the warp fold. On the masked route, issue the hidden and residual loads and finish the lane's square sum before its first warp shuffle. Weight loads can issue here and in B. | Packed hidden and residual fragments during widening, FP32 row sums as they are formed, lane-local square partials, and address or mask temporaries. Include packed weights where already issued. Each packed input fragment expires after its final widening use. |
| B · Warp fold and publication | Reduce the current row's lane partials by warp shuffle, publish a scalar per warp to shared memory, then rendezvous within that CTA. The masked route overlaps weight loads with this segment, including between publication and the rendezvous for some alignments. The rendezvous waits for the current row's warp partials. | Resident FP32 row sums, the warp scalar and its shuffle partner, address or mask temporaries, and any issued packed weights. Lane-local square partials are consumed by the warp fold. |
| C · CTA fold and factor | Native threads reread the warp partials and fold them locally after the rendezvous. The masked route folds the shared partials with a subset of lanes, publishes the CTA total to shared memory and rendezvouses again before the lanes read that same row's total. Form the inverse RMS after the total is available. | Resident row sums and early weights, shared-read and fold temporaries, and address or mask state. The available partials are consumed into the row total, which expires when forming the inverse RMS. |
| D · Scale, convert and store | The single-stripe native route issues its weight loads here. Output owners use the inverse RMS and weights, convert the results to BF16 and store them. Triton variants with a shared output layout conversion exchange packed BF16 between the conversion and global stores. | The inverse RMS, remaining FP32 row sums, weight fragments, addresses and output fragments. Each final FP32 product expires at BF16 conversion. Only packed output fragments may cross an output layout exchange. |

[MEASURED] Each reduction handoff consumes the current row of the current CTA. The seed uses no previous-row wait or pipeline prologue. See the Worked Example for disassembly provenance and the budget for each segment.

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** On the delivery tree, run `wl2` first as an isolated real-shape call through `run` on the normal stream. Record route, grid, block, cluster configuration and launch status from the actual call, then synchronize and record completion. Smoke the remaining official workloads and the applicable unaligned route through the same entry point with synchronization. The build-phase probe uses real workload dimensions and records `PROBE PASS max_diff=n/a` only after all required launches complete. Run the synchronization outside the timed evaluation.
- [ ] **Correctness.** [VERIFY: correctness] Submit `M0-gate` as its own row and require the frozen full-suite verdict and complete timing coverage. Apply the per-workload tolerances in §5.
- [ ] **Mechanism-verification line — exact `wl2` launch.** [VERIFY: correctness] Require the smoke's captured dispatch and completed launch to match the aligned `wl2` tuple in the Worked Example exactly, with one device kernel for the call [ESTIMATE, seed dispatch and grid formula]. A different route or launch failure falsifies this line even if the aggregate timing looks healthy. The architecture baseline has no NCU signature and this run has NCU collection disabled. The probe's launch and completion record supplies the mechanism evidence.

**Line rulings**

- **PASS** — Record one line with the observed value or verdict and [MEASURED, job] evidence.
- **N/A** — Remove a line only if runtime evidence establishes structural inapplicability.
- **DEFERRED** — Requires measured reference reachability in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate with a receiving decision and a falsification condition. Correctness and structural completion are rigid. M0 has no later receiving gate in this patch.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and apply §6. Resolve all lines at the final gate.

## 4. Known dead ends

| Entry | Symptom and evidence | Retry precondition |
|---|---|---|
| No evaluated decision | The driver stopped at iteration 0 because the milestone was absent. The trajectory has no evaluated decisions. [Run log](../../run.log) | Start at M0. |
| Prior campaign observation | [MEASURED] B200 submission 106685 timed seven of eight workloads and returned `RUNTIME_ERROR` with empty detail on `wl2`. The diagnosis records successful archived GB300 correctness checks for that source. The cause of the official failure is unresolved. [Campaign record](prior/B200_CAMPAIGN.json) | Start from submission 106583's matching seed and collect the synchronized `wl2` evidence before the suite gate. |

## 5. Global correctness / performance gate

- Correctness — All eight official workloads must pass the card's checks, including output sanity and input integrity. [ESTIMATE, frozen judge parameters] The card uses `abs_error <= 0.01 + 0.01 * abs(reference)` and a matched ratio of at least `0.99` per judged output, with sanity failures applied by the judge. [Frozen judge](eval/leaderboard.py)
- Coverage and timing health — Keep every official workload in the report. Use the frozen locked-clock card and same call boundaries for the cold-L2 CUPTI device geomean. M0 records the reading without a latency cutoff. Use §0's device target for driver comparison and the official B200 SOL result for the campaign score. Use GB300 for correctness, lowering and launch diagnostics.

## 6. Rules

- Choose delivery granularity within M0. Build-phase decision commits receive local build/probe checks and a NEUTRAL ledger row until first whole-kernel correctness PASS. Each evaluated commit records its measurement once. Submit the gate on its own. Keep the signature and resource topology frozen at M0 closure.
- For a multi-decision commit, join the decision IDs with `+` and record the shared budgets and knobs. The bundle receives one reading and one ruling. If a failing bundle is retried, use a changed precondition or unbundle it. If the same bundle fails the whole-machine run twice in a row, unbundle it and use a conservative form to isolate the failing mechanism. Use the placeholder/restoration ledger for temporary deliveries. Restore independent mechanisms one at a time and clear the ledger before gate closure.
- Smoke-check each newly mounted launch-sensitive mechanism before mounting another. If a launch fails, record whether it failed at lowering, launch submission or synchronization. For launch failure or illegal memory access, use the student prompt's sanitizer triage before changing dispatch or retrying the full suite.
- Write observed readings as [MEASURED] with their source. Write derived expectations as [ESTIMATE] with their basis. Keep unpriced SASS descriptions in the decision body.
- L0 and provenance — Read the workspace kernel, supplied `prior/` files, frozen card and harness, milestone and hardware KB. Honor the seed's Apache-2.0 source notice and attribution. The harness blocks protected reference and teacher-only paths and URLs, including undeclared historical kernel trees. Use the harness's L0 rejection rules for protected-source access or copying. Public material may inform technical research in the teacher turn. Code seen online is excluded from the milestone, KB and probes. Hardware-interface examples belong in the KB after GPU certification.
- INFEASIBLE — Compare the failed line metric by metric with the reference. Submit a stopping diagnosis only through the meta channel when its reachability counterproof is BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy bound]. A line reached by the reference in the same resource envelope cannot support that ruling. [Policy](../../../../meta_milestone.md)

**Performance tightness rules (template §B)**

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- Card constants — [ESTIMATE, frozen contract inputs] `H = 7168`, `eps = 1e-6`. Official batch sizes are `wl0 = 7`, `wl1 = 1`, `wl2 = 32`, `wl3 = 18`, `wl4 = 539`, `wl5 = 14521`, `wl6 = 11949` and `wl7 = 64`. The `wl2` UUID is `042aaf83-e452-482a-844f-0267918beaf2`. [Card](eval/leaderboard/problem.json)
- Seed parameters — [ESTIMATE, source-derived expected launch values] Empty batches return directly. Any input or output pointer that misses 32-byte alignment takes the masked Triton whole-row route with a tile of 8192 elements, 8 warps and grid `(B, 1, 1)`. For aligned pointers, the native grid is `(B, P, 1)`, where `P` is the stripe count. Each replica owns `H / P` output columns and reduces the whole row. The extended launch uses the seed's load-balancing cluster scheduling policy.

| Aligned seed regime | Stripes `P` | Threads per CTA | Cluster size |
|---|---:|---:|---:|
| `B ≤ 24` | 4 | 448 | 4 |
| `24 < B ≤ 40` | 4 | 448 | 1 |
| `40 < B ≤ 64` | 2 | 448 | 1 |
| `B > 64` | 1 | 224 | Ordinary unclustered launch |

- Explicit `wl2` case — [ESTIMATE, source-derived] At batch 32 with all four pointers aligned, select the seed's `split_four` route, grid `(32, 4, 1)` (128 CTAs), block `(448, 1, 1)`, extended launch with cluster dimensions `(1, 1, 1)`, and zero dynamic shared memory. Check this aligned path even if another smoke input selects the unaligned route.
- Resource accounting — [ESTIMATE, seed parameters and B200 limits] Aligned CTA scratch is 56 bytes for 448 threads or 28 bytes for 224 threads, derived from one 4-byte scalar per warp. The seed uses clusters of at most 4 CTAs within the portable limit of 8. The thread ceiling alone allows at most 4 resident 448-thread CTAs or 9 resident 224-thread CTAs per SM. Use compiled allocations to check the effective residency against the register, shared-memory and warp ceilings. [Hardware envelope](prior/HARDWARE.md)

**D0.3 seed schedule and non-accumulator working-set caps**

- [MEASURED] The locked GB300 seed capture on 2026-11-27 passed synchronized randomized output and compiled-resource checks on all three native kernel symbols and all 16 Triton pointer-divisibility specializations. The capture SHA-256 matches B200 submission 106583. NVRTC 12.9 and Triton 3.6.0 emitted the GB300 cubins and the separately compiled B200-target cubins. CUDA 13.1.115 `nvdisasm -lrm narrow` supplied the register live ranges. The B200-target evidence is static. [Seed source](prior/submission.py) [Campaign record](prior/B200_CAMPAIGN.json)
- [MEASURED] Count concurrently live 32-bit lane GPR words at each static instruction, excluding only words traced to square-sum, shuffle or CTA-fold partials. Charge the inverse RMS and all unclassified lane GPR words to the cap. Account for uniform registers separately. Segment boundaries are the first warp shuffle, the first CTA rendezvous inclusive in B, and reciprocal-square-root issue inclusive in C. Each cap is the maximum observed per-segment peak across the two targets and all specializations in the named route. Use compiled allocation metadata for occupancy.

| Seed route | A cap | B cap | C cap | D cap |
|---|---:|---:|---:|---:|
| Replicated native, `split_four` and `split_two` [MEASURED] | 37 | 28 | 28 | 31 |
| Single-stripe native, `whole_row` [MEASURED] | 45 | 38 | 36 | 46 |
| Masked Triton, `_unaligned_row` [MEASURED] | 94 | 90 | 89 | 87 |

- [MEASURED] Native SASS publishes warp partials with `STS` and rereads them with `LDS.128`, plus a final `LDS.64` on the replicated routes. Triton uses scalar `STS` and `LDS` for the reduction exchanges and, where the output layout calls for it, `STS.128` and `LDSM` for the packed output exchange. Triton launch metadata on GB300 reports 32 bytes of CTA scratch for the reduction alone and 8192 bytes with the packed output exchange. The compiled images on both targets have zero per-thread local storage and no local load or store instructions.
