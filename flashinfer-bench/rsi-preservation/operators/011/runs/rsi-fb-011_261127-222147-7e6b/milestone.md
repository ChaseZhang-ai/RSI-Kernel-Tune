# rsi-fb-011 milestone

## 0. Problem statement and target

- **Operator** — Dense FP16 GEMM with a transposed weight operand. The frozen workload group is in Worked Example.
- **Architecture reference** — [MEASURED, official B200 board] `arch_baseline.json` and the card's `T_b` rows give a device-window geometric mean of 0.07118616651002772 ms. The reference provides timing only. The frozen eager definition supplies correctness. The matched seed probe supplies local mechanism observations.
- **Target** — [MEASURED, official B200 board] The geometric mean of the card's `T_SOL` rows is 0.0395617509 ms. [ESTIMATE] This is the reference time divided by the board-derived equivalence ratio of 1.7993684514. Official full-group SOL is the promotion criterion. The public leader is listed in Worked Example.
- **Hardware** — Target SM100/SM100a. Use the locked SM103 runner for correctness and mechanism diagnostics. Cross-compile the exported source for SM100. Use the B200 ceilings in Worked Example for all candidates.

target_window: device
target_ms: 0.0395617509

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Layout |
| --- | --- | --- | --- |
| A | M × K | FP16 | Row-major with K contiguous |
| B | N × K | FP16 | Row-major with K contiguous |
| C | M × N | FP16 | Row-major with N contiguous |

- **Equation** — `C[m,n] = sum_k A[m,k] * B[n,k]`, returned in FP16. The eager reference is `torch.matmul(A, B.T)`.
- **Interface** — `run(A, B, C)` writes the entire result into caller-allocated C. Preserve the frozen ABI, workload set, integrity checks, and device timing protocol.

## 2. Decision DAG + phase order

| Phase | Decisions in priority order | Closing gate | Goal |
| --- | --- | --- | --- |
| M0 | D0.7 | `M0-gate` | Qualify the input seed and freeze the dispatch, data flow, and resource topology. |
| M1 | D1.1, D1.2, D1.3, D1.4 | `M1-gate` | Test independent supply-lookahead, masked-warp residency, and persistent writeback hypotheses, then verify the seed's D0.7 schedule and register live sets. |

The M1 entries share only the prerequisite D0.7 and start after M0 closes. Isolate each hypothesis on the qualified seed or the latest fully graded incumbent. Submit each viable variant as its own native RSI decision and proceed to the next eligible sibling while official results are pending. Check `prior/B200_CAMPAIGN.json` for exact-source history and pending trials before choosing the next setting.

## 3. Decision details

### D0.7 Qualify the full-coverage seed and freeze its topology

- **Action** — Adopt the existing runnable source identified in Worked Example and certify its dispatch, single-kernel destination passing, and FP32 accumulation paths. [VERIFY: correctness]
- **Purpose** — Restore an actionable first phase on the exact official full-coverage artifact and establish the resource and launch contract for independent tuning.
- **Trigger condition** — The history is empty and the workspace source matches the campaign seed. Obtain a whole-machine smoke certificate on that tree before the standalone gate. Include the historical failure workloads in the named mechanism probes.
- **Cost** — One whole-card smoke, workload-matched launch and mechanism probes, and one whole-card correctness gate. Reuse the seed checkpoint and record the certificate and artifact identity in the decision record.
- **Depends on** — The seed identity and frozen card in Worked Example.

**Topology and consumption ledger.** The dispatch predicates are single row, exact complete direct tiles, partial narrow direct tiles, padded weight-first direct tiles, and the persistent regime, with priority and starting values in Worked Example. Each output tile has one reduction owner through the final FP16 write. There are no inter-kernel intermediates and no completed MMA output reused as a multiplicand. The running FP32 chain stays in lane registers on warp MMA and in TMEM on CTA tensor cores. All feed addresses are affine [GATHER: none]. The persistent path has one MMA role [PHASE: none] and per-slot ready/free and done/released handoffs [SYNC: mbarrier-pipeline]. The other paths have no independent producer warp streaming operands to a consumer role.

The access atoms below are [MEASURED, matched GB300 job d06-current.WGtyqil4]. The frozen topology specifies the allocation classes and consumer relationships. Stage counts and persistent output slice widths are tunable starting settings. A supply stage corresponds to a complete K beat of the same consumer tile.

| Route and shared buffer | Write / read faces | Issue order, reuse, and live set |
| --- | --- | --- |
| Scalar reduction and reused packed-output scratch [SOURCE: smem] | Scalar STS / LDS for warp partials, then packed STS.64 / LDS.U16 for output exchange | Publish the current tile's warp partials before the cross-warp combine. After that reader finishes, reuse scratch for output. The pack retires the FP32 payload fragment by fragment. Addresses and the current products or partials are the upstream register live set. |
| Warp MMA, A/B stages [SOURCE: smem] | Pointer-load payload via vector STS on the complete single-stage route or async LDGSTS on the masked route. Both feed LDSM and warp MMA. | Single stage waits for the current operand pair. The masked route prefills the ring and consumes the current pair issued earlier while future copies can progress. Reuse follows the previous read of the slot. Keep only live fragments, the FP32 chain, and address/mask state. |
| Warp MMA, packed output exchange [SOURCE: smem] | STSM / vector LDS | Drain pending operand copies before reusing storage for the packed current tile. End operand-fragment live ranges before packing. |
| Direct CTA tensor core, A/B stages plus barrier state [SOURCE: smem] | Async LDGSTS on the exact full-row pointer route or TMA bulk copies on the weight-first route. Both feed shared-descriptor tcgen05 MMA. | Prefill paired supply. The current MMA waits for current operands. The prior beat's completion permits slot refill while the current beat is in flight. Final completion precedes TMEM readback. The register live set comprises address, descriptor and phase state while one FP32 tile stays resident in TMEM. |
| Direct CTA tensor core, packed output exchange [SOURCE: smem] | Vector STS / LDSM on full-row, scalar STS / LDS.U16 or STSM / vector LDS on weight-first | After the last MMA, read the completed tile, pack, publish, and consume the exchange. Weight-first writes C in the original row-major orientation. Only current epilogue fragments and addresses remain live. |
| Persistent A/B stage rings and readiness/free state [SOURCE: smem] | Paired TMA bulk copies / shared-descriptor tcgen05 MMA. Shared phase state carries arrivals and waits. | Start from free stages. The consumer waits for the current beat from the supplier. Refill waits for the previous lap's last read of the slot. Advance supply while the current MMA runs. Keep descriptor, address and phase state in registers through the reduction. |
| Persistent packed FP16 output stage and slot state [SOURCE: smem] | Vector STS / TMA bulk store, with slot completion and reuse in shared phase state | Drain the completed tile while MMA can fill the alternate FP32 TMEM slot. The epilogue waits for the current tile and the next MMA reuse waits for the previous tile's release from that slot. Wait for the previous async store before overwriting its shared slice. Only one output slice is read back and packed at a time. |

### M0 Gate

- [ ] **Smoke certificate** [VERIFY: correctness] — Before submitting `M0-gate`, launch and synchronize the frozen entry for every real card workload on the exact gate tree through the locked SM103 runner. Cover every dispatch route, including the historical failure rows. Record the certified probe verdict, tree, and workload coverage.
- [ ] **Correctness** [VERIFY: correctness] — Submit the standalone `M0-gate` row with unscoped whole-card correctness and integrity PASS on that tree.
- [ ] **Architecture conformance** [VERIFY: correctness] — Match the route, output ownership, allocation classes, wait targets and buffer-reuse relations in the topology ledger using the executed probe and SM100 build artifacts. Confirm B200 residency including compiled shared memory, registers, TMEM and driver rounding. Include SASS observations in the probe evidence.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Require a certified topology probe for paired persistent supply, two safely alternating TMEM slots, and sliced output drain. For the other routes require the corresponding ownership and accumulation path with the tail predicates in Worked Example. Report the seed-matched tensor-activity and spill observations where the scoped profiler is available. Use `stall_barrier` for attribution when collected. The board has no barrier signature, so the observed handoff and matched compile/launch evidence govern the check.

### D1.1 Tune persistent operand lookahead in the narrower-column regime

- **Action** — Sweep the explicit operand-ring depth on the narrower-column persistent specialization with the tile, warp roles, output slice, and CTA mapping fixed.
- **Purpose** — Test whether a shorter lookahead reduces startup and stage-management cost in the official two-row-tile workload group. The relevant B200 timing evidence and candidate bounds are in Worked Example.
- **Trigger condition** — Start from the smoke-qualified seed. The historical official timings for this regime show the largest broad low-row gap in the supplied workload trace. Read pair-ready and slot-free evidence on a representative real workload before interpreting the timing.
- **Cost** — Fewer resident operand pairs may expose TMA arrival later in the reduction. The reduced shared-memory bill alone leaves the selected configurations in the same one-CTA residency band. The hypothesis is falsified if the measured B200 rows fail to improve or the phase mechanism/correctness fails.
- **Depends on** — ⇐ D0.7.

### D1.2 Reduce shared-memory residency pressure on masked warp MMA

- **Action** — Reduce the compiler pipeline depth by one setting on the partial narrow warp-MMA path, holding its tile, warp count, FP32 chain and masked output contract fixed.
- **Purpose** — Test whether one fewer physical operand slot increases resident CTA capacity and clears the thin final scheduling wave over the fixed output grid.
- **Trigger condition** — The masked route's compiled seed shared footprint limits CTA residency. Test the bounds in Worked Example. Require SM100 compiled evidence of a smaller physical ring and sufficient aggregate resources for the extra CTA residency before attributing any gain to this mechanism.
- **Cost** — Shallower prefetch can expose weight-stream latency. Check that both operands still feed the same warp MMA, with async staged supply, valid masks and zero spills. The hypothesis is falsified if the predicted residency increase fails to compile or the matched B200 rows fail to improve.
- **Depends on** — ⇐ D0.7.

### D1.3 Widen persistent output slices for the large-row workloads

- **Action** — Test the wider existing output slice on the large-row persistent specialization, keeping the MMA tile, supply ring, warp roles and CTA mapping fixed.
- **Purpose** — Reduce per-tile TMA output transactions and store waits while the consumer continues to use the alternate accumulator slot.
- **Trigger condition** — The smallest store slice is active on the large-row group. The official workload trace shows headroom on those rows. Require fewer output transfers per tile and the same output descriptor coverage and slot handoff.
- **Cost** — The wider shared slice adds epilogue shared memory and FP32 readback liveness. The existing TMEM allocation still limits residency to one CTA per SM. Reject a spill or a resource overrun and falsify the performance hypothesis if matched B200 rows fail to improve.
- **Depends on** — ⇐ D0.7.

### D1.4 Verify the D0.7 schedule and segmented live sets on the qualified seed

- **Action** — Certify the wait targets and the register working sets as paired predicates on the qualified D0.7 seed.
- **Purpose** — Detect serialized operand delivery, premature buffer reuse, and register spill in the schedule that supplies and drains the seed's FP32 accumulator.
- **Trigger condition** — At the end of the decision DAG, use the qualified seed's matching compiled artifacts and rerun the scoped probe on its exact source. The board reference supplies timing. Use the seed for mechanism evidence.
- **Cost** — One scoped compile and launch check, live-range accounting, and local profiling. On a cap miss or spill, first end each upstream FP32 fragment's register lifetime at conversion and remove duplicate packed fragments. If the miss persists, shorten the lifetime of address and phase temporaries across waits while preserving their targets. Recheck the same segments and spill metrics after each attempt. If either check still fails, record the first failing segment and return its evidence to meta. [ESTIMATE] A future priced D0.7 reopen could incorporate these paired predicates into M0 on the exact tree where the miss is reproduced.
- **Depends on** — ⇐ D0.7.

[MEASURED, matched seed job d06-current.WGtyqil4, compiled schedule and register-liveness transcription] A beat is one K tile at the consumer's granularity. Track the producing iteration and slot phase for each wait. The seed starting depths and per-segment caps are in Worked Example.

| Segment | Wait target and overlap | Live fragments |
| --- | --- | --- |
| Persistent supply and MMA handoff | Startup can issue into the initially free operand ring up to its configured depth. The first MMA needs completion of the first pair only. In the steady state, the consumer waits for the current beat's pair from the independently advancing supplier. The pair can be issued in an earlier consumer round. The supplier refills a slot only after MMA completion for the beat from the previous ring lap, allowing supply for later beats during the current MMA. | Supply holds the pair's address, descriptor and slot-phase state. MMA holds the operand descriptors, destination handle and phase state. Operand payload stays in shared memory and the FP32 chain in TMEM. |
| Persistent tile wait and first readback | Drain waits for the current output tile's final MMA commit. MMA waits for release of the earlier tile that owned its destination slot. The first use of each slot is initially available. Draining the current tile can overlap MMA on the next tile in the alternate slot. | The tile wait carries output coordinates and slot state. The first readback may add one FP32 slice and its progressively packed FP16 fragment. |
| Persistent subsequent slices and release | Each pack waits for the TMEM readback issued for that same slice. The shared output slice waits for the previous store's shared-memory read before overwrite, including the previous tile's last store on the first slice of a new tile. The new slice's readback and conversion can run ahead of that store wait. Release the current TMEM slot after its last slice is extracted and published. Drain the final store before kernel exit. | A later slice carries its own FP32 readback, packed fragment, and addressing or store state. Conversion ends the corresponding upstream FP32 live range. Release and final drain carry only bookkeeping and store state. |
| Direct CTA tensor core | The first paired beats issue in the prologue. Each iteration waits for its current pair, issued by the prologue or a prior iteration. After issuing the current MMA, wait for the previous beat's MMA before refill. Wait for the final current-tile MMA before readback, and drain outstanding async pointer copies before shared-memory reuse on the pointer path. | Setup and supply carry addresses, descriptors and phase state. Issue adds the current TMEM destination handle and keeps one FP32 chain in TMEM. At readback, keep the current FP32 and packed FP16 epilogue fragments with write addresses until their last use. |
| Direct warp MMA | The exact path publishes the current beat in the same iteration before reading it. The masked path consumes the current pair issued in the prologue or a prior iteration, while later copies can progress. Refill a slot after its last shared-to-lane read. Drain the outstanding copies before reusing shared storage for the current output tile. | Supply carries operand-load fragments or copy addresses and masks. Issue carries the current operand subfragments with the FP32 lane accumulator and address or mask state. The output exchange carries the current pack and store fragments after the operand fragments retire. |
| Scalar | Wait for the current tile's warp partials before the cross-warp combine. Reuse the exchange after the partials' last read, for packed writeback of that same tile. | Products and reduction partials coexist with addresses in reduction. Combine carries warp partials and exchange addresses. The pack carries the current FP32 result fragment, packed FP16 and output addresses. |

Check the compiled dependency and slot phases alongside the per-segment maximum of live vector-register words, counting packed FP16 and excluding only live FP32 accumulator fragments. Report uniform registers separately. A count above the worked-example cap, a wait for the wrong generation, or a spill falsifies the corresponding seed predicate. Keep compiler liveness transcription in the probe report.

### M1 Gate

- [ ] **Correctness** [VERIFY: correctness] — Require unscoped whole-card correctness and integrity PASS on the gate tree. Require complete official timings for any source promoted as the new B200 incumbent.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Attach the certified probe and SM100 footprint for each evaluated variant. Require the specified physical depth and stage handoff for D1.1, the smaller ring and increased B200 residency capacity for D1.2, or the reduced slice count with safe output reuse for D1.3. Record any falsified hypothesis against its candidate tree. Credit a speedup to a lever only when its evidence shows the lever took effect.
- [ ] **D1.4 mechanism-verification line** [VERIFY: correctness] — Require a certified seed probe with the per-segment wait targets, prologue depths and live-word cap checks, zero compiler spill, and zero local load and store sectors in the profiled scope. Require the Worked Example `tensor_pct` lower bounds on the matched SM103 seed scopes as an overlap backstop [VERIFY: ncu-direct]. Record `stall_barrier` for attribution.
- [ ] **Performance health** — [ESTIMATE] On the comparable official B200 device window, the full-group geometric mean is at most 0.1021861665 ms, the [MEASURED, official B200 board] reference plus the fastest workload's 0.0310 ms `T_SOL`. This detects a full low-row-call-sized overrun while permitting intermediate results above reference parity. The §0 device target is the tightened line. Use each candidate's official full-group SOL to rank it and matched workload rows to test the mechanism hypothesis.

**Gate rulings for both phases**

| State | Evidence and action |
| --- | --- |
| PASS | Record the passing line once with its [MEASURED] job or official submission. |
| DEFERRED | For an applicable performance line, require [MEASURED] reference reachability in the same resource envelope, measured lack of response within this phase with an explanation, and a named receiving gate with a falsification check. Correctness, topology and a lever owned by the current phase must close here. |
| INFEASIBLE | Apply the Rules reachability clause and record a metric-by-metric reference comparison. The last structural gate must resolve each deferred line or give this final ruling. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- [MEASURED, current run log] The inner loop ended with `EXHAUSTED` before its first evaluation because the milestone was missing. No candidate in this run has a measured rejection.
- [MEASURED, official B200 campaign] The historical failures in Worked Example belong to the identified submission trees. The earlier bundled result supports bundle-level attribution only. Submission 107615 resolves full coverage, so check the named rows on every changed artifact.

## 5. Global correctness / performance gate

- **Correctness** — Require the frozen SOL comparator, workload-specific overrides, integrity checks, and all card workloads. A scope is evidence for a named mechanism or failure. Full official coverage requires a correct, non-disqualified result with a finite positive device time for every workload.
- **Performance** — Judge the driver target on the card's full-group device-window geometric mean. Promote candidates by official full-coverage B200 SOL only and retain the strongest verified artifact. GB300 mechanism and correctness runs are diagnostic. Where the receipt omits individual workload times, keep the performance attribution pending until matched B200 readings are available.

## 6. Rules

- **Delivery and accounting** — Delivery granularity follows the DAG. Each independent M1 candidate gets a separate commit and correctness record. Record one measurement and its source for each delivery. Build-phase self-checks use `NEUTRAL` and a local compile/probe until whole-card PASS. Submit gate rows separately. For a bundle record its joined decision IDs and shared resource budgets. Unbundle if the same whole-machine bundle fails twice. Smoke-test each newly mounted launch-risk mechanism separately. Use official B200 evidence for the performance ratchet and retain the confirmed seed while distinct correct candidates are queued.
- **Evidence** — Label numerical evidence [MEASURED] with its source and estimates [ESTIMATE] with their derivation. Match observations to source hash, workload, architecture and timed boundary. Local speed cannot promote or rank a B200 candidate. Keep the source portable and the card and integrity checks intact.
- **Source boundary** — Read the furnished card, admitted local `prior/` and applicable `hw_kb/triton/sm100/`. Reuse implementation text from a prior only with permission from its license. Public materials may inform original prose. Protected reference implementations and online implementation bodies are excluded from the milestone, KB and probes. Reject copied protected implementations and harness changes under the existing guards.
- **INFEASIBLE** — Give a metric-by-metric reference comparison. Request the final stop only through meta diagnosis with driver-supported blocked reachability. A metric met by the reference in the same resources does not establish infeasibility.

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

### Card group and official evidence

[MEASURED, frozen `eval/leaderboard/problem.json`] The group has 43 FP16 workloads, N = 28672 and K = 4096.

| Card entries | M values in card order |
| --- | --- |
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl30 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16 |
| wl31–wl42 | 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- [MEASURED, official B200 submission 107615] `prior/B200_CAMPAIGN.json` records SOL 0.405368 and 43/43 timed. The current `kernel.py` and furnished `prior/submission.py` match SHA-256 `de19cd42c6a4fc66805bf17441f133f9887ebbb7d5481f53e3d7e95631ce8eb5`. The public B200 leader recorded in the campaign is 1.000000. The seed receipt has coverage and aggregate score. The per-workload timing examples below come from the separately identified historical official trace and the card's reference rows.

| Earlier B200 submission [MEASURED, `prior/B200_CAMPAIGN.json`] | Coverage and observed failure |
| --- | --- |
| 107427 | 42/43 timed. wl29 (M = 24, `63685675-d12d-48c3-b9cb-3f9267730506`) reported RUNTIME_ERROR on the D0.1+D0.2+D0.3+D0.4 bundle. |
| 107428 | 42/43 timed. wl30 (M = 16, `787cce2f-8971-4c13-94a7-860e15cc5f3a`) reported RUNTIME_ERROR. |
| 107479 | 42/43 timed. wl24 (M = 64, `995bbfe6-34a2-423d-8539-daa8bfa84483`) reported RUNTIME_ERROR. |

### Seed settings and checks

[MEASURED, seed source and matched local job d06-current.WGtyqil4] Registration order is top to bottom. The SM103 scope job compiled and synchronized representative launches and cross-compiled those specializations for SM100. These are starting values. The physical stage count can differ from the Triton launch setting.

| Input predicate | Route and tile M × N × K | Launch warps / stage setting | Persistent output slice / row-tile group |
| --- | --- | --- | --- |
| M = 1 | Scalar FP32, 1 × 4 × 4096 | 4 / none | — |
| M = 16 | Exact unmasked warp MMA, 16 × 64 × 128 | 4 / 1 | — |
| M = 64 | Exact unmasked CTA tensor core, 64 × 64 × 64 | 4 / 4 | — |
| 1 < M < 16 | Masked warp MMA, 16 × 64 × 128 | 2 / 4 (3 physical at wl31) | — |
| 16 < M ≤ 32 | Weight-first CTA tensor core, 32 × 64 × 128 | 4 / 3 | — |
| 32 < M < 64 | Weight-first CTA tensor core, 64 × 64 × 64 | 4 / 4 | — |
| 64 < M ≤ 128 and 256 < M ≤ 1024 | Persistent, 128 × 256 × 64 | 4 default / 4 | 64 / 8 |
| 128 < M ≤ 256 | Persistent, 128 × 128 × 64 | 4 default / 6 | 64 / 8 |
| 1024 < M ≤ 4095 | Persistent, 128 × 256 × 64 | 4 default / 4 | 32 / 24 |
| M > 4095 | Persistent, 128 × 256 × 64 | 4 default / 4 | 32 / 16 |

- [MEASURED, matched local job d06-current.WGtyqil4] The persistent binaries launch with 8 compiled warps, including the two specialized worker roles. SM100 dynamic shared/TMEM examples are 65,552 bytes/64 columns for wl24, 12,288 bytes/0 for wl30, 61,440 bytes/0 for wl31, 213,124 bytes/256 for wl0, and 204,900 bytes/512 for wl40. The scoped capture reported zero local load/store sectors on the listed routes. The seed tensor-pipe activity observations include 39.67–40.12% on wl0, 15.29–16.12% on wl31, and 85.51–85.89% on wl40. The activity values describe the seed on SM103.

### D1.4 seed schedule and register checks

| Seed scope | Prologue and wait settings [MEASURED, d06-current.WGtyqil4 Triton IR and PTX] |
| --- | --- |
| Scalar wl34 and exact warp MMA wl30 | Zero prefetched K beats. The warp path publishes its single stage within the consuming beat. |
| Masked warp MMA wl31 | Three paired K beats issued before the first read, six copy groups in total. The consumer wait leaves four younger groups pending and the exit drain leaves zero. |
| Exact CTA tensor core wl24 | Three pairs issued before the first MMA and a fourth pair issued after it, before the steady loop. The copy waits leave four younger groups pending. The final copy drain leaves zero. |
| Weight-first CTA tensor core wl26 and wl29 | Three and two paired beats, respectively, issued before the first MMA. The prologue issues one further pair after that MMA and before the steady loop. Each pair's arrival is observed through its own slot and phase. |
| Persistent wl0 and wl37/wl39/wl40 | Six initially free paired stages on wl0 and four on wl37/wl39/wl40. There is no fixed fill-before-consume barrier. Require the first pair before the first MMA and verify ordered rollover into the next ring lap. Alternate two TMEM slots, so the release wait targets output tile ordinal minus two on reuse. The output-store wait drains the previous shared read to zero pending. |

| Persistent scope | Supply / MMA handoff / tile wait / first slice / later slices / release and drain [MEASURED, d06-current.WGtyqil4 local live-range capture] |
| --- | --- |
| wl0 | 5 / 4 / 21 / 35 / 41 / 14 |
| wl37 | 5 / 4 / 20 / 35 / 37 / 14 |
| wl39 and wl40 | 5 / 4 / 20 / 28 / 26 / 10 |

Use the measured peaks as upper bounds for the corresponding persistent seed scopes, in non-accumulator vector words per lane. The first-readback total, including FP32 payload, reaches 87 words on wl0/wl37 and 48 on wl39/wl40 [MEASURED, same capture].

| Direct scope | Observed total vector words per lane by segment [MEASURED, d06-current.WGtyqil4 local live-range capture] |
| --- | --- |
| wl24 exact CTA tensor core | 30 / 30 / 36 / 37 |
| wl25/wl26 and wl29 weight-first CTA tensor core | 20 / 4 / 10 / 37 and 16 / 4 / 11 / 27, respectively |
| wl30 exact warp MMA | 58 / 58 / 56 / 14 |
| wl31 masked warp MMA | 31 / 65 / 65 / 25 |
| wl34 scalar | 44 / 10 / 7 |

[ESTIMATE, conservative bounds from the measured total live words] For direct routes use each listed total as an upper bound on that segment's non-accumulator count. Segment boundaries are the first operand shared write or copy issue, first MMA, and first final readback or FP16 conversion. For scalar the boundaries are the first warp-partial publication and the output conversion. These are live-word caps for the seed check.

[ESTIMATE, local overlap backstop] Require `tensor_pct` ≥ 35% on wl0 and ≥ 81% on wl40 during matched locked SM103 profiling. The floors round down the measured seed minima minus four percentage points and catch a roughly five-point collapse. [MEASURED, matched local job d06-current.WGtyqil4] The corresponding seed minima are 39.67% and 85.51%, with zero local load and store sectors. Use the observed wait targets and live sets to attribute a failure.

### B200 hypothesis priority and resource bills

The [MEASURED, official B200] historical times below are from `prior/baseline-b200.json` collection submission 106080. `T_b` and `T_SOL` are the matching frozen card rows. Compare each new candidate to submission 107615 or a newer verified incumbent with workload-matched official evidence.

| Priority | Targeted workload evidence [MEASURED] | Starting experiment and falsification [ESTIMATE] |
| --- | --- | --- |
| D1.1 | wl0–wl15, 16 rows. Historical candidate 0.08213–0.083808 ms versus `T_SOL` 0.0321–0.0336 ms. | Test explicit stages 5 and 4 from 6. Each complete K beat costs `2 × (128 + 128) × 64 = 32,768` operand bytes. Expected dynamic shared is 176 or 144 KiB for operands and output, plus barrier state and any padding. Keep TMEM at 256 columns and budget one active CTA. Check reduced live ring depth with unchanged phase ordering. Reject insufficient lookahead if the targeted official rows fail to improve. |
| D1.2 | wl31–wl33, wl35 and wl42, 5 rows. Historical candidate 0.059126–0.059720 ms versus `T_SOL` 0.0310–0.0311 ms. | Test launch depth 3 from 4 and verify the physical ring. At 448 CTAs over 148 SMs, seed shared of 61,440 bytes permits at most 3 simultaneously resident CTAs per SM, leaving at least 4 of the grid CTAs to wait for a slot. A capacity of 4 resident CTAs per SM removes that aggregate constraint. Require total effective per-CTA shared at most 58,368 bytes including reservation and rounding, enough compiled registers/warps for 4 CTAs per SM, and zero spill. Falsify the hypothesis if the extra residency is unavailable or the official rows fail to improve. |
| D1.3 | wl39, wl40 and wl41, 3 rows. Historical candidate 0.35643, 1.286964 and 0.39906 ms versus `T_SOL` 0.2666, 1.0627 and 0.3089 ms respectively. | Use width 64 from 32. A 256-column tile drains in 4 slices from 8. Expected dynamic shared rises by 8,192 bytes to about 213,092 bytes, as observed for the same width on wl16. TMEM remains 512 columns with one CTA per SM. Check output transfer count and zero spill. If wider readback or descriptor handling offsets the saving on the matched official rows, the hypothesis is falsified. |

- [ESTIMATE, supplied B200 hardware ceilings] Per CTA shared is 48 KiB default or 227 KiB opt-in, with 228 KiB total per SM. Count static, dynamic, reservation, padding and allocation rounding. Bound residency by 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, with 255 registers per thread and 1,024 threads per CTA. These variants use one-CTA launches without clusters. Budget 512 rounded TMEM columns per SM and 180,000,000,000 HBM bytes including harness, framework, native workspace and runtime headroom.
- [ESTIMATE, B200 schedule] Query the active device SM count. Clamp persistent work and any per-SM allocation to the smaller of that count and `FK_TARGET_SMS` when provided, which is 148 locally. Default to the queried count on the grader. Normalize every performance resource model to B200 capacity 1.0. The actual numerical path is dense FP16 operands with FP32 accumulation.
