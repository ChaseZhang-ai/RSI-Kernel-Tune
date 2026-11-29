# rsi-fb-005 milestone

## 0. Problem statement and target

- FlashInfer-track SOL-ExecBench FP16 GEMM. The fixed workload group is in Worked Example and the frozen card is `eval/leaderboard/problem.json`.
- Architecture reference for timing — the board's `T_b` over the full group [MEASURED] 0.014949060133160351 ms device geomean on B200, from `arch_baseline.json`. The device window is the single-call CUPTI kernel span under the card's locked clocks and cold-L2 protocol. `gpu_entry.sh` and `eval/bench.py` run the frozen card. The definition's eager matmul is the correctness judge.
- Official objective — [MEASURED] match the public leader's 0.915728 B200 SOL from `prior/B200_CAMPAIGN.json`. The separate RSI stop threshold below is the configured device-time geomean from the diagnosis, equivalent to [ESTIMATE] 9.4556% of the measured board baseline by division.

target_ms: 0.0014135234
target_window: device

- Hardware — grade on NVIDIA B200 (SM100/SM100a, [MEASURED] 148 SMs per the B200 profile). The profile gives [ESTIMATE] 2.5 PFLOP/s dense FP16 and 8 TB/s HBM as peak ceilings. Use local GB300 (SM103) for compile, smoke, correctness and mechanism checks, with the target resource limits from `prior/HARDWARE.md`.

## 1. Problem contract (Math Spec)

- `A[M,K]` and `B[N,K]` are FP16 matrices with the reduction axis in the trailing dimension. `C[M,N]` is FP16 in logical row/column order.
- Each `C[i,j]` equals the FP16 output of the dot product of row `i` of `A` and row `j` of `B`, summed over the full reduction axis. `run(A, B, C)` writes into caller-provided `C` on the supplied device and current stream.

## 2. Decision DAG + phase order

| Phase | Root | Delivery | Closing gate |
| --- | --- | --- | --- |
| M0 | `D0.1` | Runnable seed-backed dispatch with route and resource validation | `M0-gate` |

## 3. Decision details

### D0.1 Seed-backed dispatch [VERIFY: correctness]

- **Action** — Use the SHA-matched official seed as the control and validate the shape- and layout-based dispatch starting with the failed workload cohort in Worked Example.
- **Purpose** — Establish a runnable foundation with full official coverage while isolating a changed route from other launch and runtime factors.
- **Trigger condition** — The run lacks an M0 root and the latest official trial lost coverage. First run the priority cases through the seed's normal entry, record the selected route and completed launch, and check outputs with the card judge. Compare a proposed route change against that control on each affected case and its same-geometry peers, where available. Isolate one dispatch change per comparison and record the first failing stage (compile, launch, synchronization, or value check). Carry the seed route for cases with no evidence supporting a change.
- **Cost** — Route-attributed smoke and correctness checks on GB300 plus an official B200 evaluation of the exact candidate source. Dispatch preserves the seed's FP32 accumulation and direct FP16 output. Account for the native clustered reduction's CTA resources and shared exchange, and the descriptor paths' staged operands, accumulators, and epilogue resources before launch. A resource-ceiling breach, failed route completion, or wrong output falsifies the candidate for the affected case.
- **Depends on** — None.

| Dispatch contract | Seed-backed decision |
| --- | --- |
| Algorithm and output | A nonempty call selects one launch and directly writes the destination. Keep the layout/alignment guard and its stride-aware route, single-row reduction, compact clustered MMA routes, and descriptor-based tiled and persistent routes represented by the checked-in seed. The empty-row path has no launch. |
| Resource topology | Inherit each selected route's compute and exchange topology from the seed. Intermediate consumption-path ledger — none, because completed accumulators feed a reduction or output conversion and store. There is no intermediate-tensor ABI between kernels. Dispatch adds no inter-kernel scratch allocation. |
| Scheduling bound | Keep the seed's tile and launch choices as control values. Apply the effective SM count to persistent workers, splits and per-SM workspaces. Use the minimum of the queried count and `FK_TARGET_SMS` when set, and the queried count otherwise. The existing persistent worker sizing is the dispatch site to check for this cap. Check compiled resource metadata where available and use the strictest per-CTA and concurrent per-SM limits in `prior/HARDWARE.md`, including the HBM budget and runtime headroom. Derive the architecture from the device and cross-check the exported source for SM100. |
| Dispatch scope | [SYNC: none] [GATHER: none] [PHASE: none] for the host route selector. The seed's intra-kernel mechanisms are inherited through the selected route. |

### D0.2 Seed route resource topology [VERIFY: correctness]

- **Action** — Close the inherited M0 route contract with the seed's buffer ownership, access atoms, wait targets and segmented live-set budgets.
- **Purpose** — Verify the exchange and overlap paths independently of route selection, output correctness and elapsed time.
- **Trigger condition** — Dispatch delivery is available and the M0 gate is still open. Use the SHA-matched seed signatures in Worked Example, including both fallback specializations and both cluster reduction forms. [ESTIMATE] Apply each observed contract to the delivery at the matching starting configuration and check the SM100 lowering for differences.
- **Cost** — Route-attributed compilation, smoke, register-lifetime inspection and NCU on the matching route representatives. Charge each shared buffer for its lifetime, including barriers and epilogue exchanges, and include concurrent CTA allocations under the B200 limits. In matching live segments, shorten address and predicate lifetimes first, then release fragment and conversion temporaries at their last use. Persistent over-cap or spill evidence after those steps falsifies the budget and keeps M0 open for meta review.
- **Depends on** — ⇐ D0.1.

[MEASURED, jobs seed-topology.PyV7KzqT and seed-topology.PyV7KzqT-align] Buffer endorsements and access atoms below come from the seed's compiled SASS and Triton lowering. Each row names its consumers. All buffers are internal to a launch.

| Route and shared buffer | Ownership and lifetime | Write atom | Read atom |
| --- | --- | --- | --- |
| Single-row reduction, warp partials [SOURCE: smem] | CTA-local warp-leader slots, live from warp reduction through CTA output reduction | Scalar FP32 `STS` | Pairwise `LDS.64` by the output reducers |
| Clustered MMA, padded warp-partial tiles [SOURCE: smem] | Per-warp slice of CTA-local scratch, live from fragment publication through the CTA fold | Scalar `STS` for the swapped variant, `STS.64` for the normal variants | `LDS.128` for the CTA fold |
| Clustered MMA, rank inbox [SOURCE: smem] | Output-owner CTA, sender-indexed FP32 packets, live from publication through the owner's rank fold. The peer-only form retains the self contribution in registers. | Remote vector `STAS.128` | Owner-local `LDS.128` after the receive wait |
| Clustered MMA, receive barrier [SOURCE: smem] | Output-owner CTA, initialized for the current tile's incoming packets, live through the owner fold | Barrier init/expected bytes and completion by remote vector stores | Owner consumer's phase check |
| Descriptor routes, A and B operand rings [SOURCE: smem] | CTA-local, separately staged A and B slots, each live from TMA issue through the consuming MMA chain | `UTMALDG.2D` | `UTCHMMA` shared descriptors |
| Descriptor routes, readiness and retirement barriers [SOURCE: smem] | CTA-local stage readiness and alternating MMA retirement slots, live through the K drain of the current output tile | Barrier initialization, TMA expected-byte arrival and completion, MMA completion via `UTCBAR` | `SYNCS.PHASECHK` on the corresponding slots |
| Descriptor routes, TMEM allocation handoff [SOURCE: smem] | CTA-local compiler-managed allocator mailbox and coordination state at allocation/release | Allocation-result publication and scalar `STS` control stores | Scalar `LDS` by allocation consumers |
| Descriptor tiled route, output staging [SOURCE: smem] | CTA-local FP16 output tile, live through TMA read completion | Matrix `STSM` | `UTMASTG.2D` |
| Descriptor persistent route, output layout exchange [SOURCE: smem] | CTA-local FP16 exchange in recycled operand storage after the final MMA drain, live through the masked global-store layout conversion | `STS.128` | `LDSM` |
| Fallback with noncontiguous tensors, A and B operand exchange [SOURCE: smem] | CTA-local separate input tiles, live from cooperative publication through register operand loads for the same K beat | `STS.128` | `LDSM` |
| Fallback with misaligned contiguous tensors, A and B operand exchange [SOURCE: smem] | CTA-local A tile and B layout exchange, live through register operand loads for the same K beat | Scalar `STS.U16` for A, packed-word `STS` for B | `LDSM` for A, scalar `LDS` for B |
| Strided fallback, output layout exchange [SOURCE: smem] | CTA-local FP16 exchange reusing operand scratch after contraction, live through strided output addressing and store | Scalar `STS` | Scalar `LDS` |

[MEASURED, jobs seed-topology.PyV7KzqT and seed-topology.PyV7KzqT-align] Pair the compiled issue and wait relations with the live segments below. The descriptor routes use [SYNC: mbarrier-pipeline]. Native reductions and strided exchanges rendezvous within the CTA, with a separate one-shot cluster publication and receive for clustered MMA. [GATHER: none] [PHASE: none].

| Route | Issue order, wait targets and latency hiding | Segmented live set, in cap order from Worked Example |
| --- | --- | --- |
| Single-row reduction | Global A and B loads overlap each other and feed the register FP32 dot. Warp shuffles precede publication. The CTA waits for the current call's warp partials before the output reducers read them. No asynchronous MMA chain. | Feed/dot keeps A and B fragments, FP32 sums and addressing. Shuffle/publish keeps the warp sums and slot address. CTA fold keeps incoming pairs and the running sum. Convert/store keeps FP16 output and destination address. |
| Clustered MMA, all variants | Global operand issues feed warp MMA. In the observed binaries, cluster arrival sits at the MMA tail before warp partial publication, with the CTA publication and rendezvous before the cluster wait for this tile's cluster arrival. The CTA fold precedes asynchronous packet publication. Owners wait on this tile's receive barrier before inbox reads. That wait covers sends for the current output tile and has no inter-tile preload. | Feed/MMA keeps packed operands, warp FP32 fragments and addressing. Publish/rendezvous keeps warp partials and exchange addresses. CTA fold/send keeps live packets, running sums and owner addressing. Wait/owner fold keeps inbox state and incoming packets, plus a retained self packet in the peer-only form. Convert/store keeps the packed result and destination address. |
| Both descriptor routes | The prologue preloads the input beats listed in Worked Example. For each subsequent beat, wait for its earlier-issued A/B stage, issue that beat's async MMA, then wait for the preceding beat's MMA before refilling its recycled slot. Future TMA and prior MMA therefore overlap newer MMA issue. Drain the final MMA for the current output tile before TMEM readback. | Setup keeps allocation, tile and descriptor state. Feed/MMA/drain keeps stage indices, descriptors, phases and addressing with FP32 C resident in TMEM. Readback/convert keeps transient FP32 packets, FP16 packs and output-layout state. Tiled publish keeps packs and the staging address, then descriptor store/exit keeps store state and its completion token. Persistent publish/store keeps FP16 exchange packets and masked store address state. |
| Descriptor tiled store | Complete any prior store read before reusing its FP16 staging tile. Publish the current tile to TMA after the shared visibility fence and drain the store before exit. | Uses the descriptor tiled publish and store/exit segments. |
| Fallback with noncontiguous tensors | Prologue prefetches B by the beats in Worked Example. During contraction, prefetch future B into registers while the current beat consumes its matrix-load operands. CTA waits protect reuse of the preceding beat's operand slots and visibility of this beat's writes before matrix loads. After contraction, the CTA waits for the current output exchange before reading it. | Preload keeps B and address state. Feed/MMA keeps current A/B, prefetched B, mask/address state and the register FP32 accumulator. Convert/exchange/store keeps FP16 packs, shared exchange addressing and masked destination state. |
| Fallback with misaligned contiguous tensors | Same-beat A and B loads feed the CTA exchanges, with B exchange reads interleaved with A matrix loads and warp MMA issue. CTA waits protect reuse from the preceding beat and visibility of the current operand and output exchanges. No future B beat is preloaded. | Load phase keeps current A/B and mask/address state. Exchange/MMA keeps current operands, loaded fragments and the register FP32 accumulator. Convert/exchange/store keeps FP16 packs and the masked output exchange. |

Conversion ends each upstream FP32 packet's register lifetime once its FP16 pack is formed. The seed's stage count and wait depths are starting values. The ownership, wait-target relations and live-set checks apply at M0 closure.

### M0-gate

- [ ] Whole-machine smoke prerequisite — a passing GPU probe on the delivery tree shows that every dispatched kernel in the delivery list lowers and completes at its real shape. Start with the priority cases and cover the full card; include the stride/alignment route if the delivery touches it. Record probe job and result before submitting the gate row.
- [ ] Correctness [VERIFY: correctness] — the unchanged full-group card judge passes every workload and the destination-passing contract holds.
- [ ] Mechanism-verification line [VERIFY: correctness] — the probe records the intended launch route and a completed launch for every priority case on the delivery tree. Expected coverage is all priority cases, matching the SHA-identified seed's official coverage as detailed in Worked Example. Obtain observed route and launch completion together. The board timing reference supplies no NCU launch signature for this run, so use the route-attributed probe verdict. Any missing case or route mismatch keeps this line open even if aggregate correctness or timing looks good.
- [ ] Architecture conformance — the same probe records a single launch for each nonempty tested call and verifies that persistent dispatch obeys the effective SM cap. Report selected bounds and available compiled resource metadata against `prior/HARDWARE.md`.
- [ ] Route topology [VERIFY: correctness] — require a delivery-tree probe verdict backed by the launched kernel, compiled buffer/write/read signatures, wait targets and live-set maxima for every representative in Worked Example. Match the seed's route contracts there, including both clustered reduction forms, and keep M0 open on any missing buffer, changed ownership or access atom, wrong wait target, lost overlap relation or live-set overrun. Record the disassembly findings in the probe report.
- [ ] Route resources and sync mechanism [VERIFY: ncu-direct] — compare shared-memory footprints with the matched seed rows in Worked Example, stay within the B200 residency limits, and require the seed's zero local-load and local-store sectors. For each descriptor route, use [ESTIMATE] `tensor_pct` ≥ 0.8 × its [MEASURED, job seed-topology.PyV7KzqT] same-shape seed reading as a health floor for loss of overlap. The margin allows modest replay variation. Record `stall_barrier` against the same seed for attribution.

Gate rulings

| State | Evidence and action |
| --- | --- |
| PASS | Record one line with the criterion and [MEASURED, job or submission ID] result. |
| DEFERRED | Requires measured reference feasibility in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate whose planned lever can falsify the explanation. Close every deferred line at the final structural gate. |
| INFEASIBLE | Give the metric-by-metric reference comparison and apply the Rules criterion. |
| N/A | Remove a structurally inapplicable line when its inapplicability surfaces at runtime. |

## 4. Known dead ends

| Evidence | Ruling |
| --- | --- |
| Active iteration zero stopped before evaluation, per the active run log. | No dead-end decision rows. |
| [MEASURED] Official trial in Worked Example lost coverage and supplied empty error details. | Investigate the priority cohort with the seed control. The shared launch geometries in Worked Example leave the runtime cause unresolved. |

## 5. Global correctness / performance gate

- Correctness follows `eval/leaderboard.py` and each workload's frozen tolerance in the card. Require full-group PASS and preserve the card's tensor sanity, value, coverage and timing checks.
- Compare the full-group device geomean with §0 using the frozen board baseline and the same window. M0 closes on smoke, correctness, architecture, and mechanism evidence. Record local timing for the run ledger.
- Dispatch promotion requires a correct official B200 result timing the full group on the exact candidate source SHA. Use verified full-group SOL against the campaign best for performance acceptance. Keep the seed available and retain the strongest confirmed artifact. The coordinator handles official evaluation of the selected candidate. GB300 observations support correctness and mechanism diagnosis. Candidate selection and promotion use B200 constraints and official B200 evidence.

## 6. Rules

- Delivery granularity is free within the DAG. Submit the gate as its own row. Build-phase decision rows record NEUTRAL and use compile/probe checks. Once green, record one measurement per delivery and revert clear regressions outside a declared companion group. For a bundle, join decision IDs with `+`, record shared budgets and knobs, and attribute the verdict to the bundle. If that same bundle fails whole-machine twice in a row, unbundle it before any further attempt and record any placeholder or restoration in the ledger. Smoke each newly mounted high-risk launch mechanism separately.
- Label observations [MEASURED] with the originating job or official result and label forecasts [ESTIMATE] with their basis. Use the card's fixed timing and judging paths.
- Read the card, checked-in `kernel.py`, `prior/`, the milestone and allowed `hw_kb/` material. Public documentation may inform mechanism descriptions. Keep oracle and prohibited reference paths unread in the student loop. Preserve licensing on any reuse. Reject copied public implementation code in milestone, KB or probes, kernel bodies in the milestone, and any change that compromises the frozen harness or submission integrity.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof in the meta diagnosis. A reference that meets the line in the same resource envelope defeats that ruling. The driver accepts a stop only when reachability is BLOCKED and the defensible floor exceeds the target by the policy margin.

Performance metric tightness rules from the milestones template, section B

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

- [MEASURED] The board definition fixes `N=256` and `K=7168`. The card records this full `M` mapping.

| Workloads | M in workload order |
| --- | --- |
| wl0–wl4 | 1, 32, 80, 901, 16 |
| wl5–wl10 | 15, 14, 4, 14104, 11948, 63 |
| wl11–wl16 | 58, 57, 56, 55, 54, 53 |

- [MEASURED] Official control 106581 timed 17/17 and scored 0.669531. The checked-in `kernel.py` and `prior/submission.py` match its SHA-256 `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51`. [MEASURED] Official trial 106678, SHA-256 `9f448bc01db801ec8a38ac0a2c58f6e22d93aa7ca38fea312b7eae8c18903fa3`, timed 13/17 and has no verified full-group SOL. Source for both records is `prior/B200_CAMPAIGN.json`.
- [MEASURED] Start with the four rows below, all of which were reported as `RUNTIME_ERROR` with empty details by trial 106678 and timed by control 106581. Seed launch parameters are source-derived control settings. Geometry comparisons use the SHA-matched trial dispatch and its official per-workload result.

| Priority case | Control route and seed launch parameters | Trial route and comparison scope |
| --- | --- | --- |
| wl7, M=4 | Compact clustered MMA, swapped operands, 8×16 tile, 7 CTAs per cluster, 8 warps per CTA | Short tiled path. Compare with the successful M=14/15 launches of the same trial geometry. |
| wl4, M=16 | Compact clustered MMA, 16×8 tile, 7 CTAs per cluster, 8 warps per CTA | Short tiled path. Compare with the successful M=14/15 launches of the same trial geometry. |
| wl10, M=63 | Compact clustered MMA, 32×16 tile, 7 CTAs per cluster, 8 warps per CTA | Short tiled path. Compare with the successful M=53–58 launches of the same trial geometry. |
| wl3, M=901 | Nonpersistent descriptor GEMM, swapped operands, 32×64×128 tile, 4 warps and starting 4 stages | Intermediate tiled path. This is its only official workload. |

- [MEASURED] After the priority checks, use the full 17-workload card unchanged. Official dispatch promotion requires 17/17 timed workloads with correctness PASS, matching the board group's full coverage and the confirmed control. For local persistent scheduling, the supplied `FK_TARGET_SMS` value is 148 per `prior/HARDWARE.md`.

- [MEASURED, job seed-topology.PyV7KzqT] The locked-clock GB300 seed probe used the control SHA above and clamped the device SM count reported to the seed to 148. It completed each launch and passed the probe's output comparison. NCU reported zero local-load and local-store sectors for every row. Access and wait evidence came from the loaded CUBINs and Triton lowering. Raw observations are in `/tmp/rsi-seed-topology.PyV7KzqT/job.log` and the associated disassembly and compiler artifacts.
- [MEASURED, job seed-topology.PyV7KzqT-align] The locked-clock repeat with contiguous tensors offset by one FP16 element reached the fallback through the alignment guard. It passed the same probe's output comparison and had zero local-load and local-store sectors. See `/tmp/rsi-seed-topology.PyV7KzqT/alignment.log` and `alignment.sass` in that directory.
- [ESTIMATE] Non-accumulator caps below use the [MEASURED, jobs seed-topology.PyV7KzqT and seed-topology.PyV7KzqT-align] maximum count of simultaneous live general and uniform 32-bit registers per segment from `nvdisasm`. They conservatively include any register accumulator words where those words coexist. The descriptor feed segment's accumulator is in TMEM. These caps describe live words, independent of compiler allocation granularity.

| Representative | [MEASURED] Static + dynamic shared bytes per CTA | [MEASURED] Allocated TMEM columns per CTA | [ESTIMATE] Non-accumulator word caps in route segment order | [MEASURED] Tensor active % / barrier stall ratio |
| --- | ---: | ---: | --- | --- |
| wl0, single row | 112 + 0 | 0 | 34 / 12 / 17 / 8 | 0 / 2.87 |
| wl7, swapped cluster | 576 + 6144 | 0 | 68 / 20 / 45 / 33 / 10 | 0.75 / 1.25 |
| wl4, normal cluster | 576 + 8192 | 0 | 68 / 19 / 45 / 33 / 10 | 1.60 / 2.16 |
| wl1, normal cluster | 1136 + 12288 | 0 | 87 / 24 / 45 / 33 / 10 | 2.92 / 1.53 |
| wl10, peer-only cluster | 2144 + 24576 | 0 | 116 / 41 / 48 / 41 / 9 | 5.33 / 1.49 |
| wl2, normal cluster | 4112 + 35840 | 0 | 123 / 43 / 41 / 45 / 18 | 7.64 / 1.00 |
| wl3, descriptor tiled | 0 + 102448 | 32 | 60 / 68 / 54 / 45 / 51 | 12.67 / 1.63 |
| wl8 and wl9, descriptor persistent | 0 + 196656 | 256 | 143 / 74 / 245 / 242 | 39.19 / 1.57 and 34.31 / 1.36 |
| wl3 geometry, forced strided operands and destination | 0 + 8192 | 0 | 68 / 68 / 22 | 4.84 / 1.93 |
| wl3 geometry, misaligned contiguous operands and destination | 0 + 8192 | 0 | 148 / 141 / 27 | 4.62 / 2.30 |

- [MEASURED, job seed-topology.PyV7KzqT] Both descriptor variants start with four A/B ring slots and pre-warm three beats before the first MMA. The fourth TMA beat is issued after that MMA. In steady state, after issuing MMA for beat `k`, wait on MMA for `k−1` and refill its slot with TMA for `k+3`. The noncontiguous fallback preloads two B beats and issues B for `k+2` during the iteration for `k`. The persistent launches used 111 and 94 workers for wl8 and wl9.
- [ESTIMATE] At these seed footprints, shared memory permits at most two descriptor tiled CTAs or one descriptor persistent CTA per B200 SM, before other constraints. Use opt-in shared memory for both descriptor routes and check TMEM, registers, threads and cluster limits together under `prior/HARDWARE.md`. The empty route has no resource segments because it has no launch.
