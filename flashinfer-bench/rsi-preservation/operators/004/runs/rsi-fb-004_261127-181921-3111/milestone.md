# 004_gemm_n128_k2048 milestone

## 0. Problem statement and target

- **Entry and judge** — The card defines FP16 GEMM with the destination-passing entry `run(A, B, C)` and the reference `torch.matmul(A, B.T)`. Use the shipped judge, workload group, and timed call boundary in `eval/leaderboard/problem.json` and `window.toml`.
- **Reference** — [MEASURED, arch_baseline.json] Official B200 `T_b` is 0.01047755330038524 ms, the device geomean in the CUPTI kernel-span window. The B200 `T_b` architecture/resource signature is **unverified**. The archive contains timing and workload IDs, with empty kernel and NCU fields. The B300 observations and SM100 compile readings below describe the student tree.
- **Targets** — [ESTIMATE, student/governor_ledger.jsonl] The configured device target below is approximately `T_b / 12.5464`. [MEASURED, prior/B200_CAMPAIGN.json] The recorded official B200 leader is 0.894803 SOL. The campaign archive has yet to record a full-coverage B200 score for our sources.

target_ms: 0.0008351028
target_window: device

- **Resource envelope** — [ESTIMATE, supplied B200 hardware policy] Budget SM100 at 148 SMs, 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM. Account for allocation granularity, padding, scratch, and concurrent CTAs. The ceilings are 65,536 registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. TMEM is capped at 512 columns per SM, including all resident allocations. Use the portable cluster limit of 8 CTAs unless explicit SM100 support and opt-in are established. Budget 180,000,000,000 HBM bytes including harness allocations and runtime headroom. Apply these limits to B300 execution too.
- **Portability** — Query the device architecture at runtime. Compile and smoke on local SM103 and cross-check SM100 lowering and resources for export. For any launch sizing tied to the number of SMs, use the queried count capped by `FK_TARGET_SMS` when set. Use official full-card B200 evidence for performance ranking.

## 1. Problem contract (Math Spec)

- **Inputs** — A is FP16 with shape `[M,K]`. B is FP16 with shape `[N,K]`. The card supplies the tensors and their layout.
- **Output** — Write each element of the supplied FP16 `[M,N]` destination exactly once for a nonempty input, with the value of the contraction `C[m,n] = sum_k A[m,k] * B[n,k]` within the card tolerance. Preserve both inputs and use the active stream. An empty destination needs no launch.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Fix the routed contraction and its resource topology on the first runnable tree. Close the standalone gate before M1. |
| M1 | M0-gate → D1.1 → M1-gate | Qualify the nonpersistent seed on B200 and test sustained-route operand lookahead within the M0 topology. |

## 3. Decision details

### D0.1 Routed contraction and resource-topology contract [VERIFY: correctness]

- **Action** — Freeze the row-extent dispatch, destination ABI, CTA ownership, and reduction and accumulation placement in the table below, using Worked Example for the launch presets.
- **Purpose** — Supply enough independent output work for short and intermediate rows and reuse staged operands for sustained rows. A CTA owns its output tile through the entire contraction and writes the final destination directly.
- **Trigger condition** — Apply at M0 to every card view. Select the route by the input row extent and mask every partial output tile. The first runnable tree has full-card B300 correctness evidence. Use scoped launch and compiler readings to check each preset, and prioritize the previously failing exact views for official coverage on the exported source.
- **Cost** — Use FP32 accumulation and final conversion to FP16 across all routes. CTA-local communication costs shared memory and synchronization. The intermediate route spends registers on K partials. The sustained route spends shared memory on input lookahead and TMEM on the accumulator. The cross-kernel intermediate ABI and global split workspace are empty. See Worked Example for measured allocations and estimated bounds.
- **Depends on** — None.

**Topology and paired live-set contract**

| Route | Ownership, inventory and access | Issue sequence and live set |
| --- | --- | --- |
| Short rows | Direct SIMT reduction over K. Each CTA owns a column and a small row group. Compiler shared scratch connects warp partials through shared stores and loads. No operand ring or TMEM. | Operand values and FP32 products feed the local reduction. Input and product fragments expire as partial sums are formed. Warp partials cross the CTA scratch only at reduction, then the completed sums convert for the destination store. |
| Intermediate rows | A CTA owns a row/column tile and all its K splits. The compiler stages A and B through async global-to-shared copies. The warp MMA consumes local matrix/load fragments. The FP32 split partials stay in warp registers until the CTA reduction. Compiler reduction and layout scratch is CTA-local. | Prime the first operand tile for each split. Each warp waits for the tile issued in the preceding beat, or the prologue for the initial beat, before loading fragments and consuming it. Refill the reusable stage after its fragments have been read. Live during the contraction are the split accumulators, current operand fragments, and tile address/mask state. After the copy drain the operand stage expires, then the CTA combines split partials and converts the result. |
| Sustained rows | Each nonpersistent CTA owns a row tile and the full output column extent. A/B input rings use async global-to-shared copies and MMA descriptor reads. The compiler owns the MMA completion barrier storage and local layout scratch. The transposed FP32 accumulator stays in CTA-local TMEM across the K loop. | Prime the operand lookahead in Worked Example. The input wait targets the current tile copied ahead of its consumer beat. Issue its MMA, then retire the previous beat's MMA before refilling a stage that the previous MMA read. The newly issued MMA can run during future operand supply. Live during the loop are the TMEM accumulator and the shared ring, plus descriptors, barrier phase, copy addresses, and tail predicates. Drain the last MMA before TMEM readback. Release operand staging before the epilogue and end FP32 fragment lifetimes at conversion while restoring the card's output orientation. |

- **Basis** — [MEASURED, B300 job 1795804986 and D0.1 scoped NCU audit] The launched presets and tensor activity distinguish the three paths. [MEASURED, D0.1 Triton compile audit] Lowered TTGIR/PTX and cubin metadata on SM100 and SM103 give the inventory, access families, and wait dependencies. Observed issue order describes static dependencies. Runtime overlap magnitude and the B200 reference's schedule remain unverified.
- **Intermediate consumption-path ledger** — None. The split route's partials are reduced, and the sustained route's accumulated tile is retired to the epilogue. Neither becomes a later MMA input operand. The shared allocations in the table serve original inputs, CTA reductions, or compiler layout and synchronization state. There is no MMA-to-MMA exchange buffer.
- **Role adjudication** — [SYNC: none] Uniform CTA work with compiler-generated intra-CTA synchronization, including MMA completion in the sustained route. [GATHER: none] Affine input indexing. [PHASE: none] No alternating same-role consumer groups.
- **Live-set bounds and yield** — Use the conservative per-thread working-set caps in Worked Example. They bound non-accumulator state by the whole allocated register budget at each preset. Count the named temporaries at their overlap points. If the bound or spill check fails, shorten address and predicate lifetimes, then shorten epilogue fragment lifetimes. Continued spilling or a premature stage reuse falsifies the local conformance claim and goes back to the contract owner.
- **Starting levers** — Stage counts are compiler starting settings. The compiler may realize a different storage depth from the setting. Any later tuning belongs to a declared M1+ decision with the supply and consumer granularity checked together when they differ.

### M0 Gate — M0-gate

1. **Entry prerequisite** [VERIFY: correctness] — Require a same-tree whole-machine launch-only smoke certificate [MEASURED, GPU job]. Each real card view lowers and completes its selected launch on the active stream.
2. **Correctness and integrity** [VERIFY: correctness] — Submit the gate as a standalone row. Require the unchanged card judge and integrity checks to pass on the complete group [MEASURED, gate job].
3. **Mechanism-verification line** [VERIFY: correctness] — Require a same-tree scoped probe PASS on every Worked Example preset. Match the observed kernel route, single kernel per nonempty call, and expected block/grid geometry. In scoped NCU the short route has zero tensor activity, the intermediate and sustained routes have positive tensor activity, and all routes have zero local spill sectors [MEASURED, B300 job 1795804986 and D0.1 scoped NCU audit]. Use the scoped job or a GPU launch probe plus compiler resource report when the automatic NCU gate is unavailable. A wrong route, hidden workspace launch, or spill fails this line even if the group timing is favorable.
4. **Resource conformance** [VERIFY: correctness] — On the same scoped probe verify the Worked Example shared-memory envelopes, runtime opt-in when required, total B200 residency bounds, and SM100 compiled TMEM use. Match the operand supply and retirement dependencies in the compiled specialization. A changed wait target that exposes a tile before arrival or recycles it before retirement fails conformance. [MEASURED, D0.1 compile audit] Use the student-tree readings as a local surrogate because the B200 `T_b` signature is unverified.

**Gate rulings** — PASS records the reading and its job in one line. N/A removes a runtime-discovered structurally inapplicable line. DEFERRED requires a measured reference pass within the same resource envelope, measured local nonresponse, and a named planned receiving gate with a falsification test. The final gate settles deferred lines as PASS or INFEASIBLE. Correctness and structural completion stay binary. INFEASIBLE follows §6.

### D1.1 Official B200 coverage and sustained-route lookahead [VERIFY: correctness]

- **Action** — Qualify the exact nonpersistent M0 seed on the official B200 card and prepare each sustained-route stage setting in Worked Example as an independent candidate from that seed. Give each viable setting its own native RSI commit, source hash, and full-card B300 correctness run. Vary only sustained-route stage depth inside the existing supply and consumer granularity. Keep the route boundaries, CTA ownership, accumulator, operand retirement relation, and destination ABI from D0.1.
- **Purpose** — Establish whether the current nonpersistent source clears the prior B200 runtime failures and whether extra operand lookahead hides supply latency on the sustained route. Use the shallower setting to test the competing hypothesis that a shorter prologue and smaller ring pay off. The diagnosis profile covers the short-row path, so use scoped sustained-route readings to diagnose either outcome.
- **Trigger condition** — Start after M0-gate. Match the seed to its source hash in Worked Example and inspect the priority failure views first, then account for every official view on that hash. For any failure record the workload ID, dispatch route, and first available failure phase or exact grader diagnostic. Recheck that view with the unchanged local card and compare its SM100 launch and compiled resources. Check the campaign and recent variant records for duplicate sources. Start the independent depth trials while the grid-cap submission is queued, and hand each distinct, locally correct, resource-conforming hash to the coordinator for official evaluation as capacity opens. [EXPR: A=num_stages; B=-; C=-] In one scoped probe job print the launch API symbol, requested value, and realized SM100 supply depth for every seed and candidate specialization [MEASURED, probe job]. If the launch setting does not move the axis, use a lower surface supported by an SM100 Triton mechanism entry or recorded PROBE PASS. A toolchain-limit ruling requires separate measured readings of both surfaces.
- **Cost** — [ESTIMATE, operand storage and SM100 resource envelope] Deeper lookahead raises shared allocation and can lower residency. A shallower ring gives up latency cover. Check actual SM100 shared allocation including padding, barriers, and scratch, opt-in, register allocation, threads, warps, and TMEM. Apply the strictest CTA and concurrent-residency bound from §0 to both the local run and export. Use Worked Example for the predicted storage and grid range.
- **Depends on** — ⇐ D0.1. Enter after M0-gate closes. Run each depth comparison independently from the exact seed.

### M1 Gate — M1-gate

1. **Correctness and official coverage** [VERIFY: correctness] — File the gate as a standalone row. For the seed and each official candidate, reconcile the recorded source SHA-256 with the grader job and record the priority-view statuses first, then correctness, integrity, and timed coverage of the entire group [MEASURED, official B200 job]. A source qualifies for ranking only if every card view passes and times. Keep the strongest confirmed full-coverage artifact available.
2. **Mechanism-verification line** [VERIFY: correctness] — Require a scoped probe PASS for the SM100 operand supply and retirement checks on each candidate counted as a depth trial [MEASURED, same-source probe job]. Measure the lead in operand tiles from copy issue to consuming MMA on both sustained presets. [ESTIMATE, one ring slot per operand tile] Expect the shallower setting to cut the lead by one tile and the deeper setting to add one tile relative to the compiled seed. Check that each tile arrives before use and all MMA reads retire before reuse. An identical lead falsifies that setting as a lookahead change. Record the lowered schedule as probe evidence and confirm the actual allocation and occupancy bounds from §0. The B200 reference has timing evidence in §0 and its pipeline signature is unverified.
3. **Performance** — On the best full-coverage official B200 source, require same-window device geomean at or below the measured `T_b` in §0 [MEASURED, arch_baseline.json and official B200 job]. This parity health check catches a covered route mix that still loses to the reference and allows a gap to the configured device target. Report official SOL against the campaign leader in §0 and compare sustained per-view device times against the qualified seed when available. A realized depth change with no sustained B200 timing improvement falsifies its speed hypothesis. Rank variants by official full-card B200 SOL and use B300 results for compilation, correctness, and diagnosis.

## 4. Known dead ends

- [MEASURED, prior/B200_CAMPAIGN.json] Official evaluation 106740 reported runtime errors for the priority views listed in Worked Example on its own source hash. That result gives coverage priorities. Submission 107430 for a different staged source is recorded as queued. Attribute any official verdict to its exact source and timed coverage.

## 5. Global correctness / performance gate

- **Correctness** — Use the unmodified card judge. [ESTIMATE, configured defaults in eval/leaderboard.py] The matched fraction is at least 0.99 with the elementwise bound `1e-2 + 1e-2 * abs(reference)`, subject to the card's configuration. Keep the card's input and integrity checks intact.
- **Timing** — Record the complete-group device geomean against the same-window `T_b` in §0. M0 uses timing for diagnosis. Official performance comparisons require complete timed coverage and the unchanged SOL scoring protocol. Local timing supports diagnosis on B300.

## 6. Rules

- **Delivery** — Deliver any subset of independent substeps per commit. Before first green, substeps are NEUTRAL with a compile and local GPU check. Once green, use the existing per-commit measurement and KEEP/REVERT tolerance. For a bundle record the joined decision IDs and the shared budgets. Its verdict applies to the combination. Gate rows are standalone.
- **Build recovery** — Smoke each newly mounted high-risk mechanism separately. If the same bundle FAILs twice in a row, unbundle it. If a temporary form is needed, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before gate closure.
- **Sources and disclosure** — Read the card, current tree, licensed starting implementations in `prior/`, archived measurements, certified `hw_kb/`, and public technical material. Code reuse requires a permitting licence. Keep private reference and competitor source paths out of scope. The driver may reject copied bodies and harness edits. Public code copying and kernel implementation bodies in this milestone are forbidden.
- **Evidence and freeze** — Label observations [MEASURED] with their job or artifact and predictions [ESTIMATE] with their basis. Close topology predicates at M0. Later declared tuning owns the resource changes from its starting levers.
- **INFEASIBLE** — Give a metric-by-metric ref comparison and the diagnosis reachability counter-proof. [ESTIMATE, policy threshold] Stopping requires `cause_class: INFEASIBLE`, BLOCKED reachability, and `floor_opt > target × 1.20`.

### B. Tightness rules for performance metric lines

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

[MEASURED, card definition and job 1795803878] The group has 25 workloads with fixed `N=128` and `K=2048`. The current student tree `292f7d6b06eac3e0353d5734ae4a45feb3865ad` passed the B300 group judge with device geomean 0.0088 ms. It is the topology surrogate. The frozen B200 reference timing remains the §0 anchor.

[MEASURED, locked B300 card runner, 2026-11-27 18:50 UTC] The same source passed launch-only smoke on 25/25 real card views. The probe used card-generated inputs and caller-owned destinations and synchronized the active stream after each call.

**Starting presets and scoped resource readings**

[MEASURED, B300 job 1795804986 for wl0 and locked D0.1 scoped NCU audit for the other scopes] The table gives launch geometry and actual shared/register use. Repeat the local profile with the card runner's `ncu` task, setting `FK_LB_WORKLOAD_SCOPE` to the sample view. [MEASURED, D0.1 compile audit] All seven presets compiled for SM100 and SM103 with Triton 3.6.0 using aligned FP16 pointer signatures, and the TMEM columns are compiler readings. Official B200 launch verification is still open. Source SHA-256 for these readings is `670cfc765d77d2d909edd92f19bfebf55b4f457c0033e42297538ee2da73464f`.

| Route and row extent | Card workloads | Rows × columns per CTA | K tile / in-CTA splits | Warps / starting stages | Sample launch scope, grid, threads | Shared bytes static + dynamic | Registers/thread observed | TMEM columns |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Short, M = 1 | wl1 | 1 × 1 | 2048 / 1 | 4 / 1 | wl1 (128, 1, 1), 128 | 0 + 16 | 32 | 0 |
| Short, 2 ≤ M ≤ 8 | wl0, wl11, wl13, wl15, wl17 | 2 × 1 | 2048 / 1 | 8 / 1 | wl0 (128, 3, 1), 256 | 0 + 64 | 28 | 0 |
| Intermediate, 8 < M ≤ 128 | wl2, wl3, wl5, wl9, wl10, wl12, wl16, wl20, wl24 | 8 × 8 | 64 / 8 | 8 / 2 | wl24 (16, 16, 1), 256 | 0 + 32,768 | 50 | 0 |
| Intermediate, 128 < M ≤ 512 | wl6, wl14, wl18 | 16 × 16 | 64 / 8 | 8 / 2 | wl18 (8, 31, 1), 256 | 0 + 32,768 | 52 | 0 |
| Intermediate, 512 < M < 2048 | wl4 | 16 × 32 | 64 / 4 | 4 / 2 | wl4 (4, 60, 1), 128 | 0 + 24,576 | 80 | 0 |
| Sustained, 2048 ≤ M ≤ 9216 | wl23 | 64 × 128 | 64 / 1 | 4 / 3 | wl23 (138, 1, 1), 128 | 0 + 73,744 | 74 | 64 |
| Sustained, M > 9216 | wl7, wl8, wl19, wl21, wl22 | 128 × 128 | 64 / 1 | 4 / 3 | wl7 (128, 1, 1), 128 | 0 + 98,320 | 142 | 128 |

- **Observed mechanism** — [MEASURED, B300 job 1795804986 and D0.1 scoped NCU audit] The sample launches had zero local load/store sectors in each of the seven presets. Tensor activity in table order was 0%, 0%, 4.05%, 3.73%, 5.70%, 9.79%, and 14.74%. These are local footprint readings.
- **Footprint and schedule** — [MEASURED, D0.1 compile audit] Direct reduction uses warp shuffles and shared store/load exchange. Intermediate MMA uses a physical tile of at least 16 × 16 with predication for the smaller logical tile, and uses one shared A/B stage per split at the starting settings. The input writes are `cp.async`, and the input reads use `ldmatrix` and shared loads before warp `mma.sync`. CTA reduction scratch uses shared stores and loads after the operand stage is released. The sustained route primes two operand tiles, uses three A/B storage stages and two completion slots with 16 bytes of barrier storage, and reads the operand ring directly with `tcgen05` MMA descriptors. PTX shows matrix store and vector shared load for compiler layout exchange of the packed result. The sustained route needs shared-memory opt-in.
- **Working-set budgets** — [ESTIMATE, from the observed compiler allocation rounded up to register allocation granularity] Whole-register caps in table order are 32, 32, 56, 56, 80, 80, and 144 words per thread. These conservatively bound non-accumulator coexistence and permit fewer registers. With the tabulated shared/TMEM footprints, the B200 resource ceilings give upper bounds of 16, 8, 4, 4, 6, 3, and 2 resident CTAs per SM respectively, before any launch or scheduler constraints. Treat observed static/dynamic shared totals as conformance envelopes in the starting configuration. Use the actual compiled allocation and strictest resource limit for each candidate.
- **Priority coverage** — [MEASURED, campaign evaluation 106740 and card UUID mapping] Check wl18 on the intermediate route and wl7, wl8, wl19, wl21, wl22, wl23 on the sustained route. Official launch and timing coverage for the current Triton source remain unverified.

**D1.1 seed and sustained-route candidates**

- **Official coverage order** — [MEASURED, B300 job 1795803878, D0.1 compile audit, and prior/B200_CAMPAIGN.json] Qualify the nonpersistent three-stage seed at SHA-256 `670cfc765d77d2d909edd92f19bfebf55b4f457c0033e42297538ee2da73464f` on all 25 B200 views, inspecting the seven priority views above first. The queued grid-cap trial 107430 has a separate source hash.
- **Depth ranking** — [ESTIMATE, card row extents and M0 launch geometry] The sustained grids have 86–138 CTAs against 148 B200 SMs. Prioritize four stages to test extra latency cover within a CTA. Prepare two stages independently to test lower staging and prologue costs. These grids fit within one CTA per SM, so extra residency capacity alone predicts no gain from the shallower setting on these views.
- **Operand storage** — [ESTIMATE, `stages × (BM + 128) × 64 × 2` bytes] For the 64- and 128-row presets respectively, two stages use 48 and 64 KiB, the three-stage seed uses 72 and 96 KiB, and four stages use 96 and 128 KiB, all before padding and scratch. The four-stage tall preset allows at most one CTA per SM under the 228 KiB shared-memory limit. Use the actual compiled totals to check the 227 KiB opt-in per-CTA cap and concurrent allocations.
