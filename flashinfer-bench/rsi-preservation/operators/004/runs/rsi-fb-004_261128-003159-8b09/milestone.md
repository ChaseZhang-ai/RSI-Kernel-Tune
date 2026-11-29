# rsi-fb-004 milestone

## 0. Problem statement and target

- Deliver the card's dense FP16 GEMM through the destination-passing `run(A, B, C)` interface. The manifest and unchanged card judge define equivalence and full coverage.
- [MEASURED, `arch_baseline.json` and `eval/leaderboard/problem.json`] The official B200 scoring reference `T_b` has a full-card device-window geomean of 0.01047755330038524 ms. The board archive supplies per-workload reference timings. The card's `torch.matmul(A, B.T)` supplies the correctness reference. The route-level architecture evidence and its device are identified in Worked Example.
- [ESTIMATE, configured task target divided into the measured `T_b`] The loop stop line corresponds to about 12.55× reference throughput. M0 closes on correctness and topology.

target_ms: 0.0008351028
target_window: device

- [MEASURED, supplied B200 hardware envelope] Use the SM100 export path. B200 ceilings are 148 SMs, 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB shared memory per SM, 65,536 registers per SM and 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs, 1,024 threads per CTA, 512 TMEM columns per SM, and 180,000,000,000 bytes of HBM. Count all concurrent allocations, padding and workspace. Clamp the queried SM count to `FK_TARGET_SMS` when set for persistent grids, SM-sized split heuristics and workspaces.
- Normalize hardware budgets to B200. Use GB300/SM103 for correctness and diagnosis, and official B200 full-coverage SOL for ranking. Both tensor paths consume FP16 and accumulate FP32.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Layout and dtype |
|---|---|---|
| A | M × K | Row-major FP16 activations |
| B | N × K | Row-major FP16 weights |
| C | M × N | Row-major FP16 caller-owned destination |

- Each C[m,n] is the sum over K of A[m,k] × B[n,k]. FP32 partials combine before the final FP16 conversion. Inputs are read-only and each valid output has a single writer on the active stream.

## 2. Decision DAG + phase order

| Phase | Decision | Dependency | Completion |
|---|---|---|---|
| M0 | D0.1 | Card contract and matched route evidence | M0-gate precedes M1 |

## 3. Decision details

### D0.1 Route-scoped M0 topology contract

- **Action** — Dispatch by row extent to a direct CTA-local GEMV, an intra-CTA split-K MMA, or a capped persistent descriptor-fed MMA with separate full-tile and masked-remainder work inside its launch. [VERIFY: correctness] [VERIFY: ncu-direct]
- **Purpose** — Give each regime output-sized parallel work, preserve FP32 through the final reduction, and validate every dispatch path on the SM100 export before M1.
- **Trigger condition** — Apply to every card call before M0 closes. Use the route predicates and starting presets in Worked Example. Prioritize the repeated descriptor-tail regression from official B200 submissions 107430 and 107773, then replay the short and split-K failures from 107773 and the latest completed 107794. Treat descriptor extent, pointer alignment, stage retirement and write ownership as separate checks.
- **Cost** — GEMV repeats activation loads across output columns and exchanges warp partials. Split-K keeps register accumulators per K group and incurs a CTA-local terminal merge. The descriptor route spends shared memory on paired operand stages and completion state, and TMEM on the FP32 result. Its remainder work uses masked pointer traffic. There is no global split workspace or cross-kernel intermediate ABI. Account for the effective launch resources in Worked Example.
- **Depends on** — None.

**Ownership and buffer inventory**

The MMA-to-MMA intermediate consumption ledger is **none**. The entries below account for original input operands, terminal reductions, compiler exchange scratch and synchronization state. The card receives one launch per nonempty call. Zero-row dispatch exits without a launch.

| Route | Tile ownership and tail contract | Local storage and access path | Falsification |
|---|---|---|---|
| Direct GEMV | A CTA owns one output column and a small row tile. It shares the column's weight vector within the CTA. Mask invalid input rows before reducing and mask their stores. | [SOURCE: smem] Global pointer loads feed FP32 products and lane reductions. Warp partials exchange through compiler shared stores and loads. | A missing K stripe or invalid row fails the striped-input or guarded replay. |
| Intra-CTA split-K | A CTA owns a logical output rectangle and all its disjoint K groups. Zero-fill invalid activation lanes. Merge all group partials once in FP32 and store only the CTA's valid rows and columns. | [SOURCE: smem] Per-group A/B feed and terminal reduction or layout scratch are CTA-local. Lowered warp MMA consumes register fragments and holds FP32 group partials in registers. The compiler may use async global-to-shared staging where the preset lowers it. | A wrong K stripe, early narrowing or duplicate row writer fails a striped-input or partial-row replay. |
| Persistent MMA, full tiles | A capped worker grid covers disjoint complete row tiles, each spanning the output columns. The activation descriptor extent stops at the last complete tile. Verify the full-tile load rectangle and actual descriptor stride and alignment before launch. | [SOURCE: smem] Paired A/B faces receive TMA and feed the MMA through shared descriptors, with mbarrier state for arrivals and retirement. The FP32 accumulator is a CTA-local TMEM tile. Compiler scratch supports the terminal layout exchange. | An out-of-range descriptor box, missing tile or reuse before retirement fails the synchronized footprint probe. |
| Persistent MMA, remainder | Assign a disjoint set of row tiles starting after the last complete tile. The masked pointer path zero-fills invalid A lanes on load and predicates C stores. Full and remainder ownership still covers the output once when the worker cap requires a CTA to do both. | [SOURCE: smem] Pointer loads feed compiler-local MMA operands and terminal exchange scratch. Accumulator state expires at that tile's writeback. | A descriptor access to the remainder, an unwritten valid element, an overwritten guard, or duplicate ownership fails conformance. |

**Issue sequence and segmented live-set budget**

[GATHER: none] Input coordinates are affine. [PHASE: none] There is no alternating same-role consumer schedule. [SYNC: none] The short and split-K routes use CTA-local cooperation and terminal reductions. [SYNC: mbarrier-pipeline] The full-tile descriptor route uses an arrival and retirement pipeline between supply and consumption.

| Segment | Issue and wait relation | Register residency and boundary |
|---|---|---|
| Short load and reduction | Load the current K stripes and reduce lanes before publishing warp partials. The terminal merge waits for the current row tile's partials. | Current FP32 operand/product fragments and address/mask state live through lane reduction. The operand/product fragments expire before the CTA merge. |
| Split-K feed and merge | Each group consumes its current K step after operand arrival. Where staging is present, prime the first pair before consumption and reclaim each operand face after its last read. All groups finish before the terminal merge. | Register partials coexist with current operand fragments and copy/address state. Release operand fragments at the last local MMA, then retire the group partials before the destination cast. |
| Descriptor fill and steady state | Prime the paired operand pipeline before the first MMA. The consumer waits for its current pair, issued in the prologue or in an earlier beat, while eligible future pairs are issued ahead of consumption. Reuse a stage only after the last consuming MMA retires. | A single result tile remains in TMEM, alongside the shared operand pairs and completion state. The non-accumulator GPR set is bounded to descriptor, address, mask and issue state during the steady loop. Use the compiled prologue lead and effective depth as readings. |
| Descriptor drain and remainder | Drain the final MMA for a tile before readback. The masked remainder loads use their own valid-row predicate and complete the tile's contraction before conversion and writeback. | Retire operand faces and completion state before reusing their space for terminal exchange. Retire FP32 fragments at conversion. The terminal live set is the fragment being converted or written plus its address and predicate state. |

- The working-set bound is one current register operand fragment set per consuming warp or group, plus the live address, predicate and reduction state listed above. Use compiled local traffic and the B200 residency bound as backstops. On spill, shorten upstream lifetimes at the stated boundaries, then narrow operand or writeback fragments within the same ownership. Continued spill or an additional live operand face falsifies the resource account.
- Stage counts in Worked Example are starting settings. A paired feed stage supplies one K step consumed by a chain of MMA atoms. Tune only through a declared successor decision. A granularity change requires a joint supply and consumer check.

### M0-gate

1. Whole-machine smoke certificate [VERIFY: correctness] — Require a same-source launch-only smoke PASS on the real card shapes before the gate row. Identify the chosen route and synchronize the active stream for each launch. Exercise every preset and the official failure UUIDs in Worked Example. Include tile-aligned descriptor views in the scoped smoke to exercise the full-only specialization. Record where lowering, descriptor construction, launch, or synchronization first fails.
2. Correctness and official coverage [VERIFY: correctness] — Pass the unmodified full-card judge and integrity checks on GB300. Cross-compile the same source for SM100. Replay the named official failures with the card dtype, strides and fresh pointer offsets, and check the remainder's values and output guards. Before advancing to M1, require the official B200 verdict for the exact exported source hash with full-card correctness and timed coverage. A runtime error on any route leaves coverage open.
3. Mechanism-verification line [VERIFY: correctness] — Require a scope-matched GPU or launch probe PASS for all three routes with the launch grid, tile ownership and precision in Worked Example. Verify one launch per nonempty call and no global reduction workspace. In the descriptor scope, prove complete tiles stay inside the descriptor extent, pointer-masked remainder work covers exactly the remaining rows, and operand arrival precedes use and retirement precedes reuse. Verify the split-K scope with a K-stripe input that requires every partial and the short scope with the single- and multi-row configurations. One invalid access or missing output contributor fails the line even if aggregate timing is favorable.
4. Resource and handoff evidence [VERIFY: ncu-direct] — Check compiled SM100 shared memory, TMEM, opt-in and effective warp residency against §0, including warp specialization and concurrent CTAs. Require zero unexpected local spill sectors where scoped NCU is available, or zero stack and local bytes in the scoped cubin report plus the passing GPU probe. Record `stall_barrier` where the descriptor scope can be profiled, using the matched GB300 reference readings in Worked Example to diagnose arrival, retire and reuse. The B200 timing reference supplies no counter band. Use the scoped arrival/retirement probe as the acceptance evidence for that mechanism.

## 4. Known dead ends

- [MEASURED, source-matched official receipts] The 107728 shifted-load variant and the 107773 short-route predicate variant still had incomplete coverage. Match each grader response to its exported source hash and reported workload. A prior runtime error supplies a replay case, and sign-off requires a new official verdict for the submitted source.

## 5. Global correctness / performance gate

- Preserve the official input generation and integrity checks. [MEASURED, card judge in `eval/leaderboard.py`] The default element bound is `0.01 + 0.01 × |reference|` with required matched ratio 0.99. Apply manifest overrides and all output sanity checks.
- Use the full-card one-call CUPTI kernel-span device geomean against the reference in §0. Use isolated scope timings for diagnosis. [MEASURED, `prior/baseline-b200.json` and supplied campaign] Official B200 leader 104628 scored 0.894803 SOL. The campaign has no confirmed full-coverage B200 candidate. Rank only complete official B200 results.

## 6. Rules

- Choose delivery granularity within the DAG and submit the closing gate in its own row. Before green, compile and probe the live contract on each build step and log NEUTRAL. Smoke each newly mounted high-risk mechanism individually. After green, measure each delivery once and keep the performance watermark within measurement noise. Record shared knobs and budgets for bundles, then judge the bundle as a unit. If the same bundle FAILs twice in a row, unbundle it. If a temporary form is needed, log its placeholder and restore the real form with evidence before gate closure.
- Label measurements with their job or artifact and estimates with their derivation. Read the card, supplied campaign and prior sources, permitted workspace evidence and the hardware KB. Reuse code only with a permitting licence. Keep sealed reference or oracle bodies and public source code out of the milestone, KB and probes. Reject copied implementation bodies, harness changes and changes to the judge or timing boundary.
- Gate rulings are PASS with one measured line, N/A for a runtime-discovered structurally inapplicable line removed from the checklist, DEFERRED with measured same-envelope reference reachability, measured local nonresponse and a named receiving decision with a falsification test, or INFEASIBLE with metric-by-metric reference comparison. Correctness and topology completion are binary. Settle every deferred line at the final gate. [ESTIMATE, POLICY stop threshold] Stopping on INFEASIBLE requires that diagnosis class, BLOCKED reachability and `floor_opt > target × 1.20`.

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

- [MEASURED, card manifest] N = 128 and K = 2048. A and B element strides are (2048, 1), and C strides are (128, 1). The measured group consists of 25 workloads. Reproduce the manifest's dtype and allocation requirements for each replay.
- [MEASURED, delivered tree `62eb882aadc0bb9f28b7f0536fcd3f9aee3eae70`, source SHA-256 `77e77605be35e5a4c8153972a58fa125000d0a0a4015ea1ce0257ee4aa33185d`] The dispatch presets below are from the current card delivery. An offline Triton 3.6.0 SM100 cross-compile reproduced all ten specializations, including both full-only and remainder-capable descriptor variants for each descriptor preset. The resource columns come from compiled metadata. B200 residency is an [ESTIMATE] upper bound from the strictest rounded register, shared, TMEM, warp and CTA limit. The compiled resource report had zero stack, local bytes and global scratch for these specializations.

| Route and card scope | M range | Logical tile M × N × K step | K groups / requested warps / starting stages | Effective warps / dynamic shared bytes / TMEM columns | B200 CTAs per SM, upper bound |
|---|---|---|---|---|---|
| Short, wl1 and wl11 | 1–2 | 1 × 1 × 2048 | 1 / 8 / 1 | 8 / 32 / 0 | 8 |
| Short, wl0 and wl17 | 3–8 | 2 × 1 × 2048 | 1 / 8 / 1 | 8 / 64 / 0 | 8 |
| Split-K, wl3 and wl9 | 9–64 | 8 × 8 × 32 | 8 / 8 / 1 | 8 / 12288 / 0 | 6 |
| Split-K, wl12 and wl24 | 65–128 | 16 × 8 × 32 | 8 / 8 / 1 | 8 / 12288 / 0 | 6 |
| Split-K, wl6 and wl18 | 129–512 | 16 × 16 × 32 | 8 / 8 / 1 | 8 / 16384 / 0 | 5 |
| Split-K, wl4 | 513–2047 | 16 × 32 × 64 | 4 / 4 / 2 | 4 / 24576 / 0 | 7 |
| Descriptor, wl23 | 2048–9216 | 64 × 128 × 128 | 1 / 4 / 4 | 8 / 200804 / 128 | 1 |
| Descriptor, wl19 and wl7 | ≥9217 | 128 × 128 × 64 | 1 / 4 / 6 | 8 / 200836 / 256 | 1 |

- [MEASURED, same SM100 compile] The tensor paths lower to FP16 `mma.sync` with FP32 RF accumulation for split-K and FP16 `tcgen05.mma` with FP32 TMEM accumulation for the staged path. Full-tile TMA lowers to a two-dimensional bulk transfer with mbarrier completion. Both descriptor presets require dynamic opt-in. [ESTIMATE, tile arithmetic] Their paired raw operand storage is 196608 bytes before compiler scratch, padding and barrier state. Recheck the actual allocation and launch metadata for the exported source.
- [ESTIMATE, tile arithmetic] Use one CTA per short column/row tile or per split-K output rectangle. For the descriptor route the grid is the smaller of the effective SM cap and the total number of full and masked remainder tiles. Its remainder tiles contain up to 32 rows and start at the full-tile extent. At M = 14915, there are 116 full tiles and 3 masked tiles for the 67-row remainder. The activation descriptor covers rows [0, 14848), and masked pointer work owns [14848, 14915). At the configured 148-SM cap the grid has 119 CTAs. At M = 17 the grid is 16 column tiles by 3 row tiles, and the final tile owns one valid row. At M = 1 and M = 2 the column grid is 128 and there is one row per CTA. These are probe expectations.

**Priority replay and reference anchors**

| Route | Official workload and shape [MEASURED, card manifest] | `T_b` device ms [MEASURED, B200 board archive] | Evidence and isolation |
|---|---|---|---|
| Descriptor remainder | wl19, M = 14915, `63929760-1e74-4c64-8016-4d8e1223f97a` | 0.01744 | RUNTIME_ERROR in 107430, 107773 and 107794. Check descriptor extent, tail guards and active-stream synchronization first. |
| Short | wl1, M = 1, `91e43228-c0a7-457e-9424-1d3461621362` | 0.010288 | RUNTIME_ERROR in 107773. Check single-row lowering and the warp reduction on fresh shifted allocations. |
| Short | wl11, M = 2, `a32cca89-8f03-45b7-8764-c1aaceb8322e` | 0.010272 | RUNTIME_ERROR in 107773. Check both rows and their write ownership. |
| Split-K | wl3, M = 17, `4954f02d-95ab-4f09-87a3-f62da27aac7f` | 0.0102405 | RUNTIME_ERROR in 107773 and 107794. Check the final row tile and every K group. |

- [MEASURED, official B200 receipts] Strongest incomplete submission 107430 scored 0.625525 SOL with 24/25 timed. Submission 107773 scored 0.37785 with 21/25 timed. Latest completed 107794 scored 0.301044 with 15/25 timed. After the priority replay, cover its remaining failures on the exact manifest views. They are short wl13 and wl15, split-K wl9, and descriptor wl7, wl8, wl21, wl22 and wl23. Resolve UUIDs via the card group and finish the full card.
- [MEASURED, GB300 job 1795826048] The 107430 seed source synchronized at wl19 with zero Compute Sanitizer errors locally. Its exact source still returned RUNTIME_ERROR on official B200. [MEASURED, GB300 jobs 1795826599 and 1795827166] The later delivered tree passed local full-card correctness. Its wl0 profile showed a single GEMV route, 256 threads, 64 bytes dynamic shared, zero tensor activity and zero local spill sectors. [MEASURED, prior GB300 descriptor route audit, process 2700456] The earlier shifted-load topology recorded `stall_barrier` medians of 2.92 at wl23 and 3.33 at wl19. Use these shape-matched readings for local diagnosis of arrival and retirement. The launch and tail topology differ, and official full-card sign-off for the current source remains open.
