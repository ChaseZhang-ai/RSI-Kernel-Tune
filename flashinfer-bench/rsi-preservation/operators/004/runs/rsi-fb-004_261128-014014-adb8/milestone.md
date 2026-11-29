# FP16 GEMM milestone

## 0. Problem statement and target

target_ms: 0.0008351028
target_window: device

- Operator scope — the destination-passing GEMM and full workload group in `eval/leaderboard/problem.json`. See Worked Example for the card extents and scoped replays.
- Time basis — the card's device window (`cupti_kernel_span`) and workload geomean. [MEASURED, B200 board] The time target is the existing `task.toml` target, rounded from the card's geomean of `t_sol_ms`. The architecture timing baseline is the board's `T_b` geomean of 0.01047755330038524 ms from `arch_baseline.json`.
- Evaluation hardware — official B200 SM100/SM100a. Local GB300 SM103 runs supply correctness and diagnostic profiles. The card's SOL judge defines equivalence with the eager reference. Official B200 score and full coverage govern ranking and promotion.

## 1. Problem contract (Math Spec)

- For every valid row and output column, the destination contains the inner product of that row of A and that row of B, rounded to the destination dtype. A, B and C have the card's row-major FP16 layout. Inputs are read-only. The entry writes all valid elements of the caller-provided C on the active stream.
- Equivalence uses the card's reference `A @ B.T` and its unchanged numerical, shape, dtype and integrity checks. See §5 for the judge.

## 2. Decision DAG + phase order

- M0 → M0-gate → eligibility for M1. M0 contains the root decision D0.1 followed by D0.2 (⇐ D0.1). Any subsequent lever decision starts from a passing M0-gate.
- Evidence anchors — the board `T_b` reference supplies timing. The current Triton D0.1 workspace tree supplies per-route architecture signatures through the SM100a build and GB300 launch probes in Worked Example. `arch_baseline.json` contains no official reference NCU counters.
- The existing D0.1 KEEP is implementation evidence for its tree. Use that tree as the starting candidate for D0.2 and record the M0-gate on the export delivered by D0.2.

## 3. Decision details

### D0.1 Freeze the route topology and certify the partial-row launch

- **Action** — Record the row-count dispatch and single-CTA output ownership by route, then certify the shipped entry against the launch, buffer and accumulator contracts below. Use a direct reduction for tiny M, CTA-local split-K for the small and medium ranges, and nonpersistent K streaming for large M. Mask invalid A rows with zero-fill and suppress invalid C stores in every route. [VERIFY: ncu-direct]
- **Purpose** — Give each output tile an exclusive owner and isolate launch and tail failures before tuning. [ESTIMATE] A single streamed launch with predicate-protected row tails is a candidate repair for the reported large-route failure. The unchanged lineage needs an official replay to establish the outcome.
- **Trigger condition** — The first M0 audit precedes any M1 tuning. The repeated official large-route runtime error requires the exact failing card case as a scoped SM100 replay. The latest completed trial also identifies short-route controls. See Worked Example for workload and submission IDs.
- **Cost** — The tiny route repeats some input reads across CTAs. Split-K pays for operand staging and an intra-CTA reduction. Streaming pays for an operand ring, completion state, TMEM residency and an epilogue layout exchange. Shared memory is CTA-local. Global intermediates, split merge launches, persistent workers and multi-CTA clusters have zero allocation in this contract. [MEASURED, SM100a build and GB300 route profiles]
- **Depends on** — Root decision grounded in the card contract in §1 and the evidence in Worked Example.

**Launch and live-set contract**

| Route | CTA grid and output ownership | Ordering and residency |
| --- | --- | --- |
| Tiny GEMV | `(N, ceil(M / rows_per_CTA), 1)`. Each CTA owns its row group at one output column. | Vector-fed FP32 products and reduction. A CTA-local shared exchange combines warp partials. The live operand fragments yield to the FP32 sums before the output conversion. |
| Short and medium split-K | `(N / tile_N, ceil(M / tile_M), 1)`. One CTA owns the tile and all its K partitions. | The FP16 A and B slabs feed register fragments via shared memory. Each partition holds its FP32 accumulator in registers across K. Drain input staging before combining partitions, then convert the reduced output and end its FP32 live range. |
| Streamed GEMM | `(ceil(M / tile_M), 1, 1)`. Each CTA owns a full-width output tile. | Lookahead copies fill later operand slots while tensor MMA consumes the ready slot. Completion protects live operands before slot reuse. A CTA-private FP32 accumulator stays in TMEM for the K loop. Drain the operand ring before the TMEM-to-register epilogue, then convert to FP16 for the final exchange and store. |

The tiny and split routes use one CTA role with compiler-managed intra-CTA exchange [SYNC: none]. The stream has an asynchronous tensor completion handoff [SYNC: mbarrier-pipeline]. Addresses are affine [GATHER: none] and every route has a single consumer group or a uniform CTA role [PHASE: none]. The SM100a artifact supplies the instruction observations in the ledger. GB300 launch/resource measurements corroborate the footprint. Stage settings in Worked Example are observed starting values. Any future independent stage lever requires matched supply and consumer granularity and a decision of its own.

**Intermediate consumption-path and shared-memory ledger** [MEASURED, SM100a build and disassembly]

No MMA result feeds another MMA as a new A/B operand. Each accumulation chain keeps its own FP32 destination.

| Route and shared resource | Consumer and lifetime | Write atom | Read atom |
| --- | --- | --- | --- |
| Tiny reduction exchange [SOURCE: smem] | CTA reductions consume warp partials through the end of the reduction | Scalar shared store | Scalar shared load |
| Short and medium A and B staging, each [SOURCE: smem] | CTA partition MMAs consume staged operands each K step | Vector asynchronous global-to-shared copy | Matrix shared load to registers, then FP16 HMMA |
| Short and medium K-partial exchange [SOURCE: smem] | CTA reduction consumes FP32 partition sums after operand staging drains | Scalar shared store | Scalar shared load |
| Short output layout exchange [SOURCE: smem] | CTA rearranges converted values for the final store | Packed shared store | Scalar half shared load |
| Medium output layout exchange [SOURCE: smem] | CTA rearranges converted values for the final store | Matrix shared store | Matrix shared load |
| Stream A and B rings, each [SOURCE: smem] | Tensor MMA consumes the ready slots, which stay live through completion | Vector asynchronous global-to-shared copy | Shared-descriptor source of FP16 tensor MMA |
| Stream completion state [SOURCE: smem] | CTA checks operand-slot ownership until the MMA pipeline drains | Barrier setup and completion signal | Barrier wait |
| Stream TMEM allocation handoff [SOURCE: smem] | CTA receives the accumulator allocation before first use | Tensor-memory allocation publication | Scalar shared load |
| Stream epilogue exchange [SOURCE: smem] | CTA rearranges converted values using released shared storage | Vector shared store | Matrix shared load |

The peak CTA budgets in Worked Example allow the operand and accumulator lifetimes above. The split reduction and stream epilogue reuse storage after staging drains. On a spill, check whether the epilogue extends the upstream live range, then shorten avoidable addressing or conversion temporaries. A persistent spill or changed ownership falsifies the topology reading and returns to the M0 audit.

### D0.2 Repair reproduced SM100 failures on the affected route

- **Action** — Replay each failed workload independently on its original official export and on the D0.1 candidate, then apply a targeted SM100 repair for the first failing stage on the candidate or select a compatible path using the input property shown to invalidate the route. [VERIFY: correctness]
- **Purpose** — Turn replay attribution into a route-local repair and establish full official B200 coverage on a single export.
- **Trigger condition** — Use the source and workload pairs in Worked Example. Replay the card-generated inputs with their shapes, strides, dtype and alignment on the active stream. Record source digest, target and selected route, then record build, module load, launch, explicit stream sync and card judgment in order. A reproduced candidate failure activates the corresponding repair below. If an original failure cannot be reproduced, record whether its export was unavailable or the replay passed and leave its original stage unclassified. A passing candidate replay proceeds to the full official check.
- **Cost** — Each case needs separate source and stage evidence. [ESTIMATE] A property-selected compatibility path may add dispatch overhead or increase work for the affected inputs. Keep output ownership and the card protocol intact and recheck compiled launch resources against the B200 limits in §6.
- **Depends on** — ⇐ D0.1 for the destination-passing and route contracts.

| First failing stage | Repair decision |
| --- | --- |
| Compilation or module load | Correct the SM100 target or the build and runtime dependency identified by the failure. |
| Launch | Correct the violated launch prerequisite in the affected route, such as launch arguments, grid legality or CTA resource limits. |
| Stream synchronization | Isolate the failing device operation and correct the violated bounds, alignment or lifetime requirement. |
| Card judgment | Correct the affected accumulation or store behavior and rerun the unchanged judge. |

If a reproduced failure shows that a route prerequisite is unavailable for a class of inputs, use an SM100-compatible fallback selected by that validated property, such as stride eligibility, alignment or tile divisibility. Verify the predicate with cases on both sides. Workload identifiers are replay selectors only.

### M0-gate

- [ ] **Entry smoke** [VERIFY: correctness] — One synchronized real-shape launch of each preset on the exact tree, with successful compilation and completion recorded before submitting the gate row. Include the scoped SM100 launch described below.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Profile the four scoped representatives. Require one compute launch per call with the block and grid contract in Worked Example, including the large-route grid for the partial tile. Verify zero local load/store spill sectors, zero static shared bytes, and dynamic shared bytes at or below the measured preset's footprint. This catches a routing change, extra tail/merge launch, or residency spill even when group timing looks healthy. [MEASURED, GB300 route profiles]
- [ ] **Streaming handoff** [VERIFY: ncu-direct] — Record the large-route `stall_barrier` (NCU stalled warps per issue active) against the GB300 reference signature of 1.73 [MEASURED, scoped route profile]. Use an upper diagnostic band of 2.2 [ESTIMATE] at the starting config and replay a miss under comparable scope. Attribute repeat misses before closure. The SM100a lowered resource report separately certifies the FP16 MMA family, zero global scratch and B200 shared/TMEM bounds. [MEASURED, SM100a build]
- [ ] **Scoped replay and official coverage** [VERIFY: correctness] — Record the D0.2 stage evidence for each case in Worked Example. On the exact delivered export, require successful synchronized SM100 execution and an unmodified card-judge PASS on each scoped case. Close this line only when the official full-group B200 result for the same source digest passes correctness and integrity and times every card workload. Record the digest, official submission ID, coverage and SOL as [MEASURED] evidence. A failed or pending official result leaves the line open.
- [ ] **Whole group** [VERIFY: correctness] — Record the card's full-group correctness and integrity reading on the same tree. The existing KEEP supplies the local group reading in Worked Example. Settling official B200 replay and later promotion still requires their own grader evidence.

The board reference timing in §0 anchors diagnostics. M0 closes on smoke, correctness, and topology. Apply all four gate rulings in §5 and resolve applicable mechanism misses before M1.

## 4. Known dead ends

| Evidence | Failed condition | Retry precondition |
| --- | --- | --- |
| [MEASURED, official B200 submissions 107430 and 107794] | The strongest incomplete seed and the later persistent-full-tile plus masked-tail trial both report a runtime error for the large replay case. | Identify compilation, module load, launch, sync or numerical judgment on the exact case before attributing the failure to the tail implementation. |
| [MEASURED, official B200 submission 107834] | The latest completed trial reports runtime errors on the short-route controls in Worked Example. | Check the two controls independently through the same dispatch evidence before considering wider tuning. |

## 5. Global correctness / performance gate

- Correctness — every workload must pass the card's unchanged SOL protocol, including shape/dtype, finite outputs, and integrity. [MEASURED, card judge settings and replay] The per-element error bound is `0.01 + 0.01 * |ref|` and the required matched fraction is at least `0.99`. The worked replay records card rounds and shape separately.
- Performance — track the group device-window geomean against §0's B200 board baseline. Use GB300 timings for local diagnosis. Use official B200 SOL and coverage for ranking and promotion.
- **PASS** records the predicate and its measured evidence. **N/A** removes a line proved structurally inapplicable. **DEFERRED** requires measured reference reachability in the same envelope, measured insensitivity to local levers, and a named later gate and planned mechanism that can falsify the predicate. A receiving gate settles the line or makes the final infeasibility case. Correctness, launch and structural-completion checks must be settled at M0.
- **INFEASIBLE** requires a metric-by-metric reachability comparison and the meta diagnosis stop rule in POLICY. A measured mechanism miss keeps its parent gate open even when timing passes.

## 6. Rules

- Deliver D0.1 in any dependency-respecting granularity. Record M0-gate separately. For the same tree after green, the driver may file the separate gate row using an eligible measured reading once all of its checks are documented.
- Record one sourced reading per delivery. Before whole-machine green, construction commits carry NEUTRAL with a build self-check. Introduce each high-risk runtime mechanism individually with a smoke check. If the same bundle fails whole-machine twice, unbundle and isolate the failed mechanism. Any temporary fallback follows POLICY §3's triggered placeholder and restoration ledger.
- Preserve the post-green performance ratchet within the run's noise band. In a multi-decision commit, join IDs with `+` and record the shared resource costs. Attribute the reading and any revert to the bundle. Retry a member independently to establish attribution.
- Mark readings with [MEASURED] and predictions or proposed thresholds with [ESTIMATE]. Consult the supplied card, `prior/`, and certified `hw_kb/` entries. Check licenses before reuse. Describe external mechanisms in original wording and use GPU-certified evidence. Reject copied external code, oracle implementation bodies, harness edits and gates based on unpriced SASS shapes.
- Apply the B200 limits to each candidate. [MEASURED, supplied hardware policy] Budget 48 KiB default and 227 KiB opt-in per CTA, 228 KiB shared memory and 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, 512 TMEM columns per SM and 180,000,000,000 HBM bytes including the harness. Account for allocation rounding, driver overhead, concurrent CTAs and runtime headroom. Use the stricter of the B200 limits and the local device limits. Any future SM-sized resource must use the queried SM count clamped by `FK_TARGET_SMS` when present. The current grids enumerate tiles.
- To stop on INFEASIBLE, give a metric-by-metric comparison and use the meta diagnosis `cause_class: INFEASIBLE` under POLICY's reachability check.

**Tightness rules from the milestones template §B**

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

- [MEASURED, card definition and D0.1 dispatcher] `N=128`, `K=2048`, and the 25 card workloads vary M. The FP16 strides in elements are `(2048,1)` for both inputs and `(128,1)` for C. The empty-row route returns without a launch.
- [MEASURED, D0.1 workspace commit `801d959c9cd8`, source SHA-256 `d7b12e0901456e57ddeb0418264c2120777fe4e19b7d0a6175bd0ce5f8e03632`] Triton 3.6.0 compiled each preset to SM100a. A GB300 CUDA activity trace counted one compute launch per scoped call. NCU measured 128 threads per block, zero static shared bytes and zero local load/store spill sectors for each scoped launch. Each compile reports zero global scratch. The stream uses FP16 `tcgen05.mma` with FP32 TMEM accumulation. The split presets use FP16 `mma.sync` with FP32 register accumulation. Tiny GEMV uses an FP32 SIMT reduction.

| Dispatch [MEASURED] | Tile M × N × K and starting preset [MEASURED] | GB300 workload, grid [MEASURED] | Dynamic smem bytes, SM100a/GB300 [MEASURED] | SM100a registers/thread and TMEM columns/CTA [MEASURED] | B200 resident CTA ceiling from this footprint [ESTIMATE] |
| --- | --- | --- | --- | --- | --- |
| Tiny, `1 ≤ M ≤ 8` | `2×1×2048`, 4 warps | wl0, `M=6`, `(128,3,1)` | 32 | 32 regs, 0 columns | 16 |
| Short, `9 ≤ M ≤ 64` | `8×8×64`, 4 K partitions, 4 warps, 2 stages | wl9, `M=64`, `(16,8,1)` | 12,288 | 54 regs, 0 columns | 9 |
| Medium, `65 ≤ M ≤ 2047` | `16×16×64`, 4 K partitions, 4 warps, 2 stages | wl12, `M=93`, `(8,6,1)` | 16,384 | 50 regs, 0 columns | 9 |
| Stream, `M ≥ 2048` | `64×128×64`, 4 warps, 3 stages | wl19, `M=14915`, `(234,1,1)` | 73,744 | 82 regs, 128 columns | 3 |

- [MEASURED, GB300 NCU] Allocated shared bytes per CTA including driver space and rounding are 1,152 / 13,312 / 17,408 / 74,880 in table order. Allocated registers per thread are 32 / 56 / 56 / 88. [ESTIMATE] Applying B200 limits with those rounded allocations, the streamed route needs opt-in and three co-resident CTAs use 224,640 shared bytes, 33,792 registers and 384 TMEM columns. Recheck the actual allocations and any stricter residency constraints on the exported SM100 artifact. Compiled register counts above are observations.
- [MEASURED, card workload and replay] Primary replay: `wl19`, `M=14,915`, UUID `63929760-1e74-4c64-8016-4d8e1223f97a`. A, B and C shapes are `(14915,2048)`, `(128,2048)`, `(14915,128)`. Their base addresses were aligned to 16 bytes in the local replay. The output grid has 233 full CTAs and a final CTA with 3 valid rows and 61 masked rows. Use the card's single-workload selector `FK_LB_WORKLOAD_SCOPE=wl19` on the exact SM100 candidate and capture the stage-by-stage outcome. The card `T_b` for this workload is 0.01744 ms.
- [MEASURED, official B200] Trials 107430 (0.625525 SOL, 24/25 timed) and 107794 (0.301044 SOL, 15/25 timed) each returned `RUNTIME_ERROR` for wl19. Latest completed trial 107834 (0.403319 SOL, 23/25 timed) returned `RUNTIME_ERROR` for wl0 (`6ba7c7de-dc5a-48d2-8ada-1382feb5ceac`) and wl9 (`9c00593a-4795-4e11-880b-b382efd55be9`). The public leader is 0.894803 SOL and the campaign has no full-coverage official score.
- [MEASURED, official B200 receipts and `prior/B200_CAMPAIGN.json`] Replay wl19 from 107430, matching source SHA-256 `2da948b553f63006009e383e4338e6092f64640ca9486845f37a94a5dfe36a54` in `prior/submission.py`. Replay wl0 and wl9 separately from the export archived under 107834 and record its digest when recovered. Use `FK_LB_WORKLOAD_SCOPE` for each scoped case, then run the full card with scope cleared. The official receipts report runtime errors, with the failing stages still unknown.
- [MEASURED, GB300 correctness probes and job 1795830305] All 25 workloads passed the card judge with a fresh active-stream synchronization replay. In the scoped wl19 replay all 10 rounds passed with matched fraction 1.0 and Compute Sanitizer reported zero memory errors. The existing whole-group job passed integrity and read 0.0095 ms in the device window. The exported candidate's official SM100 runtime and correctness replay are pending.
