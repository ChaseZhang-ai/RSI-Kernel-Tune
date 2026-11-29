# rsi-fb-004 milestone

## 0. Problem statement and target

- Compute the card's FP16 dense row-by-weight GEMM through the destination-passing run(A, B, C) interface. The official manifest defines the input distribution, layouts, workload group and output judge.
- [MEASURED, official board archive in arch_baseline.json] The B200 scoring reference T_b has a device-window geomean of 0.01047755330038524 ms over the full card. This archive supplies timings. The shifted-tail Triton delivery identified in Worked Example supplies the route-level topology readings. The card's torch.matmul(A, B.T) is the correctness reference. Bench and profiler entry points are eval/bench.py and eval/ncu_run.py.
- [ESTIMATE, explicit task/task.toml target divided into the archived T_b] The configured device stop threshold corresponds to about 12.55× the archived reference throughput. M0 closes on correctness and topology.

target_ms: 0.0008351028
target_window: device

- B200 limits [ESTIMATE, hardware specifications in prior/HARDWARE.md] use SM100/SM100a, 148 SMs, 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB shared memory per SM, 65,536 registers per SM and 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs, 1,024 threads per CTA, 512 TMEM columns per SM and 180,000,000,000 bytes of HBM. Count padding, allocator and native workspace overhead, and concurrent CTAs. Clamp queried SM count to FK_TARGET_SMS when sizing persistent work, split counts and per-SM workspaces. Use the queried count when the override is absent.
- Normalize capacity per operation to B200. Local GB300 measurements establish correctness and diagnose mechanisms. Official full-coverage B200 results govern ranking and promotion. Both tensor paths use FP16 operands and FP32 accumulators.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Layout and dtype |
|---|---|---|
| A | M × K | Row-major FP16 activations |
| B | N × K | Row-major FP16 weights |
| C | M × N | Row-major FP16 caller-owned destination |

- C[m,n] is the sum over k of A[m,k] × B[n,k], rounded to FP16. Use FP32 accumulation and round the completed reduction at the destination.
- Inputs are read-only. Each valid output element has one writer, and the caller observes completion on its current stream.

## 2. Decision DAG + phase order

| Phase | Decision | Dependency | Completion |
|---|---|---|---|
| M0 | D0.1 | Card contract and route measurements | M0-gate |

## 3. Decision details

### D0.1 Route-scoped M0 topology contract

- **Action** — Select a row-count route at dispatch, keep each output tile CTA-owned through the final FP16 write, and validate the measured consumption and resource contract for that route. [VERIFY: correctness] [VERIFY: ncu-direct]
- **Purpose** — Cover launch-limited, split-reduction and sustained-GEMM regimes while fixing the descriptor tail's load bounds and write ownership. Gather evidence per route and for the exact B200 failure case.
- **Trigger condition** — Apply before M0 closes. Select a short row-vector route when sharing a weight row across a small activation batch supplies enough CTAs, an intra-CTA split-K route when distributing K increases useful parallelism, and a descriptor-fed route when larger row counts sustain the tiled main loop. Use the preset bounds in Worked Example. Apply the selected route's tail predicate on a partial tile. Submission 107430 [MEASURED, official B200] triggers the exact descriptor-case replay.
- **Cost** — The short route repeats input reads across output columns and exchanges warp partials. Split-K holds an FP32 partial per K group and uses shared memory to merge and reorder results. The descriptor route holds multiple paired shared operand faces, completion state and one FP32 TMEM result tile. The shifted load can reread valid rows. Price these resources using the strictest B200 residency ceiling.
- **Depends on** — None. This is the foundation decision.

**Tile ownership and launch footprint**

| Route | CTA ownership and input boundary |
|---|---|
| Short | One CTA per output column and activation row tile. Share that column's weight vector inside the CTA. Mask invalid activation rows and their output stores. |
| Split-K | One CTA per output rectangle across rows and columns. Partition K within the CTA, zero invalid activation rows at load and mask their stores. Accumulate the group sum before the destination cast. |
| Descriptor | One CTA per output row tile spanning all columns. Use the in-bounds load and disjoint store contract below for partial tiles. |

**Intermediate consumption-path ledger and shared-memory access atoms**

The MMA-to-MMA intermediate ledger is **none**. The physical accumulators below terminate in reduction or writeback. Each row endorses shared storage for an operand, synchronization state or terminal consumer. The atom families come from the route-specific SM100 cubins and lowered IR in Worked Example.

| Route and value | Producer orientation → consumer and required orientation | Ruling and access atoms | Falsification |
|---|---|---|---|
| Short FP32 warp partials | Lane K stripes for owned row/column pairs → CTA sums for those outputs | [SOURCE: smem] [MEASURED, SM100 compile] Intra-warp shuffle, scalar STS → LDS for the cross-warp exchange. | A missing cross-warp contribution fails a striped K input check. |
| Split-K activation face | M × K step per group → A fragment for the group's MMA | [SOURCE: smem] [MEASURED, SM100 compile] Vectorized LDGSTS → LDSM → register fragment. | Wrong K-group or row ownership fails a striped K or masked row-tail replay. |
| Split-K weight face | N × K step per group → B fragment viewed as K × N | [SOURCE: smem] [MEASURED, SM100 compile] Vectorized LDGSTS → LDSM → register fragment. | A weight impulse in one K group changes exactly its output columns. |
| Split-K partial and output exchange | Group × M × N RF accumulator → FP32 sum over groups → M × N FP16 store layout | [SOURCE: smem] [MEASURED, SM100 compile] STS → LDS for partials and STS.U16 → LDS.U16 for terminal layout exchange. Recycle feed storage after retirement. | An omitted group or early cast fails a cancellation-heavy check. A second live allocation breaks the budget. |
| Descriptor weight face | N × K step → A operand of the physical N × M accumulator | [SOURCE: smem] [MEASURED, SM100 compile] UTMALDG.2D → SMEM-descriptor read by UTCHMMA. | RF feeding or a duplicate landing changes the access path and placement. |
| Descriptor activation face | M × K step → B operand viewed as K × M | [SOURCE: smem] [MEASURED, SM100 compile] UTMALDG.2D → SMEM-descriptor read by UTCHMMA. Transpose through the descriptor view. | A materialized transpose changes the access path. Incorrect orientation fails row/column impulses. |
| Descriptor completion and allocation state | Supply and MMA completion epochs → stage and result owners | [SOURCE: smem] [MEASURED, SM100 compile] Mbarrier arrival → phase-check wait. The TMEM allocation instruction publishes to SMEM and a scalar LDS reads the result. | A stale epoch, bad transaction count or premature reuse fails synchronized wraparound. |
| Descriptor FP16 writeback exchange | N × M FP32 TMEM accumulator → converted FP16 fragment → row-major output owners | [SOURCE: smem] [MEASURED, SM100 compile] LDTM to RF before conversion, then matrix STSM → vectorized LDS.128. Recycle operand storage after the drain. | Incorrect ownership fails the guarded replay. A concurrent extra exchange face breaks the budget. |

**Issue order and segmented live-set budget**

[GATHER: none] The feed coordinates are affine. [PHASE: none] Each tile has one descriptor consumer or independent K groups with one terminal merge. [SYNC: none] for short and split-K supply, where the issuing threads cooperate in the CTA. Their reduction rendezvous are terminal exchanges. [SYNC: mbarrier-pipeline] for descriptor TMA arrival and MMA retirement.

| Segment | Issue order and wait target | Allowed simultaneous live values and budget |
|---|---|---|
| Short load, multiply and reduce | [MEASURED, SM100 compile] Global operand loads feed FP32 products and lane sums. Lane shuffle precedes cross-warp publication. The CTA waits for the current tile's published partials. | Current operand vectors and address/mask state coexist with lane partials. Operand vectors die before the warp partial exchange. |
| Split-K prologue and steady state | [MEASURED, SM100 compile] Prime the first paired K step. Each iteration waits for the pair issued in the prologue or preceding iteration, loads MMA fragments and permits refill of the slot after the current shared reads. | Each group keeps its own RF accumulator. The non-accumulator set is current-step operand fragments and copy/address state. The starting layout holds one paired SMEM slot per K group. |
| Split-K drain and writeback | [MEASURED, SM100 compile] Drain the outstanding copy group, exchange and sum the current tile's group partials, then convert the merged fragment. | Feed fragments retire at the final MMA. Group partials die at reduction and merged FP32 dies at conversion. Recycle storage and keep one result per output element. |
| Descriptor prologue and steady state | [MEASURED, SM100 compile] Prime two paired K steps. Wait for supply of the current step issued in the prologue or an earlier iteration. Issue the current MMA chain, wait for the previous chain to retire before reusing its stage, and issue the future refill while the current chain is in flight. | One FP32 result in TMEM, paired SMEM stages and completion state. Only scalar issue/address state lives in GPRs during the steady main loop. |
| Descriptor drain and writeback | [MEASURED, SM100 compile] Wait for the last issued chain, then read TMEM, convert to FP16, exchange and store the tile's owned elements. | Operand faces and epochs retire before their storage is recycled for terminal exchange. FP32 dies at conversion. The remaining set is the converted fragment, addresses and predicates. |

- [ESTIMATE, from the measured segment peaks in Worked Example] Cap the GPR working set by segment. On spill, first end upstream lifetimes at the listed boundaries, then narrow in-flight non-accumulator operand or epilogue fragments within the same ownership and access path. An extra simultaneously live full fragment or nonzero local-memory spill falsifies the resource model.
- A supply stage is one paired K step consumed by a chain of native MMA atoms. Use the starting stage settings in Worked Example. A finer-stage candidate requires a joint supply/consumer-granularity verdict before any standalone sweep.
- Tail contract [ESTIMATE, checked locally in Worked Example] — Full descriptor tiles store their output rectangle without a row predicate. For an incomplete tile, use a last-complete in-bounds load rectangle when its origin and alignment satisfy the descriptor. Store only valid rows nominally owned by the final tile. Use the card's actual strides, dtype and storage extents.

### M0-gate

- Whole-machine smoke certificate [VERIFY: correctness] — A passing synchronized launch at card shapes for every delivered route precedes this gate row. Include a full tile, the exact descriptor failure case in Worked Example and a masked split-K tile. Record the first fault at active-stream synchronization together with the route and descriptor extents.
- Card correctness [VERIFY: correctness] — Pass every official workload under the card judge. For the failing UUID, require an active-stream synchronized SM100 replay of the exported candidate, finite correct tail elements, untouched guard rows and disjoint write ownership. Attach the official verdict for the exact source. The GB300 replay and SM100 cross-compile are diagnostic prerequisites.
- Launch and resource predicates [VERIFY: ncu-direct] — Measure each preset in isolation. Confirm a single route launch per call and the grid and block sizes implied by tile ownership and the Worked Example presets. Check compiled shared and TMEM use against Worked Example and B200 residency limits. Confirm zero external reduction workspace and a passing descriptor probe for the load footprint and completion before writeback.
- Mechanism-verification line [VERIFY: ncu-direct] — Keep descriptor stall_barrier within the scope-matched GB300 topology-reference bands in Worked Example. Require zero local load and store spill sectors on all routes [MEASURED, GB300 route audit and SM100 cubin resource reports]. If either mechanism misses, attribute it to the handoff or the live segment before gate closure. Keep the static issue order and access atoms in the compile evidence.

## 4. Known dead ends

| Evidence | Consequence for D0.1 |
|---|---|
| [MEASURED, official B200 submission 107430] The capped-grid seed reached SOL 0.625525 with 24/25 workloads timed and a descriptor-route RUNTIME_ERROR. | Reproduce the exact UUID at active-stream synchronization. Check the original strides and allocation alignment, then isolate load footprint, completion and write ownership. |
| [MEASURED, official B200 submission 107605] The latest completed result in the supplied record reached SOL 0.463734 with 22/25 workloads timed and three runtime errors. | Keep the stronger 107430 artifact available and verify complete route coverage before ranking new variants. |

## 5. Global correctness / performance gate

- Apply the card's per-workload shape, dtype, sanity and numeric checks. [MEASURED, eval/leaderboard.py card configuration] The default absolute and relative thresholds are 0.01 and the required matched ratio is 0.99. Apply workload-level overrides from the manifest. Report runtime errors by workload UUID.
- Use the full card's one-call CUPTI kernel-span device-window geomean and the archived T_b for the loop stop comparison. Scope-filtered runs supply diagnostic evidence. [MEASURED, prior/baseline-b200.json and B200 campaign] Public leader 0.894803, submission 104628. The supplied campaign has no full-coverage B200 score for our candidates.
- For local-memory sectors above zero, inspect the live segment. For barrier stalls above the route band, inspect refill lead, arrival accounting and stage reuse. For excess shared wavefronts with high bank conflicts, inspect layout and swizzle within the measured access-atom family. For excess wavefronts with clean bank counters, inspect scalarization, repeated landing and redundant staging.

## 6. Rules

- Choose delivery granularity within the DAG. A build self-check compiles and probes the local contract. After green, measure each delivery once. Submit the gate as a separate acceptance row. Record build-phase intermediate deliveries under the driver's NEUTRAL semantics. Mount high-risk mechanisms individually with smoke coverage. If the same bundle FAILs twice in a row, unbundle it and temporarily use the conservative form to establish green, then restore mechanisms individually with recorded evidence. Clear the placeholder ledger before gate closure.
- Record shared budgets and knobs for bundled deliveries. Judge the bundle at its declared scope. Attribute a member after an isolated reading. Freeze the API and resource topology at M0-gate. Future lever decisions name and measure their own domains.
- Label measured facts with their job or artifact and estimates with their derivation. Allowed reads include the card, supplied campaign and prior sources, permitted workspace evidence and the Triton hardware KB. Keep sealed reference and oracle implementation bodies out of student reads and out of milestones, probes and KB entries. Use public sources for concepts under the harness rules. Copy only permitted, compatibly licensed code and reject deliveries that include forbidden source, alter harness files, or change the judge or timed boundary.
- Gate rulings are PASS with a measured reading, N/A for an inapplicable line removed from the checklist, DEFERRED with measured same-envelope reference reachability, measured local non-response and a named receiving decision with a falsification test, or INFEASIBLE with metric-by-metric reference comparison and the driver's reachability ruling. Resolve every deferred line at the final gate.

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

- [MEASURED, official card manifest] A and B have element strides (2048, 1), C has strides (128, 1), N = 128 and K = 2048. Official M values in manifest order are 6, 1, 34, 17, 952, 16, 172, 16294, 12251, 64, 63, 2, 93, 4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128.
- [MEASURED, route compile and GB300 route audit] The topology reference is workspace delivery 805f7b1b91e6a5a1bc37ba871707253f7249cf1d, source SHA-256 ebbca3d259893a297f23a2218e071ea6dbeeca39f6f5362d1f0f3f5e021eef00. The route compile used Triton 3.6.0 with target capability 100. The route audit profiled the same source at capability 103 with FK_TARGET_SMS=148.

| Route and scope | M range | Tile M × N × step K | K groups / warps / starting stages | SMEM bytes / TMEM columns per CTA | B200 resident CTA upper bound |
|---|---|---|---|---|---|
| Short, wl1 | 1–2 | 1 × 1 × 2048 | 1 / 4 / 1 | 16 / 0 | 16 |
| Short, wl0 | 3–8 | 2 × 1 × 2048 | 1 / 4 / 1 | 32 / 0 | 16 |
| Split-K, wl2 | 9–128 | 8 × 8 × 64 | 8 / 8 / 2 | 16,384 / 0 | 6 |
| Split-K, wl6 | 129–512 | 16 × 16 × 64 | 8 / 8 / 2 | 32,768 / 0 | 4 |
| Split-K, wl4 | 513–2047 | 16 × 32 × 64 | 4 / 4 / 2 | 24,576 / 0 | 6 |
| Descriptor, wl23 | 2048–9216 | 64 × 128 × 128 | 1 / 4 / 3 | 147,504 / 64 | 1 |
| Descriptor, wl19 | ≥9217 | 128 × 128 × 128 | 1 / 4 / 3 | 196,656 / 128 | 1 |

- [MEASURED, SM100 compiled metadata and GB300 NCU launch metrics] The SMEM column reports dynamic bytes. Static launch SMEM was zero on the profiled scopes. The descriptor paths use dynamic opt-in. Split-K lowers to one paired operand slot per group. [ESTIMATE, SM100 compiled metadata and B200 limits] Compute the residency upper bound from the strictest SMEM, TMEM, rounded register, warp and CTA limit. Descriptor SMEM holds three pairs of FP16 tiles plus 48 bytes of completion/allocation state and padding.
- [MEASURED, SM100 cubins] Split-K uses FP16 mma.sync with a 16 × 8 × 16 native atom and FP32 register accumulation. The descriptor path uses FP16 tcgen05 with FP32 TMEM accumulation. A 128-element K step lowers to eight tensor instructions within a descriptor chain beat.
- [MEASURED, SM100 cuobjdump resource and nvdisasm liveness reports] The table reports per-thread static live GPR peaks at load/setup, main loop or lane reduction, and drain/writeback. [ESTIMATE, from the observed live sets] Use each peak as an inclusive design cap for the segment's non-accumulator GPRs and any co-resident accumulator GPRs. In descriptor steady state the accumulator resides in TMEM, so the main-loop peak directly caps transient GPRs. Recheck liveness after altering issue order or layout. These counts are compile evidence.

| Preset scope | Live GPRs, setup / main / drain | Allocated GPRs / stack bytes / local bytes |
|---|---|---|
| wl1 | 24 / 9 / 8 | 32 / 0 / 0 |
| wl0 | 27 / 11 / 10 | 32 / 0 / 0 |
| wl2 | 19 / 37 / 16 | 40 / 0 / 0 |
| wl6 | 29 / 48 / 31 | 52 / 0 / 0 |
| wl4 | 31 / 77 / 46 | 80 / 0 / 0 |
| wl23 | 40 / 8 / 72 | 78 / 0 / 0 |
| wl19 | 68 / 6 / 134 | 138 / 0 / 0 |

- [MEASURED, GB300 route NCU audit, process 2700456] Each preset had zero median local load and store sectors over three launches. Descriptor stall_barrier medians were 2.92 at wl23 and 3.33 at wl19. [ESTIMATE, 1.25× the matched-scope NCU medians] The upper health bounds are 3.65 and 4.1625, respectively. These bounds catch exposed barrier stalls during the descriptor pipeline and allow the template's profiling noise margin. Collect each scope explicitly through FK_LB_WORKLOAD_SCOPE. Apply these local diagnostic bands on GB300 and judge SM100 runtime through the exact workload replay and official coverage.
- [MEASURED, official B200 submission 107430] wl19, UUID 63929760-1e74-4c64-8016-4d8e1223f97a, returned RUNTIME_ERROR. [ESTIMATE, preset tile arithmetic] M = 14915 gives 116 complete 128-row tiles and a 67-row tail. The final tile owns rows [14848, 14915). The shifted load rectangle is [14787, 14915), with 61 overlapping rows that are read-only for this tile. The FP16 input row stride is 4096 bytes. The descriptor requires 16-byte-aligned bases and strides.
- [MEASURED, GB300 jobs 1795820415 and 1795821385] The smaller shifted descriptor smoke passed with maximum difference zero. The card assessment passed 25/25 workloads, including wl19. [MEASURED, GB300 exact-source Compute Sanitizer replay] The exact UUID passed the synchronized card judge for 10 rounds, with matched ratio 1.0. The guarded replay had matched ratio 1.0 for the tail, intact guards and zero reported memory errors. SM100 compilation passed for all seven presets. A synchronized run on physical SM100 remains open.
- [MEASURED, supplied B200 receipts] Pending submission 107728 already tests the shifted descriptor load and masked tail ownership. Pending 107704 tests short-route predicate specialization. [ESTIMATE, diagnostic alternative for 107430] If the tail fault persists, isolate a bounds-masked pointer tail against the same full-tile descriptor path to distinguish a descriptor-footprint fault from write ownership. Track source hashes and use full official coverage and SOL for promotion.
