# rsi-fb-015 milestone

## 0. Problem statement and target

- Batched causal grouped-query attention prefill over a paged BF16 K/V cache. The frozen card defines the full workload group, inputs, outputs, correctness judge and timing boundary.
- [MEASURED, `arch_baseline.json`] The official B200 scoring baseline `T_b` is 0.5467041419545887 ms, the full-group geomean in the `cupti_kernel_span` device window. [MEASURED, `prior/B200_CAMPAIGN.json`] The public leader scores 0.996676 SOL. The campaign has yet to record a full-coverage result.
- Apply the B200 resource envelope in `prior/HARDWARE.md` to all dispatches, including local tests. GB300 launches establish local behavior. SM100a compilation establishes the exported precision path and resource footprint. Only official B200 results establish timed coverage and rank candidates.
- The driver stop line is the same-window target configured in `task/task.toml` [ESTIMATE, configured target].

target_ms: 0.0000641555
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing entry `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Query, K, V and output are BF16. Offsets and page IDs are int32. LSE is FP32 in base two.
- Offsets delimit each request's query and logical KV ranges. Page IDs map logical positions to physical cache pages. Each query head uses its assigned KV head. For request lengths Q and K, zero-based query row i sees the first `clamp(i + K − Q + 1, 0, K)` logical KV tokens.
- Scores are scaled QK dot products. Write the softmax-weighted value sum and the base-two log of the sum of exponentiated scores. The exact output for an empty visible prefix is zero O and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisite | Closing gate |
|---|---|---|---|
| M0 — Architecture fixed and first runnable version | D0.1 | Frozen workload card and matched launch and lowering evidence | M0-gate |

- Timing reference — use the official B200 `T_b` in §0 and the per-case readings in the Worked Example. The B200 timing archive has an empty kernel and NCU inventory.
- Topology reference — use the workload-matched GB300 launch and NCU replay of the current source and both completed export sources, with their independently lowered SM100a images. The Worked Example binds each reading to its exact source, workload and measurement channel.

## 3. Decision details

### M0 — Architecture fixed and first runnable version

#### D0.1 — Establish the B200 launch and resource-topology contract [VERIFY: ncu-direct] [VERIFY: correctness]

- **Action** — Bind each input regime to a launch topology, an exclusive output owner and a precision and workspace contract.
- **Purpose** — Separate route selection, launch completion, output correctness and timed activity so the first runnable architecture covers the frozen card and the official failure patterns are reproducible.
- **Trigger condition** — Start with the highest-scoring incomplete B200 seed's isolated-query failure and check its BF16 replacement's SM100a launch and both outputs on the matched input. Then replay the latest completed trial's short-KV failures in the Worked Example, covering a request boundary, active-only rows and mixed empty/active rows. Dispatch by input properties and use the UUIDs to reproduce the exact tensors. Compare the matched launch and SASS signatures before attributing a runtime error to dispatch. If source replay completes and both outputs pass, check the frozen timing protocol's expected activity sequence and stream completion before changing the dispatch.
- **Cost** — The isolated tensor route repeats QK and normalization across output channel owners in exchange for a bounded V live set and CTA-local completion. Short-KV reductions use CTA scratch. Grouped attention keeps live FP32 row statistics and output numerators across page tiles and uses CTA operand staging. Split work adds a bounded device workspace and an ordered join. Apply the B200 limits below and file an actual resource reading for each collected specialization.
- **Depends on** — None.

**Dispatch and state ownership**

| Regime | Ownership and state |
|---|---|
| Isolated query grid and a non-short KV extent fitting one page tile | One launch. Each CTA owns a query row, a KV-head group and a disjoint output channel tile. BF16 QK MMA accumulates FP32 logits. Softmax and the value reduction use FP32, and a designated channel owner alone writes LSE. The row cutoff masks page and K/V accesses for this row. |
| Short KV | One fused launch. The active grid assigns visible row/head pairs and uses FP32 SIMT reductions. Empty-tile work owns empty destinations exclusively. Verify the selected specialization and both destinations across request boundaries and tails. |
| Grouped unsplit | One fused launch. Each active CTA owns a query-row tile and KV-head group. BF16 QK and PV MMA chains use FP32 accumulation. FP32 base-two maximum, mass and numerator persist across page tiles. Empty-tile CTAs in the same launch own the empty destinations. |
| Grouped split | The main launch combines a capped persistent active grid with an empty grid. Split producers own disjoint request, head, row and partition records, each carrying FP32 base-two maximum, mass and unnormalized numerator. An ordered join alone normalizes split rows. Unsplit requests in that launch write directly. A zero-mass partition contributes zero. |

**Intermediate consumption paths, buffer inventory and live sets** [MEASURED, matched SM100a TTGIR and SASS in Worked Example]

| Regime or intermediate | Access atoms, order and falsification |
|---|---|
| Isolated BF16 QK input landing and CTA exchange [SOURCE: smem] | Q lands through vector `STS` and is read by `LDSM`. Compiler layout exchanges and FP32 row/value reductions use matrix `STSM/LDSM` or vector/scalar `STS/LDS`. Q/K fragments coexist with FP32 scores at QK, then the layout exchange releases the score fragment as FP32 weights and row statistics become ready. Only weights, the current channel tile's V and the reduction state are required for PV. PV is SIMT so there is no MMA-to-MMA intermediate here. Local spill sectors or an extra launch for these values falsify the budget. |
| Short CTA and split join collectives [SOURCE: smem] | Short layout and collective scratch uses `STS/LDS` and matrix loads where lowered. The join uses `STS/LDS` and shuffles. Index/address and current reduction state live through the owning collective and its scratch is reusable after consumption. Neither route reuses an MMA result as an MMA operand. |
| Grouped active Q, index and K/V landing [SOURCE: smem] | Q uses `STS.128 → LDSM`. Index batches use `LDGSTS → LDS`. K and V use `LDGSTS.128 → LDSM`. Q survives the tile loop. The current K/V slots become reusable after the dependent dot pair. A separate index slot carries the next batch. |
| Grouped QK-to-PV operand [SOURCE: smem] | QK owns FP32 scores as query-head rows by page columns. PV requires query-head rows with page on the A reduction axis, with a different thread/fragment layout. The FP32 score lifetime ends through normalization and conversion. BF16 probabilities move through `STSM → LDSM` to the PV operand layout. Keep row statistics and the FP32 running numerator across trips. Added global weight storage, extra shared landing or local spilling falsifies this route. |
| Grouped full-empty output tile [SOURCE: smem] | The full in-bounds empty branch lands BF16 zeros via `STS.128 → UTMASTG` and drains that tile's store. Mixed and tail tiles use masked pointer stores. LSE uses predicated global stores. Empty staging can alias active scratch across mutually exclusive branches. Any write to an active or out-of-bounds destination falsifies this ownership. |

- **Short and isolated feed** [GATHER: serial] — Resolve the current page IDs before the associated K/V addresses. Independent lanes, heads and CTAs supply latency cover. In the isolated case, QK precedes score normalization and then FP32 value reduction within the same CTA. There is no prior-trip dependency.
- **Grouped feed** [GATHER: prefetched] — Issue order [MEASURED, matched SM100a TTGIR and SASS] starts with one prologue that resolves the first page batch, issues that tile's K/V and issues the next index batch. At loop entry the grouped wait targets the current K/V and following indices issued before this trip, before the fill that consumes those indices. QK, normalization and PV consume the current tile. Release its K/V slot, use the preloaded IDs to issue the next payload and publish the subsequent index batch before the next loop-entry wait. During QK the current address state and operand fragments can coexist with FP32 row state and numerator. Retire scores at conversion, then retire probability and V fragments after PV. Carry only the running attention state and prefetched address state across trips.
- [SYNC: none] [PHASE: none] The same CTA warps stage and consume tiles. CTA-local exchange and copy completion coordinate reuse. The producer-to-join handoff uses stream ordering. There are no separately scheduled consumer warpgroups to stagger.
- Use the measured dynamic shared bytes and live GPR peaks in the Worked Example as resource bounds for the scoped starting specializations. The live GPR peaks bound the non-accumulator live sets conservatively. Check compiled allocations and strictest effective residency on B200. Stage settings are starting values within this topology.
- [ESTIMATE, `prior/HARDWARE.md`] Use at most 48 KiB total shared per CTA under the default budget and 228 KiB per resident SM, including padding and all live buffers. Enforce 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, 255 registers per thread and 1,024 threads per CTA, with target allocation granularity. The measured launch topology uses single CTAs and zero TMEM [MEASURED, matched SM100a capture]. Cap the persistent active grid, partition count and per-SM workspace using the queried device SM count clamped by `FK_TARGET_SMS` when present. Keep total HBM allocations below 180,000,000,000 bytes with headroom, including native and harness allocations.

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** File a same-tree `PROBE PASS max_diff=n/a` for real-shape lowering and synchronized launch of each delivered kernel and enabled empty-store mode. Mount launch-sensitive mechanisms individually and smoke each mount. File the gate as its own `M0-gate` row.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — On each scoped case, match the ordered launch count, grid and block shape, and stay within the matched shared-memory footprint in the Worked Example. Verify zero TMEM in SM100a metadata and zero local load and store sectors on the matching local launches [MEASURED, matched SM100a and GB300 capture]. Record compiled register allocation and resulting B200 residency.
- [ ] **Mechanism-verification line — BF16 isolated launch and short-KV ownership** [VERIFY: correctness] — Require a scoped probe to confirm that the SM100a export lowers the intended BF16 QK path, the isolated and short-KV cases finish on the chosen stream, and both sentinel-initialized destinations agree with the card. Report the SM100a instruction evidence with the probe. For the split case, a visible page perturbation in a nonfirst partition must affect both merged outputs and agree with the card before and after.
- [ ] **Mechanism-verification line — tensor and index feed** [VERIFY: ncu-direct] — In manual scoped NCU runs on GB300, require `stall_long_sb` on the listed attention launches to be at most 1.25× their matching reference readings. Require `tensor_pct` on the listed BF16 attention launches to be at least 0.5× the matching reading [ESTIMATE, band on matched launch baseline]. The band catches loss of the MMA path or exposed index dependencies while allowing variation on small grids. First check path selection, issue order and the wait target on a miss. Record SASS as report evidence.
- [ ] **Whole-machine correctness** [VERIFY: correctness] — Pass both outputs for the full frozen workload group under the unchanged card judge. Record its device-window geomean alongside the official timing baseline. M0 closes on correctness and topology conformance.

For each gate line use **PASS**, **DEFERRED**, **INFEASIBLE** or **N/A**. Record a clean PASS with its measured source. DEFERRED requires measured reference reachability in the same resource envelope, measured unresponsive local levers with a mechanism explanation, and a named receiving milestone. The last structural gate must close all deferred lines or establish INFEASIBLE and refer it to meta. Remove an N/A line only when it is structurally inapplicable. Correctness failures and unexplained mechanism misses keep the gate open.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] Earlier isolated-query repairs changed dispatch and incurred different official workload failures. The recorded runtime errors alone do not identify the failure stage. The matched seed and prior trial evidence in the Worked Example separates observed launch topology from the unestablished cause of those failures.

## 5. Global correctness / performance gate

- Keep the frozen SOL judge and sanity checks. [ESTIMATE, thresholds specified by `eval/leaderboard.py`] For each output apply `max_atol=1e-2`, `max_rtol=1e-2` and `required_matched_ratio=0.99`; paired negative infinities are permitted by the card.
- Use the card's single-call CUPTI device timing protocol and full-group aggregation. Rate official B200 candidates on complete correctness and timing coverage, then by the official SOL score. Treat GB300 observations as correctness, compatibility and diagnostic evidence.

## 6. Rules

- Use the frozen entry and eval card. Delivery granularity is free inside a phase. A build-phase delivery is NEUTRAL until the whole-machine gate and uses compile and GPU probe self-checks. After green, measure each delivery once. A gate is its own row and can reuse the same-tree KEEP reading. Record shared budgets on a bundle and join its decision IDs with `+`. A rejected bundle gets one composite dead-end row. Retry members independently or cite a changed precondition for retrying the bundle.
- If the same bundle fails whole-machine twice, unbundle before retrying. Any failure-triggered temporary form is recorded with `[PLACEHOLDER: <id> → <real form>]` and must be cleared with `[RESTORED: <id>]` before gate closure. Freeze the entry and topology at M0 close.
- Mark readings [MEASURED] with source and job or capture identity, and proposed thresholds [ESTIMATE] with their basis. Report the workload, source hash, device and timed window for any reading used in a comparison.
- Read the working `kernel.py`, frozen card, `prior/`, this milestone and relevant `hw_kb/triton/` entries. Keep oracle paths, sealed internals, other student candidate trees and hidden evaluation assets outside the student read scope. Public mechanism descriptions may inform original work. Reject copied online or oracle implementation code and any copied prior implementation without a permitting licence.
- INFEASIBLE requires a metric-by-metric comparison with the reference and measured reachability counter-proof. Only the meta diagnosis `cause_class: INFEASIBLE` can stop the loop, with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

### Tightness rules for performance metric lines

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

**Official B200 coverage and timing anchors** [MEASURED, `prior/B200_CAMPAIGN.json`, live receipt and frozen card]

| Submission and failure | Workload and UUID | Requests / query rows / logical IDs / physical pages / empty rows | B200 `T_b` (ms) |
|---|---|---:|---:|
| 106734 · 0.955312 SOL · 37/38 timed · RUNTIME_ERROR | `wl1` · `25f2945c-c282-47a9-ac12-bbc702a218f4` | 1 / 1 / 34 / 51 / 0 | 0.2215205 |
| 107846 · 0.903064 SOL · 35/38 timed · RUNTIME_ERROR | `wl5` · `76331469-20ab-4e88-ad6a-6f165466df16` | 2 / 78 / 4 / 13,719 / 74 | 0.390929 |
| 107846 · RUNTIME_ERROR | `wl22` · `0f85513f-44b9-4f97-b8be-bef27590486c` | 1 / 2 / 3 / 13,469 / 0 | 0.21984 |
| 107846 · RUNTIME_ERROR | `wl30` · `cb6b20f1-092f-4377-814c-dbc02472242a` | 1 / 30 / 1 / 2 / 29 | 0.213793 |

- [MEASURED, frozen workload capture] The card contains 38 workloads, 32 query heads, 8 KV heads, 128 channels and 1 token per page. The scoped Q/O strides are `(4096,128,1)`, K/V strides `(1024,1024,128,1)`, LSE strides `(32,1)` and offset/ID strides one, in elements. Tensor bases were at least 16-byte aligned. Preserve actual page IDs and offsets. For `wl5` these offsets are Q `[0,5,78]`, KV `[0,3,4]`. Replay `wl22` for causal active-only writes and `wl30` for the one-visible-key tail and mixed empty/active ownership.
- [MEASURED, current matched source and SM100a lowering] The isolated route covers 1 request, 1–2 query rows and 5–64 total page IDs. Use a power-of-two tile bounded by 16, 32 or 64 pages, a padded 16-row MMA tile for 4 live heads, 32 output channels per CTA, 4 warps and an initial stage setting of 1. The current `wl1` export uses `HMMA.16816.F32.BF16` for logits and FP32 SIMT for values. Packed INT4, native INT4 and NVFP4 footprints are all zero.
- [MEASURED, current matched source and lowering] Fused short dispatch covers at most 4 total logical page IDs. The grouped tile owns 4 query rows and 4 heads with 4 warps. The grouped feed starts at 32 pages, or 64 for the small-row grouped specialization and split partitions. Compiler starting stages are 3, with one K/V slot pair and one index slot observed in the compiled grouped loops. Empty tiles cover 1 query row below 512 total queries and 4 rows otherwise. The large full-empty branch lands a 32,768-byte BF16 tile.
- [MEASURED, current matched source and lowering] The split launch is eligible from 512 total page IDs when at least 8 effective SMs are available. A request with at least 512 pages and 1–16 active rows can split into 128-page partitions. Use one 132-float record per partition, request, active-row slot and query head, containing 128 numerator values, maximum, mass and padding. At `wl37`, the effective SM cap is 148, 144 active CTAs contribute to the producer grid, and 20 reserved partitions use 91,914,240 bytes.

**Current architecture reference** [MEASURED, matched GB300 launch/NCU and SM100a capture `/tmp/rsi-d01-m0-jIh7cp`, source SHA-256 `ee474bbc64232b39b5f0bdc13612b4dc2c4b14d793072358e483ac55d4725c4e`]

| Case and route | Grid × threads | Dynamic shared (B) | SM100a allocated / peak live GPR per thread | `stall_long_sb` | `tensor_pct` |
|---|---:|---:|---:|---:|---:|
| `wl1` isolated BF16 logits | (4, 8, 1) × 128 | 12,288 | 96 / 91 | 7.11 | 0.18 |
| `wl5` short, two requests | 206 × 128 | 1,024 | 32 / 27 | 7.40 | 0 |
| `wl22` short, active-only | 66 × 128 | 1,024 | 32 / 26 | 11.70 | 0 |
| `wl30` short, mixed empty and active | 62 × 128 | 512 | 32 / 30 | 15.32 | 0 |
| `wl11` grouped BF16 unsplit | 2,184 × 128 | 32,768 | 96 / 90 | 7.93 | 1.10 |
| `wl25` wide full-empty store specialization | 2,644 × 128 | 32,768 | 32 / 28 | 38.44 | 0 |
| `wl37` grouped split producer | 1,014 × 128 | 39,168 | 168 / 164 | 6.04 | 1.99 |
| `wl37` split join | (17, 32) × 128 | 2,048 | 48 / 45 | 37.83 | 0 |

- [MEASURED, same capture] On all listed launches the GB300 counters report zero static shared and zero local load/store sectors. The SM100a images have zero stack and zero TMEM. All scoped cases passed the card comparison and exact empty-row checks with prefilled destination sentinels. [MEASURED, GB300 job 1795841346, source commit `c14f85901682ba88feff10296c2604912ca181d4`] The source passed all 38 workloads locally. It was submitted to official B200 as 107942 and was pending in the live receipt.
- [MEASURED, same capture, `split.log`] On `wl37`, changing the last page of request 6 at logical position 2,508 changed both merged outputs at query row 471. Both runs agreed with the frozen reference.
- [ESTIMATE, B200 ceilings with register allocations rounded at 256 registers per warp] For the measured images, residency is bounded by 5 CTAs per SM for isolated and grouped unsplit, 16 for narrow short, 7 for wide-empty, 3 for split production and 10 for join. Confirm the effective bound with allocation granularity, static and dynamic shared and concurrent CTAs.

**Exact prior exports** [MEASURED, same workload and seed, `seed-ncu.csv`, `trial107846-ncu.csv` and SM100a SASS in the matched capture]

- `wl1`: 106734 (`de8dde4acf32…`) uses the grouped BF16 QK/PV route, one 9 × 128 launch and 39,168 dynamic shared bytes. 107846 (`eabf90277517…`) uses an isolated BF16 dual-MMA route, one 8 × 128 launch and 18,432 dynamic shared bytes. Both have 32 static BF16 HMMA sites in the scoped images. The 107942 image has 16 such sites and 12,288 dynamic shared bytes, with output-channel tiling and FP32 SIMT PV. These are static footprint counts.
- `wl5`, `wl22` and `wl30`: all three sources have the same respective single fused launch grids, blocks and shared bytes listed above, and all three use SIMT arithmetic with zero BF16 MMA sites in these specializations. Both prior exports launched successfully and passed the scoped local outputs, including the exact empty-row pair. These observations narrow the short-KV investigation to differences beyond a gross route or launch-footprint change. A new dispatch hypothesis needs a source-matched divergence in specialization, pointers or outputs, or an activity-sequence difference on the official timing path.
