# Paged grouped-query decode milestone

## 0. Problem statement and target

- **Operator** — Batched grouped-query decode over a paged BF16 KV cache. The destination-passing entry writes an attention vector and base-two log-sum-exp for each query head. The frozen workload group is in Worked Example.
- **Reference and judge** — `eval/leaderboard/problem.json` supplies the FP32 definition and official B200 SOL-ExecBench timing anchors. Use the unchanged `gpu_entry.sh all` for correctness and timing, and `gpu_entry.sh ncu` for the representative profiler case. `window.toml` defines the call boundary.
- **Target** — Match the card's geometric-mean `T_SOL` on the device window [ESTIMATE, derivation in Worked Example]. The official objective is the complete-workload B200 SOL score.
- **Hardware** — B200 SM100/SM100a is the target. GB300 SM103 supplies locked local evidence. Apply the B200 resource ceilings and SM-count policy in `prior/HARDWARE.md` throughout.

target_window: device
target_ms: 0.0011229168

## 1. Problem contract (Math Spec)

`run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` writes the supplied destinations.

| Tensor | Logical layout | Dtype |
|---|---|---|
| `q`, `output` | [sequence, query head, feature] | BF16 |
| `k_cache`, `v_cache` | [page, page offset, KV head, feature] | BF16 |
| `kv_indptr` | [sequence boundary], starting at zero and ending at the index-list length | INT32 |
| `kv_indices` | [logical token position] containing physical page IDs | INT32 |
| `sm_scale` | Scalar | FP32 |
| `lse` | [sequence, query head] | FP32 |

For each sequence, logical tokens come from its half-open interval in `kv_indptr`. Each query head shares its KV head with the other query heads in its group. For a nonempty interval, let `s_t) be the scaled dot product of the query and gathered key at position `t`, `v_t` the gathered value, and `m` the maximum score. The output is `sum(exp(s_t − m) * v_t) / sum(exp(s_t − m))` and LSE is `(m + ln(sum(exp(s_t − m)))) / ln(2)`. Repeated physical page IDs contribute once per logical occurrence. An empty interval yields a zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
|---|---|---|
| M0 | D0.1 → M0-gate | Certify the launch split, intermediate consumption paths, and paired issue order and live-set bounds on the runnable foundation. |

- **Scoring reference** — [MEASURED, `arch_baseline.json`] The B200 reference `T_b` geomean is 0.11801623728505178 ms in the `cupti_kernel_span` device window. It provides timing only. B200 reference launch, access-atom, schedule, stall, wavefront, and live-set comparisons are unverified.
- **Local architecture evidence** — [MEASURED, jobs 1795797613 and 1795799005] The correctness-qualified checkpoint is `75138ef63c729b4fdd46979d5d17549da30c6dc7`. Use its run-local GB300 launch replay and compiled readout in Worked Example for topology. The representative direct-path NCU reading is comparable to the same-run seed profile from job 1795797302. The supplied prior is the architectural starting point and has an unknown licence in `prior/SOURCES.json`.

## 3. Decision details

### D0.1 Certify the run-local paged decode topology

- **Action** — Certify the qualified public entry's direct, row-split, and packed-chunk paths with the consumption ledger and paired schedule and live-set bounds below.
- **Purpose** — Preserve direct destination ownership for short rows, share indexed KV work within each grouped CTA, and give each split route a complete and ordered partial-to-merge handoff.
- **Trigger condition** — A runnable checkpoint exists and its dispatch, operand transport, or schedule and live-set evidence is missing from the M0 ledger. Use the real card inputs, starting with the previously failing cases in Worked Example. Carry forward scoped evidence on the same source tree.
- **Cost** — The tiny route spends repeated KV loads across query heads to keep a warp-local reduction. Grouped decode consumes shared tiles, exchange scratch, and live register fragments. Split routes also pay global FP32 partial stores and reads plus a merge launch. Streaming overlaps next-tile address and copy state with the current numerator. Worked Example supplies the observed footprint and conservative per-segment bounds.
- **Depends on** — None.

**Launch split and ownership** [MEASURED, D0.1 launch replay in Worked Example]

| Public route | Launches in stream order | CTA ownership and handoff |
|---|---|---|
| Tiny direct | `_small` | One warp per query head. It gathers valid pages, performs FP32 reductions, and writes both destinations. The score and weighted-value exchange stays within the warp. |
| Grouped direct | `_decode` | One CTA per query-head subgroup of one KV head. It consumes the row tile and writes both destinations. |
| One-row split | `_decode` → `_merge` | The first CTA owns a subgroup and a disjoint row-relative interval. The merge owns the final heads and consumes the initialized per-head split slots from global scratch. |
| Packed single-tile or streaming | `_chunked` → `_chunked_merge` | The first CTA owns a packed slot and KV-head group. It clips the chunk to its actual sequence boundaries. The merge owns a head group of one sequence and consumes only that sequence's initialized slots. |

- **Global split ABI** [MEASURED, same replay and compiled readout] The producer writes a normalized FP32 partial vector with vector global stores and a base-two FP32 partial LSE with a scalar global store. The merge reads vectors with vector global loads and reads LSE with vector or scalar loads on the one-row route and scalar loads on the packed route. Empty partials have zero weight. Combine finite partials by LSE-relative weighting and preserve the all-empty result in §1. Both launches run on the same CUDA stream, where producer completion makes the scratch visible to the merge. The scratch lives from allocation through the merge's last read.
- [SYNC: none] [PHASE: none] Each CTA has a cooperative compute role. The split handoff uses stream ordering, and the compiler-managed copies and reductions synchronize inside the CTA. There is no dedicated supply role or cross-consumer phase handshake on the replayed tree.
- [GATHER: serial] The tiny and single-tile routes issue page-index loads before their dependent K/V loads. Packed decode first resolves the slot's sequence from device offsets. The same tile's page mapping feeds both operands.
- [GATHER: prefetched] Streaming still resolves a tile's page IDs before its K/V addresses. Its steady-state issue order places the next tile's page-index load within the current value chain, ahead of the next consumer's copy wait. The per-route K/V issue windows are in Worked Example.

**Intermediate consumption-path ledger** [MEASURED, D0.1 GPU cubins and offline SM100 cross-check in Worked Example]. The CTA owns each shared-memory exchange. The tiny kernel has no shared allocation and consumes values from registers with warp shuffles. The following rows cover the grouped and merge exchanges.

| Buffer and lifetime | Producer and write atom | Consumer and read atom |
|---|---|---|
| [SOURCE: smem] Grouped Q tile, resident from its initial load through the last score contraction | Vector `STS.128` from gathered Q registers | Matrix `LDSM` for the score MMA's Q operand |
| [SOURCE: smem] Grouped K tile, current tile through score operand consumption | Single-tile `LDG` into registers then `STS.128`. Streaming direct global-to-shared vector `LDGSTS` | Matrix `LDSM` for score K. Streaming also shows compiler layout repacking with shared scalar loads. |
| [SOURCE: smem] Grouped V tile, current tile through value operand consumption | Single-tile `LDG` into registers then `STS.128`. Streaming direct global-to-shared vector `LDGSTS` | Transposed matrix `LDSM` for value V. Streaming also shows compiler layout repacking with shared scalar loads. |
| [SOURCE: smem] Packed BF16 weights, from FP32 conversion to the value contraction | Matrix `STSM` from the score layout | Matrix `LDSM` for the value MMA's weight operand |
| [SOURCE: smem] Grouped gather and row-reduction exchanges, consumed within the current tile | Compiler shared scalar stores for cross-warp reductions and the representative direct path's page-index redistribution | Scalar shared loads for reductions and vector shared loads for the representative index redistribution |
| [SOURCE: smem] Grouped epilogue rearrangement, from final normalization to vector stores | Direct matrix `STSM` or split vector `STS.128` | Direct `LDS.128` or split `LDS.64` in the store layout |
| [SOURCE: smem] Merge CTA reduction and layout scratch, consumed within the reduction or final store segment | One-row scalar `STS`. Packed scalar `STS` and vector `STS.64` | One-row scalar `LDS`. Packed scalar and vector `LDS`, `LDS.64`, and `LDS.128`. |

**Paired issue order and live set** [MEASURED, D0.1 compiled readout in Worked Example]. The tables give the allowed coexistence. Each corresponding cap in Worked Example bounds the non-accumulator subset with the larger of the two measured total register peaks. Q remains CTA-resident, with operand fragments in registers at MMA issue. Row maxima, denominator, and numerator remain FP32. The grouped contractions consume BF16 operands with FP32 accumulation.

| Grouped segment | Issue order and readiness | Allowed live values |
|---|---|---|
| Gather and stage | Load page IDs before dependent K/V transfers. Streaming primes the first tile in the prologue. Before scoring a tile, consume the K/V copies committed on entry or on the preceding trip. | Resident Q, current page IDs, masks, and address temporaries, current operand staging, carried row state. |
| Score | Warp-synchronous score MMA reads ready Q/K fragments. Independent score-mask instructions may interleave with score MMA issue. | Q and K operand fragments, current scores, staged V, carried row state. |
| Normalize and pack | Completed scores feed the max and sum, and BF16 weight conversion supplies the value operand. End the score live range at its last normalization use and the FP32 weight live range after its last reduction or conversion use. | Current score and weight fragments, row statistics, correction factors, carried numerator, staged V. |
| Value | Warp-synchronous value MMA consumes packed weights and V with the corrected numerator. The single-tile routes then proceed to finalization. | Packed weights, V fragments, running numerator and row statistics, and resident Q if reused. |
| Streaming refill | Issue the next page-index load before the final current value MMA. Issue and commit the next K/V transfers in the same trip. The next iteration waits for those copies before its operand read. The single-tile routes have no async-copy wait or refill. | The tail of current value operands, running state, next page IDs, masks and addresses, and the replacement tile's staging. Release current operands at their last use. |
| Finalize and store | Drain outstanding streaming copies on exit and write the normalized destination or partial vector and LSE after the final value contribution. | Final numerator and row statistics, conversion and store-address temporaries. Release the FP32 result after its last conversion or store use. |

| Other route and segments | Issue order and allowed coexistence |
|---|---|
| Tiny direct, gather → score → weights → weighted value → stores | Page IDs feed the K/V loads. The V load may issue during the early gather. Score uses FP32 products and warp reductions with Q, K, and the early value fragment live. Stable max, exponentiation and sum consume score and row scalars. The weighted value reduction consumes the weights and V. Release the score and raw weights at their last use, and retain only values still needed for the two destination stores. |
| One-row or packed merge, address → LSE and weight setup → weighted reduction → epilogue | Resolve the split range and load LSEs before their dependent weights. Vector loads for the same interval may issue while the LSE chain runs. LSEs, max, correction, weights, partial vectors, and the current FP32 numerator and denominator may coexist during the reduction. The packed merge carries only the running row state into the next slot tile. Finalize both destinations and end FP32 output lifetimes at their final conversion or store. |

- **Spill yield ladder** — Release obsolete score and FP32 weight fragments after their last consumer. If pressure persists, shorten page, address, and layout-packing lifetimes within the same dependency order. Persistent spill, a changed transport path, or a segment over budget falsifies the contract on that tree. Report the affected route and segment to meta.
- **Build self-check** [VERIFY: correctness] — Attach a same-tree GPU verdict on the launch split, shared-buffer paths, and issue/liveness pair. For each populated specialization, synchronize the real DPS entry, record device activities and compiled resources, and associate the operand/exchange instructions and live ranges with their consumers. Compile the same specializations for SM100 and record any differences. Keep instruction transcription in the report and use the probe verdict for acceptance. Reuse the existing run-local replay on its matching source.

### M0-gate

- [ ] **Entry prerequisite** [VERIFY: correctness] — Attach a passing whole-machine smoke certificate on the gate tree. Every kernel in each populated dispatch route must lower and complete on real card inputs.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Require both destinations to pass the unchanged full-card checks, including the split handoffs on the card's fresh inputs, and a valid timed result for every workload. Cite the same-tree result when it is already available.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Require the per-call kernel identities, order, grid, and block from the D0.1 launch table [MEASURED, D0.1 replay]. Use CUDA activities and launch metadata for branches outside the representative NCU window. Extra materialization launches, missing merges, and wrong ownership falsify the launch split.
- [ ] **Operand and schedule mechanism** [VERIFY: correctness] — Require a probe verdict for each populated path on the replayed transport, readiness and overlap predicates, and the per-segment bounds in Worked Example. Enforce the B200 resource ceilings. Require zero compiled spill on the replayed variants [MEASURED, D0.1 replay]. Missing staging, refill first issued at the next consumer, or live values over budget fails the applicable local line.
- [ ] **Gather mechanism** [VERIFY: ncu-direct] — On the representative direct launch under the same local profile, use `stall_long_sb ≤ 4.25` [ESTIMATE, 1.25 × the seed median in Worked Example]. This catches a larger serialized indexing cost while allowing the observed seed spread. When the local counter is unavailable, use the direct-path index-to-operand reading from the D0.1 probe. Use the replay's order and wait-target evidence for streaming. The B200 reference comparison is unverified.
- [ ] **Performance record** — Record the full-group device geomean against §2's timing anchor and §0's target. M0 closes on correctness, runnable coverage, and mechanism evidence. The device target governs the stop and the official full-workload score governs B200 promotion.

| Per-line ruling | Required evidence or action |
|---|---|
| PASS | Record the passing result with its job or artifact on one line. |
| N/A | Remove the line only when runtime evidence shows the predicate is structurally inapplicable. Use the specified observation when a counter is unavailable. |
| DEFERRED | Require measured reachability within the same envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. D0.1 topology and correctness must close at M0, which has no later gate. |
| INFEASIBLE | Provide a metric-by-metric comparison and an optimistic lower bound per §6, then send the evidence to meta. |

Resolve any missed mechanism predicate before closing M0, including when the device time reaches the target.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] The previous official export returned runtime errors on the packed route cases in Worked Example. The grader's details are empty. The local checkpoint uses ordinary stream ordering. The cause of the official errors and the new checkpoint's B200 coverage remain unverified.

## 5. Global correctness / performance gate

- **Correctness** — Keep the card's per-workload and per-output tolerances, dtype, shape, nonfinite, all-zero, and integrity checks. Empty partials and rows follow §1 and D0.1.
- **Performance** — Preserve the exact card inputs, timing and warmup protocol, shifted buffers, cache conditioning, locked clocks, and `cupti_kernel_span` device-window provenance. Use the complete group's geometric mean for the device stop. Use official SOL on the exact, complete B200 artifact for ranking.
- **Health** — Attribute launch misses to dispatch, split ownership, or unexpected materialization. Attribute an increased direct-path gather stall to the index-to-operand chain first. Attribute spill to the measured live-set segment. Compute residency from the tightest effective resource limit, including simultaneous CTAs and compiler scratch. Check the exported path for SM100 and use the target SM count for SM-scaled scheduling.

## 6. Rules

- Deliver dependency-respecting slices. Before first green, compile and probe each build slice and record it as NEUTRAL. Submit the closing gate separately after whole-machine smoke. Freeze the entry signature and resource topology at M0 acceptance. The starting stage settings are levers for later priced decisions.
- After green, measure changed trees, retain the same-tree reading when the source is identical, and revert clear independent regressions. Join co-delivered decision IDs with `+` and record shared budgets. Mount each new launch-sensitive mechanism with its own smoke check. If the same multi-decision bundle FAILs twice in a row, unbundle before retrying and use a conservative form only if needed, recording its placeholder and restoration. Declare a step package for a phased coupled restoration.
- Record observations with [MEASURED, job or artifact] and calculations or expected bounds with [ESTIMATE]. Preserve the measurement tree, workload, device, and window.
- Read the card, checked-in starter, supplied prior with provenance, and run's Triton SM100 hardware KB. Require a permitting licence before importing prior code. Keep online code, sealed reference payloads and oracle implementation bodies outside the milestone, probes and KB. Use original mechanism descriptions and GPU-certified hardware examples.
- An INFEASIBLE stop requires a meta diagnosis with reachability BLOCKED and a supported optimistic lower bound above 1.20 × the target [ESTIMATE, policy threshold]. Measurements of a reference meeting the line within the same envelope cannot support that outcome.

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

**Frozen card** [ESTIMATE, card-declared axes]. There are 32 query heads, 8 KV heads, 4 query heads per KV head, 128 features, and one token per page. `kv_indptr` has length B+1. Scale is 0.0883883461356163. Coverage is every exact card entry.

| Workloads | Batch B | Allocated pages | Logical indices I |
|---|---:|---:|---:|
| wl0–wl15 | 1 | 11–9,341 | 2–547 |
| wl16–wl31 | 16 | 1,069–81,390 | 1,034–20,911 |
| wl32–wl47 | 64 | 60,071–68,237 | 50,902–58,966 |

- **Target derivation** — [MEASURED, `arch_baseline.json` and card] B200 `T_b` geomean is 0.11801623728505178 ms. [ESTIMATE, geomean of the card's B200 `T_SOL` normalizers] 0.0011229167624029928 ms rounds to the configured device target, which is about 0.9515% of `T_b`.
- **B200 envelope** [ESTIMATE, `prior/HARDWARE.md`] Use 148 SMs and the tighter of the queried count and `FK_TARGET_SMS` when set. Shared memory caps are 48 KiB static/default per CTA, 227 KiB per opt-in CTA, and 228 KiB per SM. Register, thread, warp, and CTA caps are 65,536 registers, 2,048 threads, 64 warps, and 32 CTAs per SM, with 255 registers per thread and 1,024 threads per CTA. The replay uses one-CTA clusters. TMEM allocations must fit 512 columns per SM. The total HBM budget is 180,000,000,000 bytes including the harness and runtime headroom. The observed direct representative footprint limits expected residency to at most 2 CTAs per B200 SM [ESTIMATE, register ceiling and local launch metadata].
- **D0.1 launch replay** [MEASURED, locked GB300 card runner, 2026-11-27 17:07 UTC, `/tmp/rsi-fb-013-d01.c3isJQlO/replay.log` and `launches.json`]. The kernel source is the same as job 1795797613, SHA-256 `dc22cba2da06aeba7ccdf3ff6346257c6ac0e4a274f3020a4d01504f87722f2d`. All 48 real calls completed and matched the observed CUPTI launch lists. The replay captured 10 launch configurations and 15 kernel specializations, zero compiled spill and no TMEM use. The same specializations compiled offline for SM100. The full-card numerical run and timing are job 1795797613 [MEASURED], with all 48 workloads correct and a 0.0161 ms local device-span geomean.

**Dispatch thresholds and starting configuration** [ESTIMATE, current entry and frozen axes]. Stages are starting values. The `B > 1` unsplit fallback below the packed-dispatch cutoff (`B < 32` and `I ≤ 32B`) is unpopulated on the card. Its source declares one grouped streaming decode with direct stores, which is outside the measured contract.

| Card regime | Heads per decode CTA | Tile / chunk tokens | Split or slot domain | Decode warps / stages |
|---|---:|---|---|---|
| B = 1, I ≤ 4 | 1 | next power of two of max(1, I) | Direct | 1 / compiler default |
| B = 1, 4 < I ≤ 128 | 2 | max(16, next power of two of I) | Direct | 4 / 1 |
| B = 1, 128 < I ≤ 512 | 2 | 64 / variable, minimum chunk parameter 64 | 8 splits | 4 / 2 |
| B = 1, I > 512 | 4 | 64 / variable, minimum chunk parameter 32 | 12 splits | 4 / 2 |
| B = 16, I ≤ 281B | 4 | 64 / 64 | floor(I / chunk) + B packed slots | 4 / 1 |
| B = 16, 281B < I ≤ 1024B | 4 | 32 / 128 | floor(I / chunk) + B packed slots | 2 / 2 |
| B = 16, I > 1024B or B = 64 | 4 | 64 / 256 | floor(I / chunk) + B packed slots | 4 / 2 |

**Launch predicates and footprint** [MEASURED, D0.1 replay]. Each cell gives grid dimensions × threads per CTA, followed by dynamic shared bytes per CTA. Shorter grids omit trailing unit dimensions.

For any workload in the corresponding regime, the tiny grid is (32), and the grouped one-row grid is (query-head subgroups, split capacity, 1), with capacity 1 for direct. The row merge grid is (16). The packed grids are (1, packed slots, 8) for decode and (8, B) for merge. Use the regime's CTA size when applying these predicates across the card.

| Representative | First kernel | Merge |
|---|---|---|
| wl3 | `_small` (32) × 32, 0 B | — |
| wl11 | `_decode` (16) × 128, 8,704 B | — |
| wl1 | `_decode` (16) × 128, 22,528 B | — |
| wl0 | `_decode` (16) × 128, 40,960 B | — |
| wl5 | `_decode` (16, 8) × 128, 38,912 B | `_merge` (16) × 64, 8 B |
| wl6 | `_decode` (8, 12) × 128, 38,912 B | `_merge` (16) × 64, 8 B |
| wl16 | `_chunked` (1, 57, 8) × 128, 22,528 B | `_chunked_merge` (8, 16) × 64, 1,024 B |
| wl20 | `_chunked` (1, 117, 8) × 64, 21,504 B | `_chunked_merge` (8, 16) × 64, 1,024 B |
| wl24 | `_chunked` (1, 97, 8) × 128, 38,912 B | `_chunked_merge` (8, 16) × 64, 1,024 B |
| wl32 | `_chunked` (1, 262, 8) × 128, 38,912 B | `_chunked_merge` (8, 64) × 64, 1,024 B |

- [ESTIMATE, source and card axes] Each partial occupies 516 bytes before allocation overhead. Largest packed scratch is 4,854,528 bytes. Largest combined input K/V allocation is 333,373,440 bytes. The fixed one-row capacities are below the B200 SM cap. Packed grids enumerate ordinary work items.
- [MEASURED, jobs 1795797302 and 1795799005] The seed and checkpoint each profile one `_decode` group on wl0, with 16 CTAs × 128 threads, 40,960 dynamic shared bytes, and zero local load/store sectors or shared bank conflicts. Seed `stall_long_sb` median is 3.40, with range 2.90–3.77. The checkpoint median is 3.645, with range 3.03–3.94. These are the medians and ranges of the raw GB300 NCU ratios on wl0.

**Static issue readout** [MEASURED, D0.1 replay cubins and corresponding offline SM100 cubins, `nvdisasm` source locations and liveness in `/tmp/rsi-fb-013-d01.c3isJQlO/readout.log`]. The streaming prologue commits K then V before loop entry. The loop-entry `DEPBAR.LE SB0, 0x0` observes the prologue's groups or the groups committed on the preceding trip. The exit drain uses the same observed wait depth. These are compiled observations. The acceptance predicate checks the copy-to-consumer dependency.

| Streamed decode | Next-page index relative to final current value MMA | First next K / V copy relative to that MMA |
|---|---|---|
| wl5 | Before | Before / before |
| wl6, wl20 | Before | After / after |
| wl24, wl32 | Before | Before / after |

**Grouped live-set bounds** [MEASURED, same disassembly and liveness]. Each entry is the larger observed SM103 or offline SM100 peak, in live general-purpose 32-bit words per thread. [ESTIMATE] Use it as a conservative non-accumulator cap because the measurement includes accumulators. Cut at the first and last score MMA, the first and last value MMA, and the streaming backedge. Bill refill from the first next-tile page load through that backedge, with overlap included in both segment accounts. The final window starts after the backedge or last unlooped value MMA.

| Decode specialization | Gather | Score | Normalize and pack | Value | Refill | Finalize |
|---|---:|---:|---:|---:|---:|---:|
| wl11 direct | 69 | 69 | 59 | 59 | — | 39 |
| wl1 direct | 114 | 104 | 90 | 92 | — | 40 |
| wl0 direct | 198 | 152 | 108 | 112 | — | 41 |
| wl5 row split | 62 | 66 | 70 | 74 | 74 | 38 |
| wl6 row split | 64 | 68 | 68 | 74 | 74 | 39 |
| wl16 packed single-tile | 78 | 64 | 66 | 67 | — | 41 |
| wl20 packed streaming | 91 | 95 | 99 | 101 | 101 | 53 |
| wl24 packed streaming | 64 | 68 | 72 | 76 | 76 | 37 |
| wl32 packed streaming | 64 | 68 | 72 | 77 | 77 | 38 |

**Tiny and merge live-set bounds** [MEASURED, same liveness, `aux.py` readout]. Units and conservative cap convention are the same. Tiny cuts are first score multiply, first weight exponential, first weighted-value multiply, and first DPS store. Merge cuts are first LSE load, first weight exponential, and the packed-loop exit or first DPS store.

| Variant | Segment order | Peak bounds (words per thread) |
|---|---|---|
| wl3 tiny | Gather, score, weights, weighted value, stores | 24, 23, 18, 28, 8 |
| wl5 one-row merge | Address, LSE and weight setup, weighted reduction, epilogue | 6, 12, 30, 8 |
| wl6 one-row merge | Address, LSE and weight setup, weighted reduction, epilogue | 11, 13, 45, 8 |
| Packed merges | Address, LSE and weight setup, weighted reduction, epilogue | 35, 157, 180, 21 |

- **Official comparison** [MEASURED, `prior/B200_CAMPAIGN.json`] Public leader SOL is 0.979799. Submission 106695 timed 41 of 48 workloads with reported partial SOL 0.755977. Its seven runtime errors map to wl16, wl23, wl27, wl30, wl35, wl38, and wl39 in the frozen card. Job 1795797471's local memcheck passed on wl30 [MEASURED]. The local replay and SM100 compilation establish branch execution and lowering, respectively. The exact checkpoint's official coverage, SOL, and B200 reference topology comparisons remain unverified.
