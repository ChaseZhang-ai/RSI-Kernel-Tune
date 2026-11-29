# Paged grouped-query decode milestone

## 0. Problem statement and target

- **Operator** — Grouped-query decode over paged BF16 K/V. The destination-passing entry writes attention output and base-two log-sum-exp.
- **Reference and judge** — The frozen card in `eval/leaderboard/problem.json` defines the FP32 reference, exact workloads, tolerances and B200 SOL timing anchors. Use the existing card runner, with the call boundary in `window.toml`.
- **Target** — The configured device target is the rounded geometric mean of the card's B200 SOL normalizers [ESTIMATE, Worked Example]. Complete-workload official B200 SOL governs promotion.
- **Hardware** — Target B200 SM100/SM100a. Use locked GB300 SM103 for local execution and an offline SM100 compile for the export check. The resource ceilings and SM-count policy in `prior/HARDWARE.md` apply to both.

target_window: device
target_ms: 0.0011229168

## 1. Problem contract (Math Spec)

`run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` writes both supplied destinations.

| Tensor | Logical layout | Dtype |
|---|---|---|
| `q`, `output` | sequence × query head × feature | BF16 |
| `k_cache`, `v_cache` | page × page offset × KV head × feature | BF16 |
| `kv_indptr`, `kv_indices` | sequence boundaries and logical token-to-page map | INT32 |
| `sm_scale` | scalar | FP32 |
| `lse` | sequence × query head | FP32 |

Each sequence owns its half-open pointer interval. Each query head sees the K/V head for its group. For a nonempty interval, let `s_t` be the scaled query-key dot product at logical token `t` and `m` its maximum. The output is the average of gathered values with weights `exp(s_t − m)`. LSE is `(m + ln(sum_t exp(s_t − m))) / ln(2)`. Repeated page IDs contribute once per logical occurrence. An empty interval has zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

| Phase | Order | Delivery |
|---|---|---|
| M0 | D0.1 → D0.2 → M0-gate | Runnable stream-ordered foundation, followed by same-tree topology evidence and gate ruling. |

- **B200 scoring reference** [MEASURED, `arch_baseline.json`] B200 `T_b` is banked in the `cupti_kernel_span` device window. The reference file supplies timing. **B200 reference topology reconciliation is pending** for launch, consumption paths and access atoms, wait targets, segment liveness, and counters. Reconcile when a matched B200 reference profile and compiled readout are available. A changed path, order, or bound in that evidence reopens the reconciliation for meta adjudication.
- **Run-local evidence** [MEASURED, jobs 1795804426 and 1795804762, topology replay in Worked Example] The correctness-qualified D0.1 checkpoint is `7cb3df85bda549a4e76a350bc33bf4332db927c6`. Compare local mechanism readings with the same-run seed profile from job 1795803949 on its representative workload.

## 3. Decision details

### D0.1 Stream-ordered packed decode handoff

- **Action** — Use ordinary CUDA stream ordering for the packed decode and merge launches.
- **Purpose** — Complete the producer's writes to packed partial slots before their consuming merge reads.
- **Trigger condition** — The supplied packed path uses programmatic dependent launch and the prior official export has packed-route runtime errors. The grader's root cause is open.
- **Cost** — The merge starts after producer completion. It consumes global partials and adds a kernel launch.
- **Depends on** — None.
- [VERIFY: correctness] The existing D0.1 KEEP and the full-card gate reading establish local correctness on the checkpoint described in §2.

### D0.2 Certify the D0.1 topology

- **Action** — Record and verify the existing D0.1 launch ownership, consumption paths, and paired issue and live-set contracts on the same checkpoint.
- **Purpose** — Make stage ownership, operand transport, copy readiness and register pressure independently checkable at the M0 gate.
- **Trigger condition** — The D0.1 tree has a correctness reading and its M0 topology evidence needs a ruling. Exercise every populated dispatch regime on real card inputs.
- **Cost** — Grouped contractions use CTA shared tiles and exchanges plus live FP32 row state. Streaming overlaps part of the next gather with the current value contraction. Split routes pay FP32 global partial traffic and a merge launch. Worked Example bills shared storage and the register limits by route.
- **Depends on** — ⇐ D0.1
- [VERIFY: correctness] Attach the same-tree launch probe verdict with its compiled transport and issue/liveness report. Use the report to test the predicates in the gate. Keep compiled resource observations and static instruction transcription with the evidence.

**Launch ownership and intermediate handoff** [MEASURED, current checkpoint launch replay and disassembly in Worked Example].

| Route | Launch order | Ownership and handoff |
|---|---|---|
| Tiny direct | `_small` | A warp owns a query head and both destination writes. FP32 score reduction and weighted-value reduction exchange through registers and warp shuffles. |
| Grouped direct | `_decode` | A CTA owns a group of query heads for a KV head. The CTA owns both destination writes. |
| One-row split | `_decode` → `_merge` | Each decode CTA owns a head group and a disjoint row-relative token interval. The merge owns final heads and reads their initialized split slots. |
| Packed single-tile and streaming | `_chunked` → `_chunked_merge` | Each decode CTA owns one packed slot for a KV head. It clips the slot to the sequence interval. A merge CTA owns final heads for one sequence and reads only that sequence's initialized slots. |

The two split routes keep one normalized FP32 vector plus a base-two FP32 LSE per slot and head in global scratch. Vector stores and scalar LSE stores supply vector loads and the merge's LSE loads (scalar or vector for row split, scalar for packed). Scratch lives through the merge's last read. Stream ordering covers the handoff. Empty slots have zero weight and the all-empty row follows §1. An extra materialization launch, a missing consumer, or an uninitialized slot read falsifies the applicable route.

**Intermediate consumption paths and shared access atoms** [MEASURED, current checkpoint cubins in Worked Example]. Grouped score results actually own query-head rows × token columns. The value MMA needs that same orientation as its A operand. The compiled ownership changes across the BF16 pack, with a matrix store and reload across the CTA layout, so the observed consumer uses shared memory. A pure register-view bijection is unestablished. A same-specialization lane-layout and dataflow readout showing a bijection and a direct register path would falsify this ruling. The following buffer and access pairs are per CTA. Tiny direct uses warp shuffles and has zero shared allocation in the replay. The split partials above are global exchanges consumed by reductions.

| Shared buffer and lifetime | Write atom | Consumer and read atom |
|---|---|---|
| [SOURCE: smem] Grouped score weights, BF16 pack through value A consumption | Matrix `STSM` | Value A matrix `LDSM`. The FP32 score and weight fragments are released after their last normalization and conversion uses. |
| [SOURCE: smem] Grouped Q, prologue through last score read | Vector `STS.128` after global load | Score A matrix `LDSM`. |
| [SOURCE: smem] Grouped K, per tile through score read | Single-tile global load plus `STS.128`. Streaming vector `LDGSTS`. | Score B matrix `LDSM`, with compiler shared scalar repacking on the streaming path. |
| [SOURCE: smem] Grouped V, per tile through value read | Single-tile global load plus `STS.128`. Streaming vector `LDGSTS`. | Value B transposed matrix `LDSM`, with compiler shared scalar repacking on the streaming path. |
| [SOURCE: smem] Intra-tile index redistribution and cross-warp reductions where emitted | Scalar `STS` | Vector `LDS.128` for the representative direct index exchange and scalar `LDS` for reductions. |
| [SOURCE: smem] Grouped output layout, final normalization through store | Direct matrix `STSM` or split vector `STS.128` | Direct `LDS.128` or split `LDS.64` into the global store layout. |
| [SOURCE: smem] Merge reduction and output layout, consumed within each owning segment | Row split scalar `STS`. Packed scalar `STS` and vector `STS.64`. | Row split scalar `LDS`. Packed scalar `LDS` and vector `LDS.64` or `LDS.128`. |

**Issue order and segmented live-set contract** [MEASURED, current checkpoint disassembly and liveness in Worked Example]. Grouped contraction operands are BF16 with FP32 accumulation. Q stays CTA-resident with register fragments at score issue. Row max, denominator and numerator carry across tiles in FP32. The warp-synchronous HMMA consumers follow data dependencies. [SYNC: none] [PHASE: none] The cooperative CTA uses compiler-managed copy readiness and layout synchronization. The split boundary uses CUDA stream completion.

| Grouped segment | Issue order and wait target | Allowed coexistence |
|---|---|---|
| Gather | [GATHER: serial] Single-tile routes issue the page-ID load before dependent K/V loads and use CTA-local staging. For a streamed row, the prologue issues the first valid tile's page IDs and commits its K and V copies. Loop-entry wait targets that prologue tile on the first trip and the preceding trip's committed replacement tile on later trips. The scoreboard wait precedes operand reads. | CTA-resident Q, current IDs, masks and addresses, operand staging, and carried row state. |
| Score | Ready Q/K fragments feed the score chain. Independent masking may interleave with score MMA issue. | Q/K operand fragments, scores, staged V, carried row state. Release K after the last score use. |
| Normalize and pack | Completed scores feed max and sum before the value MMA consumes the packed weights. | Score and weight fragments, row scalars and correction, carried numerator, staged V. End each upstream FP32 live range after its final reduction or conversion use. |
| Value | Packed weights and V feed the value chain with the corrected numerator. | Packed weights, V fragments, running FP32 numerator and row statistics, and Q for a later tile. |
| Refill | [GATHER: prefetched] Streaming issue order places the next tile's page-ID load before the final current value MMA. K/V copy placement varies by specialization as listed in Worked Example. Their commits occur before the backedge and the next trip waits on those groups. Single-tile routes reach finalization without async refill. | Current value tail, running row state, next IDs, masks and addresses, and next operand staging. End each current fragment's live range at its final use. |
| Finalize | Drain any outstanding streaming copy groups at exit. Store the normalized result or partial and its LSE after the last value contribution. | Final row state, output conversion and store addresses. End the FP32 result live range at its final conversion or store use. |

| Other route | Paired issue and allowed coexistence |
|---|---|
| Tiny direct | Gather keeps page IDs, addresses and Q/K. An early V load can coexist with score products and warp reduction. Weight setup keeps scores and row scalars through the FP32 max, exponentiation and sum. Weighted-value reduction keeps only weights, V and its partial result. Stores keep the final output, LSE and addresses. |
| One-row and packed merge | Address setup keeps slot bounds and addresses. LSE loads precede dependent weight setup. Partial-vector load work may interleave with that setup. Weighted reduction may keep LSE, weights, correction, partial vectors and FP32 numerator and denominator. Packed merge carries only the running FP32 row state into the next slot tile. Finalization keeps the final row state and destination conversion and address temporaries. |

- **Spill yield order** — End obsolete score and wide weight live ranges at their last uses. If pressure persists, shorten page, address, and layout-packing lifetimes within the same issue order. A persistent spill or breached segment cap falsifies the local contract. Send the route and segment to meta for an M0 ruling.
- **Local falsification** — The topology probe fails a replayed route if its ownership or access path differs, if a streaming wait first issues the tile it consumes, if the early page load moves past the final current value MMA, or if any segment exceeds its bound. The contract covers the replayed specializations. A new specialization needs its own paired readout.

### M0-gate

- [ ] **Entry prerequisite** [VERIFY: correctness] — Require same-tree whole-machine smoke. Every populated dispatch route must lower and complete its real launches. Use the D0.2 replay for the checkpoint in §2.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Both destinations must pass the unchanged full card, including split handoff, shape, dtype, and nonfinite checks.
- [ ] **Launch conformance** [VERIFY: ncu-direct] — Check the representative launch count, grid, block and shared-memory footprint against Worked Example. Use the CUPTI replay for the other dispatch regimes and apply the B200 resource limits to every variant.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Require a probe verdict backed by the same-tree operand and schedule readout for the staged weight round trip, the previous-trip wait target and early next-tile page load on streaming routes, and the paired segment bounds with zero observed spill. The same-tree launch replay and static readout supply the local reference. A timing pass with missing path or readiness evidence leaves this line open.
- [ ] **Direct gather health** [VERIFY: ncu-direct] — Use `stall_long_sb ≤ 1.25 ×` the same-run direct seed median [ESTIMATE, anchor in Worked Example]. This catches added index-to-operand stalls while allowing the seed's measured spread. When unavailable use the load-to-consumer probe verdict. Treat barrier stall as attribution evidence.
- [ ] **Streaming mechanism-verification line** [VERIFY: ncu-direct] — On the scoped packed-streaming case in Worked Example, require `tensor_pct ≥ 9.0%` for the producer [ESTIMATE, rounded below the matching D0.1 profile's observed range]. This catches a collapse in tensor activity while allowing the local spread. Read the producer in the scoped NCU job. If that counter cannot be collected, require the same-case issue and wait-target probe verdict.
- [ ] **Performance record** — Record the complete card device geomean alongside the B200 timing anchor. M0 acceptance uses correctness, launch and mechanism evidence. The configured device target governs the stop.

| Per-line ruling | Required evidence or action |
|---|---|
| PASS | Record the measured predicate, variant and evidence identifier. |
| N/A | Record evidence of structural inapplicability for the line, such as async refill on a single-tile route. |
| DEFERRED | Require measured reachability, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsification test. Resolve local topology and correctness at M0. B200 reference reconciliation is tracked separately in §2. |
| INFEASIBLE | Give the per-metric comparison and the supported optimistic lower bound required by §6. Route the case to meta. |

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] Official seed submission 106695 missed packed-route workloads with runtime errors and empty grader detail. Local seed memcheck on wl30 passed [MEASURED, job 1795804236]. The equivalent launch path on D0.1 completed for every affected workload in the local replay. The official cause and the checkpoint's official coverage remain pending.

## 5. Global correctness / performance gate

- **Correctness** — Preserve both destination contracts and all card tolerances, workload checks and integrity checks.
- **Performance** — Keep the exact workload group, warmup and timing protocol, cache conditioning, clocks and device window. Use the full-group geometric mean for the local stop and the exact artifact's complete official B200 SOL for ranking.
- **Health** — Attribute launch misses to ownership, dispatch or handoff. For elevated gather or barrier stalls, inspect the copy issue point, consuming tile, and independent instructions in the interval. Attribute spill to the paired live-set segment. Compute residency from the tightest effective shared-memory, register, thread, warp and CTA limit. Apply `prior/HARDWARE.md` to the SM100 export and to locally scaled split counts and workspaces.

## 6. Rules

- Deliver in dependency order. Before first green, compile and probe each build slice and record it as NEUTRAL. Run whole-machine smoke before the separate closing gate. Freeze the signature and topology at M0 acceptance. Stage count and wait depth are starting settings for future priced decisions.
- After green, measure changed trees and reuse an existing reading only on its exact tree. Mount each new launch-sensitive mechanism with its own smoke. If the same coupled bundle FAILs twice in a row, unbundle and use a conservative form only if needed, with a placeholder and restoration record. Declare a step package when restoring coupled members over several commits.
- Mark observations [MEASURED] with their source and mark computations and expected bounds [ESTIMATE]. Keep the workload, target, clock and timing window with each reading.
- Read the checked-in starting implementation with its provenance and consult the run's Triton SM100 KB for hardware interfaces. Import prior code only under a permitting licence. Keep kernel bodies out of the milestone and online code out of the milestone, probes and KB.
- A relaxed perf line must state what it catches and what it lets through. A miss follows the four-state ruling. An independent regression goes back to the responsible decision. Companion-group performance is judged at its closing gate. Correctness and structural coverage are binary.
- INFEASIBLE requires a meta reachability diagnosis and an optimistic lower bound above 1.20 × target [ESTIMATE, policy threshold]. A reference meeting the line within the same envelope rules out that conclusion.

## Worked Example

- **Card** [ESTIMATE, frozen definition] The 48 workloads use 32 query heads, 8 KV heads, 128 features and one token per page. The workload batches are 1 for wl0–wl15, 16 for wl16–wl31, and 64 for wl32–wl47.
- **Timing anchors** [MEASURED, `arch_baseline.json`, job 1795804426] B200 scoring `T_b` is 0.11801623728505178 ms. The local D0.1 checkpoint passed all 48 cases at a 0.0163 ms device-span geomean. [ESTIMATE, card SOL normalizers] The geometric-mean `T_SOL` is 0.0011229167624029928 ms, about 0.9515% of B200 `T_b`.
- **Reproduction evidence** [MEASURED, locked GB300 replay, 2026-11-27 18:45 UTC] `/tmp/rsi-fb-013-181539-topology.vXkL0J/replay.log`, `launches.json`, `readout.log` and `aux.log` cover D0.1 source SHA-256 `221382a76aaefdefe92f742adeb05691f28dccd25fb1a0025af94780b65a29e0`. The replay synchronized all 48 real inputs and matched the 10 launch pairs or single-launch configurations to CUPTI activities. It captured 15 specializations with zero runtime-compiled spills and zero TMEM. The corresponding offline SM100 and local SM103 disassemblies show zero local load/store instructions. SM100 device execution and official B200 reference reconciliation remain pending.
- **Resource limits** [ESTIMATE, `prior/HARDWARE.md` and launch metadata] Clamp `FK_TARGET_SMS` to the queried count when present, with 148 as the B200 scheduling limit. Apply 48 KiB static/default and 227 KiB opt-in per CTA, 228 KiB shared per SM, 65,536 registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. The replay uses one-CTA clusters and no TMEM against the 512-column ceiling. Charge partial scratch at 516 bytes per slot-head before allocation overhead against the 180,000,000,000-byte total HBM budget. Largest packed scratch is 4,854,528 bytes. The representative grouped direct launch is register-limited to at most two CTAs per B200 SM. The packed grid enumerates slots and heads.

**Dispatch and starting settings** [ESTIMATE, D0.1 entry and frozen card, corroborated by the launch replay]. `B` is batch size and `I` is the index-list length. The batched unsplit branch is unpopulated on this card. The split cap is clamped by the effective SM count divided by the number of head groups. Packed CTAs enumerate `floor(I / chunk) + B` slots across the KV heads.

| Card regime | Query heads per decode CTA | Tokens per tile / chunk | Decode warps / starting stages |
|---|---:|---|---|
| B = 1, I ≤ 4 | 1 | Power of two covering I / direct | 1 / compiler default |
| B = 1, 4 < I ≤ 128 | 2 | Power of two covering I, minimum 16 / direct | 4 / 1 |
| B = 1, 128 < I ≤ 512 | 2 | 64 / row split, minimum chunk parameter 64, cap 8 | 4 / 2 |
| B = 1, I > 512 | 4 | 64 / row split, minimum chunk parameter 32, cap 12 | 4 / 2 |
| B = 16, I ≤ 281B | 4 | 64 / 64 packed | 4 / 1 |
| B = 16, 281B < I ≤ 1024B | 4 | 32 / 128 packed | 2 / 2 |
| B = 16, I > 1024B, or B = 64 | 4 | 64 / 256 packed | 4 / 2 |

**Launch predicates** [MEASURED, topology replay]. Cells give grid × threads per CTA, then dynamic shared bytes per CTA. Single-dimensional grids omit trailing unit dimensions.

| Case | Decode | Merge |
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

- **Representative NCU** [MEASURED, jobs 1795803949 and 1795804762] The seed and D0.1 on wl0 each profile one `_decode` kernel with 16 CTAs × 128 threads, 40,960 dynamic shared bytes and zero static shared bytes, local load/store sectors and shared bank conflicts. The D0.1 allocation of 206 registers per thread is an observation. Seed `stall_long_sb` median is 3.65 with range 3.19–3.97. D0.1 median is 3.63 with range 3.19–3.76.
- **Packed-streaming NCU** [MEASURED, scoped locked GB300 profile, 2026-11-27 18:46 UTC, `/tmp/rsi-fb-013-181539-topology.vXkL0J/wl24-ncu.log`] The D0.1 wl24 `_chunked` producer has median `tensor_pct` 10.44% across eight launches, with range 9.32–10.51% and zero local load/store sectors for both kernels. The producer runs before its merge on the same CUDA stream. Use the producer's activity for the streaming floor.

**Static issue and wait observations** [MEASURED, topology replay cubins]. Streaming primes one tile in the prologue, with K and V committed separately in that order. The loop head and exit drain use `DEPBAR.LE SB0, 0x0` in these cubins. The depth immediate is observed. The relevant consumer relation is which committed tile the wait covers.

| Streamed case | First next page load vs. final current value HMMA | First next K / V copy vs. that HMMA |
|---|---|---|
| wl5 | Before | Before / before |
| wl6, wl20 | Before | After / after |
| wl24, wl32 | Before | Before / after |

**Grouped segment budgets** [MEASURED, `readout.log`]. Values are the larger SM103 or offline SM100 static GPR live peaks, in 32-bit words per thread. [ESTIMATE] Use each total-live peak as a conservative cap for that segment's non-accumulator subset. Segment cuts are the first and last score MMA, first and last value MMA, and streaming backedge. Charge refill from the first next page load through the backedge, including its overlap with value. Start finalization after the streaming backedge or after the last value MMA on a single-tile route.

| Case | Gather | Score | Normalize and pack | Value | Refill | Finalize |
|---|---:|---:|---:|---:|---:|---:|
| wl11 direct | 69 | 69 | 59 | 59 | — | 47 |
| wl1 direct | 114 | 104 | 90 | 92 | — | 52 |
| wl0 direct | 198 | 152 | 108 | 112 | — | 70 |
| wl5 row split | 62 | 66 | 70 | 74 | 74 | 38 |
| wl6 row split | 64 | 68 | 68 | 74 | 74 | 39 |
| wl16 packed single-tile | 78 | 64 | 66 | 67 | — | 41 |
| wl20 packed streaming | 91 | 95 | 99 | 101 | 101 | 53 |
| wl24 packed streaming | 64 | 68 | 72 | 76 | 76 | 37 |
| wl32 packed streaming | 64 | 68 | 72 | 77 | 77 | 38 |

**Tiny and merge segment budgets** [MEASURED, `aux.log`]. Use the same units and cap convention. Tiny cuts are the first score multiply, weight exponential, weighted-value multiply and destination store. Merge cuts are the first LSE load, first weight exponential and the packed loop exit or first destination store.

| Case | Segment order | Caps, words per thread |
|---|---|---|
| wl3 tiny | Gather, score, weights, weighted value, stores | 24, 23, 18, 28, 8 |
| wl5 row merge | Address, LSE and weight setup, weighted reduction, epilogue | 6, 12, 30, 8 |
| wl6 row merge | Address, LSE and weight setup, weighted reduction, epilogue | 11, 13, 45, 8 |
| Packed merges | Address, LSE and weight setup, weighted reduction, epilogue | 35, 157, 180, 21 |

- **Official context** [MEASURED, `prior/B200_CAMPAIGN.json`] The public leader is 0.979799 SOL. Submission 106695 reported 0.755977 partial SOL with 41 of 48 timed. Its runtime errors map to wl16, wl23, wl27, wl30, wl35, wl38 and wl39. The campaign snapshot lists 107414 as queued on a different source. Full B200 SOL is pending for this checkpoint.
