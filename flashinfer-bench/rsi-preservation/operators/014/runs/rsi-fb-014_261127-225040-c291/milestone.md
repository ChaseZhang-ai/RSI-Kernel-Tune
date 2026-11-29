# Paged causal grouped-query prefill milestone

## 0. Problem statement and target

- Compute batched causal grouped-query attention prefill from indexed BF16 KV pages. The frozen destination-passing card in `eval/leaderboard/problem.json` supplies the workload shapes and the eager FP32 correctness reference.
- `eval/bench.py` runs the frozen judge and the device-window benchmark. `eval/ncu_run.py` collects the workload-scoped launch and counter evidence. `arch_baseline.json` supplies the board's device-window T_b timing denominator [MEASURED]. D0.1 supplies the executable architecture comparison.
- Target B200 SM100/SM100a and use GB300 SM103 for local correctness, compilation and diagnosis. Apply the resource ceilings in `prior/HARDWARE.md` on both. The official full-workload B200 SOL is the ranking criterion. The local driver uses the active task's existing device-stop threshold [ESTIMATE, `task/task.toml` and the governor policy row]. The Worked Example gives its relationship to T_b.

target_ms: 0.0000687179
target_window: device

## 1. Problem contract (Math Spec)

| Argument | Logical layout | Dtype |
|---|---|---|
| `q`, `output` | Packed query token × query head × channel | BF16 |
| `k_cache`, `v_cache` | Physical page × token in page × KV head × channel | BF16 |
| `qo_indptr`, `kv_indptr` | Request offsets into packed queries and logical KV pages | int32 |
| `kv_indices` | Logical KV page slot → physical KV page | int32 |
| `sm_scale` | Scalar | FP32 |
| `lse` | Packed query token × query head | FP32 |

- `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes both supplied destinations.
- For a request with Q queries and K KV tokens, query ordinal i sees a prefix of length max(0, min(K, i + 1 + K − Q)). Use the request's page table to resolve the prefix. Query head h reads KV head floor(h / (Hq / Hkv)).
- For visible logits sⱼ = sm_scale × dot(q, kⱼ), the output is the softmax-weighted sum of vⱼ and the LSE is log₂(Σⱼ exp(sⱼ)). An empty prefix produces zero output and negative-infinite LSE. Empty query intervals own no destination rows.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
|---|---|---|
| M0 | D0.1 → same-tree whole-machine smoke → topology and correctness acceptance | M0-gate |
| M1 | D1.1 → matched grouped-sparse replay → separate B200 trial qualification | M1-gate |

## 3. Decision details

### D0.1 Establish the per-dispatch launch and resource topology

- **Action** — Freeze the launch partition, CTA ownership, precision and resource paths per dispatch after a workload-matched topology check, with the sparse per-head FP32 repair first in the official B200 validation queue. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Resolve the representative's tensor and warp activity flags and account for the compute and empty-row partitions on the failing B200 case. Tie each predicate to the launch that actually executes it.
- **Trigger condition** — At M0 intake, when T_b carries timing alone or an official workload fails to compile, execute or produce timing activity. Select the per-head candidate by the sparse multi-request shape predicate in the Worked Example. Use the exact frozen inputs to identify the failing stage if the workload fails again.
- **Cost** — The per-head path independently gathers and reduces the visible KV prefix for each query head, increasing CTA count and reducing KV reuse across grouped heads. It uses less shared memory on the matched case and introduces measurable local-memory traffic. The budget is acceptable only within the B200 resource envelope. Official full coverage and SOL establish whether the coverage repair is worth promoting. See the matched captures and cost in the Worked Example.
- **Depends on** — None.

**Reference and rulings**

- Use the staged source matching the strongest incomplete official submission as the executable reference for the inherited dispatches. Use the receipt's hashed per-head candidate and its own matched launch/cubin as the proposed replacement for the failing specialization. [MEASURED, Worked Example] T_b supplies the time denominator and its archive has empty NCU and kernel fields. Match captures on workload UUID, exact card assets and launch ordinal. Record source and binary identity, compiler, device, grid, block, shared memory, TMEM, rounded register reservation and local sectors. Inspect compiled SASS as report evidence and use a launch or driver GPU probe verdict for topology acceptance.
- The two severe flags belong to the single-query launch. [MEASURED, Worked Example] Its compiled FP32 reductions explain zero tensor activity. Its grid assigns one CTA per query head, which bounds exposed warp slots to (query heads × warps per CTA) / (B200 SMs × resident warps per SM) [ESTIMATE]. The dense workload exercises TMEM-backed BF16 MMA and must be assessed on its own launch. Recheck the workload, launch count and CTA ownership if either representative predicate is falsified. A tensor floor is N/A on the FP32 reduction paths.
- [SYNC: none] [PHASE: none] Each path uses cooperative CTAs without separate producer and consumer warpgroups. The dense MMA completion barriers are CTA-local waits for the issuing chain. Sparse staging uses CTA-local asynchronous copy groups. These exchanges are internal to the launch. The cross-kernel intermediate ledger is empty.
- [GATHER: serial] Tiny, single-query, per-head sparse and direct dense feed each payload tile from its resolved page IDs. The page-ID dependency is on that tile's critical path. Independent lanes fetch the tile in parallel and independent CTAs can cover the latency where the grid permits. [GATHER: prefetched] The grouped sparse tiled branch issues batched indices for the next key tile before the loop-head wait on outstanding copies. The prologue resolves the first index tile, issues its K/V copies and issues the next index tile before the first loop wait. At each loop head the wait covers current K/V and lookahead indices issued before it. The lookahead indices are read before the next K/V fill, followed by the subsequent index issue. Verify this issue order with the matched compiled report and a driver probe verdict. [MEASURED, SM100 compile audit in Worked Example]

**CTA and intermediate consumption ledger** [MEASURED, launch captures and SM100 compile audit in Worked Example. Lifetimes refer to the selected lowering.]

| Path | Ownership and resident state | Consuming edge and exchange atoms |
|---|---|---|
| Tiny single request and single query | One launch. Each active CTA owns a query row/head. Tiny dispatch assigns empty-row stores to disjoint CTAs. Query and scalar statistics are CTA-local in FP32. | No MMA-to-MMA consumer. Use compiler-managed CTA-local reduction/layout scratch only where consumed. Single query uses scalar `STS` → `LDS` exchanges and writes both destinations directly. |
| Grouped sparse | One launch. Compute CTAs map a KV ordinal to its aligned query row and own one KV-head group. A separate CTA range clears rows with empty visibility. Short prefixes use FP32 reductions. Tiled prefixes keep queries and FP32 row statistics and accumulators with the CTA. | [SOURCE: smem] The tiled value MMA consumes BF16 weights in query-head × key orientation after a layout exchange from the FP32 score-accumulator layout. CTA-owned weight scratch lives from conversion through value A-fragment load, using `STSM` → `LDSM`. Q staging is produced once and read by score MMA fragments through `LDSM`. Page-index and K/V stage buffers use `LDGSTS` writes, scalar `LDS` for indices and `LDSM` for K/V fragments. Layout scratch serves the epilogue stores. Falsifier is a lowered operand taking a different route or any scratch without a consumer. |
| Per-head sparse candidate | One launch with the same compute/clear partition. A compute CTA owns one ordinal/head slot and writes only for a valid visible row. Empty-prefix CTAs own the remaining writes. Q, online max, sum and weighted output state stay CTA-local in FP32. Indexed K/V stream through a key tile using widened address arithmetic. | No MMA-to-MMA consumer. CTA-owned scalar `STS` → `LDS` scratch serves cross-warp reductions or layout conversion and dies at its consuming read. A packed KV buffer, missing empty-prefix writer or a second launch falsifies the contract. |
| Direct dense | One query-tile/KV-head-group launch. Keep Q with the CTA and stream indexed K/V. Score and value MMA accumulate in FP32. Q/K/V payloads are BF16 and weights narrow at the value contraction. | [SOURCE: smem] The CTA owns Q for the loop and current K/V through their consuming MMA. These buffers use vector `STS.128` and descriptor reads. Completion state lives through each MMA wait. The value A operand uses **TMEM**. Score TMEM is read into registers for FP32 normalization, then BF16 weights land through `STTM` and feed the value MMA from TMEM in query-head-row × key orientation. Its B operand reads the shared V descriptor. Output-accumulator TMEM lives through the final normalization and store. A global packed buffer or a shared weight exchange falsifies this lowering. |

**Schedule and segmented live set** [MEASURED, SM100 compile audit in Worked Example. Budget rules are [ESTIMATE] from the B200 ceilings.]

| Path | Issue and consumption relation | Peak live state to account for |
|---|---|---|
| FP32 reductions | Resolve page IDs → gather visible payloads → reduce scores → weight and reduce V → store. The single-query path consumes its prefix together. The per-head sparse path carries its running state across key tiles. | Q, current K/V and reduction scratch coexist with scores, weights and the running output update. Release current operands and reduction scratch at their last consumer. Account for compiler spill separately. |
| Grouped sparse tiled | Current Q/K score contraction → mask and normalize → BF16 exchange → value contraction. The prefetched index batch described above decouples index supply from the next payload fill. Both contraction operands are consumed after the current payload wait. | Persistent Q, current K/V and the next index batch coexist with running FP32 max, sum and output accumulator. BF16 weight exchange replaces the upstream score/weight live set before the value contraction. Record the rounded non-accumulator allocation in the issuing specialization. |
| Dense | Gather → score MMA → wait for this tile's score → normalize and narrow → value MMA with the rescaled accumulator → wait for this tile's value before reusing operand storage. The initial Q and accumulator allocations precede the first tile. | Q plus current K/V shared staging, TMEM score/weight and accumulator allocations, and register-resident statistics/correction and conversion temporaries. Retire FP32 weight temporaries at conversion. Record the peak allocated TMEM columns including reuse and padding and the rounded non-accumulator register reservation. |

- Use the stage counts in the Worked Example as starting values. Resource accounting includes physical allocation rounding and every concurrently resident CTA. Apply the strictest effective register, shared, TMEM, warp, thread and CTA limits. Use the queried SM count clamped by `FK_TARGET_SMS` for any persistent grid, split or per-SM workspace. If a budget is exceeded, check lifetimes and extra staging against the consumer ledger before repeating the build.

### M0-gate

- [ ] **Whole-machine smoke prerequisite** — Cite a passing same-tree GPU smoke for all frozen workloads, with every launch lowered, observed and synchronized on the real inputs. Check the failing UUID first. Keep any compile, launch, synchronization or timing-activity failure tied to its workload and first failing stage.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Each nonempty card call has one launch and the grid/block and ownership of its dispatch. For the sparse per-head replacement, certify the increased compute CTA partition and the unchanged empty-row tile partition with the matched launch trace and driver probe. Any extra or missing launch, overlapping owner or mismatched geometry leaves the row open. The Worked Example contains the reference and replacement measurements.
- [ ] **Feed mechanism** [VERIFY: ncu-direct] — Check `stall_long_sb` ≤ matched architecture reading × 1.25 [ESTIMATE, POLICY §9] using the same workload, device and launch path. For the new path use its qualified capture from the Worked Example. Recheck the page dependency and issue-order probe if the band misses. A B200 counter comparison requires a workload-matched B200 capture. The B300 band applies to local diagnostics.
- [ ] **Precision and workspace conformance** [VERIFY: correctness] [VERIFY: ncu-direct] — Both destinations pass the frozen judge. Verify the compiled SM100 scalar versus BF16 MMA split, the SM100 resource bounds and the absence of a cross-kernel temporary with the matched binary and launch probe. Record local sectors and explain any additional spill against the matched specialization. If the dense tensor footprint disappears, verify the actual MMA operands and waits with the compiled report and a driver probe.
- [ ] **Official B200 coverage** [VERIFY: correctness] — Read the pending per-head receipt in the Worked Example first. Require the formerly failing UUID to produce a valid official result and the full group to pass and time before promotion. If it still fails, reproduce the exact shapes, pointer contents, dtype, strides and alignment and isolate the first failing stage. The runtime-error status alone leaves the cause open. Compare a complete result to the public leader.

### D1.1 Isolate grouped-sparse supply depth on the official failure

- **Action** — On a separate candidate based on the staged official seed, vary only the grouped-sparse launch's `num_stages` using the control and candidate values in the Worked Example. Replay the named frozen input with its full compute and clear grid, holding the tile, consumer granularity, warp count, CTA ownership, precision and ABI fixed.
- **Purpose** — Test whether the runtime failure in the strongest incomplete B200 submission is sensitive to supply depth while retaining the grouped-head KV reuse. Qualify a distinct trial alongside the per-head repair.
- **Trigger condition** — Begin after local M0 acceptance when the staged grouped-sparse seed has an official runtime error and the exact specialization lacks a full-grid memcheck. Use the completed submission and failing UUID in the Worked Example while the per-head receipt is pending.
- **Cost** — Shallower staging may reduce live shared storage and weaken lookahead [ESTIMATE, pipeline depth tradeoff]. Check rounded register, shared and TMEM allocations and concurrent CTA residency against the B200 ceilings before testing. A common first failure rules out a stage-only repair on that reproducer. Two local passes leave the official failure unresolved.
- **Depends on** — ⇐ D0.1.

### M1-gate

- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Set both arms to the seed's launch count, block and full grouped-sparse grid in the Worked Example. Verify the observed footprint of each arm that reaches launch. Log `num_stages` at compilation and verify effective supply depth and equal supply and consumer tile granularity in the compiled artifacts. If the control fails before producing an artifact or launch trace, attach the first failure and use the archived matched seed capture for the reference footprint. Keep any lowered schedule as report evidence.
- [ ] **Exact-case replay** [VERIFY: correctness] — Load the same frozen tensors and index contents in separate processes. Record dtypes, strides and pointer alignment for both arms. Run full-grid GB300 memcheck, then check first timing activity in an uninstrumented run of the frozen harness. For each arm record the first failing phase or PASS through compilation, launch, explicit GPU synchronization and the first completed timing activity. A control failure is a diagnostic result. Qualification requires the reduced-depth arm to complete the replay.
- [ ] **Official trial qualification** [VERIFY: correctness] — Qualify the reduced-depth source as a separate trial after its exact-case replay passes, the exported source compiles and conforms for SM100 within the B200 limits, and both destinations pass the unscoped frozen card. Record its same-window geomean relative to T_b for local diagnosis. Require the failing UUID and the full group to pass and time on B200 before ranking or promotion under §5.

## 4. Known dead ends

| Evidence | Symptom | Retry condition |
|---|---|---|
| [MEASURED, official submission in Worked Example] The staged direct-gather seed has incomplete B200 coverage. | Grader reports a runtime error on the named UUID. The local seed memcheck covered a reduced launch at different starting stages. | Obtain the pending repair's official verdict. A repeat failure requires first-stage localization on the exact frozen specialization before retrying the same mechanism. |

## 5. Global correctness / performance gate

- Run the unscoped card. Apply its per-tensor tolerance, finite-value rules and integrity checks to both destinations. Use the frozen single-call device timing window and the group geomean against T_b for the driver. Rank and promote by full official B200 SOL. GB300 timings are diagnostics.
- Attribute excess shared-memory wavefronts with high bank conflicts to the exchange layout or access-family member. For excess wavefronts with clean conflicts, check scalarized access, repeated landing and unendorsed staging. Use the matching dispatch and consuming edge in either case.

## 6. Rules

- Follow the phase order. Before first green, build sub-steps record NEUTRAL with compiler and GPU probe self-checks. Mount launch-sensitive mechanisms individually and smoke each mount. If the same bundle fails twice, unbundle before retrying. Record any failure-triggered temporary form and restoration in the placeholder ledger and clear it before the gate.
- Delivery granularity is free inside a phase. Submit the gate alone or file it separately from an eligible same-tree KEEP. After green record one measured or reused reading per delivery. Revert clear regressions outside noise and declared companion groups. Bundle IDs are joined by `+` and carry the shared resource budget and knobs. The ledger attributes readings and reverts to the bundle. Freeze the destination-passing ABI and topology when M0 closes.
- Mark observations [MEASURED] with their source and predictions [ESTIMATE] with their derivation. PASS records a single evidence line. N/A requires structural inapplicability. DEFERRED requires measured same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named receiving milestone and falsifier. The final structural gate resolves all deferrals. INFEASIBLE requires metric-by-metric reference counterproof and the qualifying meta diagnosis under A.6. An applicable row awaiting evidence stays open.
- Read the staged workspace, frozen card, supplied prior inventory and certified Triton KB. Reuse staged implementations in place and import code only when its licence permits reuse. Reject copied online code, teacher-only source disclosure and edits to the frozen judge, coverage or timing protocol.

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

- **Frozen scope** [MEASURED, card manifest and `eval/leaderboard.py`] — The group is `wl0`–`wl29`, 30 workloads. Each uses 32 query heads, 4 KV heads, head dimension 128 and page size 1. The manifest supplies each fixed workload's axis tuple and UUID. The default matching fraction is ≥0.99 per tensor for |x − y| ≤ 0.01 + 0.01|y|, with matching negative infinity handled per workload.
- **Timing** [MEASURED, `arch_baseline.json` and card] — T_b device geomean 0.8024390242047663 ms. The active task's configured device stop of 0.0000687179 ms [ESTIMATE, task configuration] corresponds to T_b divided by approximately 11,677 [ESTIMATE, same-window arithmetic]. M0 has structural and correctness predicates.
- **B200 ceilings** [ESTIMATE, supplied hardware limits and `prior/HARDWARE.md`] — Plan for 148 SMs. Per CTA, 48 KiB default shared or 227 KiB with opt-in and at most 1,024 threads. Per SM, 228 KiB shared, 65,536 registers, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 CTAs and 512 TMEM columns. Portable cluster cap is 8 CTAs. Total HBM budget is 180,000,000,000 bytes including the harness and native scratch. Match the 148-SM cap locally via `FK_TARGET_SMS` when present. The dense specialization reserves 256 TMEM columns [MEASURED, SM100 compiler metadata], limiting it to at most 2 CTAs/SM before rounding and the other resource limits [ESTIMATE]. For two dense CTAs, enforce a ≤32,768 rounded register reservation per CTA [ESTIMATE, SM register budget]. The observed precision paths use FP32 reductions or BF16 MMA with FP32 accumulation.
- **Official priority** [MEASURED, `prior/B200_CAMPAIGN.json` and live official receipts] — Submission **107612** scored **0.934669**, timing **29/30**. Its `wl22` UUID `80999dca-1e0e-419d-bc3e-57f1ad13515a` returned `RUNTIME_ERROR`. Its staged `kernel.py` SHA-256 is `be12ddde25ccabb249f8d2a118c24d0458d4201d071f16ba0e2029a97ec576f2`. Evaluate the per-head repair from commit `d3d751e5ed80be618874a227c28b7ac14ff88afd`, SHA-256 `3f0753018b285fcf5d80274b8c7124fee993598323e3a1bfa5f5e617bda7e7fb`. Official receipt **107732** was running at the supplied snapshot. The public leader is **0.995919** and a full campaign score is pending.
- **Exact failing case** [MEASURED, card and its safetensors] — `wl22` has 8 requests, 10,143 query rows, 37 KV indices, 553,157 physical pages, and 36 visible query rows. KV IDs range from 6,820 to 553,156. The compact BF16 query stride is (4,096, 128, 1) and the paged KV stride is (512, 512, 128, 1) in elements [ESTIMATE, contiguous card shapes]. Check runtime alignment from the card allocator for diagnosis. Job 1795820108 passed a reduced seed memcheck. Job 1795821044 passed the full local repair group, including this workload.
- **Grouped-sparse depth control for D1.1** [MEASURED, diagnosis, staged seed and matched launch capture] — Reproduce submission **107612** on `wl22` with `num_stages=3`, one launch of 1,416 CTAs at 128 threads, including 148 compute slots and 1,268 clear CTAs [ESTIMATE, seed grid calculation for the partition]. Test `num_stages=1` [ESTIMATE, coverage hypothesis] on the same launch geometry with 32-key supply and consumer tiles, four warps and eight clear rows per CTA [ESTIMATE, fixed seed dispatch parameters]. Job 1795820108 memchecked 149 CTAs at one stage [MEASURED, diagnosis]. Archived B200 submission **106083** timed this UUID at **0.017984 ms** [MEASURED, `prior/baseline-b200.json`].

**Frozen workload axes** [MEASURED, card manifest]

| Workload | Requests | Query rows | Indexed KV | Physical pages |
|---|---:|---:|---:|---:|
| `wl0` | 1 | 1 | 33 | 50 |
| `wl1` | 28 | 12,383 | 1 | 85 |
| `wl2` | 1 | 16 | 2 | 86 |
| `wl3` | 3 | 80 | 4 | 15,898 |
| `wl4` | 28 | 15,783 | 25 | 62,875 |
| `wl5` | 35 | 9,145 | 39 | 114,143 |
| `wl6` | 63 | 13,108 | 94 | 139,067 |
| `wl7` | 63 | 8,342 | 88 | 181,724 |
| `wl8` | 1 | 178 | 2 | 61,699 |
| `wl9` | 42 | 15,910 | 55 | 224,323 |
| `wl10` | 1 | 16,384 | 2 | 27,915 |
| `wl11` | 18 | 7,938 | 16,403 | 291,614 |
| `wl12` | 1 | 42 | 2 | 15,898 |
| `wl13` | 51 | 16,189 | 57 | 274,149 |
| `wl14` | 1 | 398 | 2 | 16,732 |
| `wl15` | 2 | 14 | 2 | 184,865 |
| `wl16` | 22 | 5,404 | 28 | 224,501 |
| `wl17` | 1 | 2 | 2 | 15,615 |
| `wl18` | 61 | 9,823 | 133 | 403,995 |
| `wl19` | 4 | 126 | 11 | 138,584 |
| `wl20` | 26 | 4,061 | 47 | 401,913 |
| `wl21` | 63 | 9,277 | 117 | 514,213 |
| `wl22` | 8 | 10,143 | 37 | 553,157 |
| `wl23` | 27 | 15,344 | 48 | 556,622 |
| `wl24` | 1 | 1,210 | 1 | 176,707 |
| `wl25` | 1 | 1,200 | 3 | 444,449 |
| `wl26` | 63 | 14,263 | 142 | 626,709 |
| `wl27` | 1 | 5 | 1 | 683 |
| `wl28` | 62 | 11,763 | 148 | 612,942 |
| `wl29` | 1 | 13 | 2 | 62,875 |

**Dispatch parameters** [ESTIMATE, source and card. Geometry for the named cases is confirmed below.]

| Dispatch and selection, in order | Starting tile, warps, stages | Grid ownership |
|---|---|---|
| Empty query extent | No launch | No destination rows |
| Single request with 1–4 KV indices | Empty tiles of 2 rows when Q < 512, else 4. 4 warps, 1 stage. | One CTA per visible row/head plus tiled empty rows. |
| Single query, single request, 5–64 KV indices | Power-of-two padded key extent. 4 warps, compiler default 3 stages. | One CTA per query head. |
| Sparse multi-request repair, 1–64 KV indices and Q ≥ max(512, 32 × KV indices) | 16-key tiles, 8 empty rows per CTA, 4 warps, 1 stage. | KV indices × query heads compute CTAs plus ceil(Q / 8) clear CTAs. Mask out invalid ordinal/row pairings. |
| Remaining sparse with fewer than 256 KV indices | 32-key tiles, 3 stages. Below 512 query rows use 4 clear rows and 8 warps, otherwise 8 clear rows and 4 warps. Use FP32 reductions for visible prefixes up to 2 keys. | KV ordinals × KV heads plus ceil(clear extent / clear tile). Single request clamps the ordinal count to min(Q, KV indices) and clears only the remainder. Multi-request clears by guarded query interval. |
| Direct dense | 128 query-head rows × 64 keys, 4 warps, 1 stage. | (ceil(Q / 16) + request count) × KV heads. One launch and zero packed workspace. |

**Matched architecture readings** [MEASURED, same-device GB300 NCU, one captured invocation per row with frozen card inputs; captures `/tmp/rsi-m0-d0.1.nlY2Qo/{seed,repair}-wl*.csv`. Seed and repair match the hashes above. All rows have one launch and zero static shared bytes.]

| Workload | Grid, block | Dynamic shared bytes | Tensor %, warp active % (seed → repair) | `stall_long_sb` (seed → repair) |
|---|---|---:|---|---|
| `wl0` single query | (32,), 128 | 2,048 | 0, 0.61 → 0, 0.64 | 4.89 → 5.28 |
| `wl27` tiny | (34,), 128 | 16 | 0, 0.41 → 0, 0.41 | 14.31 → 14.07 |
| `wl3` sparse short | (36,), 256 | 21,632 | 0, 0.90 → 0, 0.95 | 10.19 → 11.12 |
| `wl6` sparse grouped | (2,015,), 128 | 21,632 | 0.18, 21.58 → 0.18, 21.74 | 5.54 → 5.62 |
| `wl11` dense | (515, 4), 128 | 65,544 | 18.29, 10.57 → 17.86, 10.33 | 2.31 → 2.31 |
| `wl22` grouped → per-head | (1,416,) → (2,452,), 128 | 21,632 → 2,048 | 0.25, 23.32 → 0, 36.04 | 7.38 → 7.38 |

- **Flag and launch accounting** — The audit's original `wl0` job 1795821923 measured 0% tensor and 0.65% warp activity [MEASURED]. The 32 × 4 launched warps cover at most 1.36% of B200 warp slots [ESTIMATE, 148 × 64 slots]. On `wl22` the source grid calculation is 148 → 1,184 compute CTA slots plus 1,268 clear CTA slots in either case [ESTIMATE, dispatch formulas]. The repair's 36 visible rows account for 1,152 active head CTAs [ESTIMATE from the frozen request offsets]. Local sectors read and written went from 0 to 18,432 each [MEASURED, matched NCU], a cost to carry into the official comparison.
- **SM100 compiled evidence** [MEASURED, offline Triton 3.6.0, `/tmp/rsi-m0-d0.1.nlY2Qo/compile-{seed,repair}.log` and corresponding SM100 cubins/TTGIR] — Both hashes compiled launch specializations for all 30 card axis tuples using the card dtypes and 16-byte pointer divisibility. The repair's `wl22` cubin has scalar FP32 reductions, CTA-local reduction scratch and local stack traffic. Its seed counterpart uses a BF16 `HMMA` branch with shared weight exchange. `wl11` uses BF16 `UTCHMMA`, shared Q/K/V descriptors and TMEM value A. Those are static compilation and resource observations. Official execution and promotion depend on the B200 receipt.
