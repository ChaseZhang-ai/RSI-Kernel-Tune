# rsi-fb-015 milestone

## 0. Problem statement and target

- Operator — batched causal grouped-query attention prefill over a paged BF16 K/V cache. Use the full frozen workload group and definition in `eval/leaderboard/problem.json`.
- Timing reference — [MEASURED, `arch_baseline.json`] The official B200 SOL-ExecBench scoring baseline `T_b` is **0.5467041419545887 ms** over the full workload group in the `cupti_kernel_span` device window. The board judges both outputs and timed coverage. [MEASURED, `prior/B200_CAMPAIGN.json`] The public B200 leader is **0.996676 SOL**. The supplied campaign snapshot has no full-coverage score for our artifact.
- Hardware — Apply `prior/HARDWARE.md` to every dispatch and candidate on both devices. B200 sets the resource ceilings. GB300 supplies local correctness, launch and profiling evidence. SM100a cross-compilation supplies B200-target code and resource evidence. Official B200 runs establish timed coverage and rank candidates.
- Driver stop line — [ESTIMATE, `task/task.toml`] Preserve the configured target in the same device window.

target_ms: 0.0000641555
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing entry — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Query, cache and output are BF16. Offsets and page IDs are int32. LSE is FP32 in base two.
- The two offset arrays delimit the logical query and KV ranges of each request. Page IDs map logical positions to the physical cache, and each query head uses its group's KV head.
- For a request with Q query rows and K logical KV tokens, row i sees a prefix of length `clamp(i + K − Q + 1, 0, K)`. Its scores are scaled QK dot products. Write the softmax-weighted sum of visible values and the base-two log of the sum of exponentiated scores. An empty visible prefix gives exact zero output and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisite | Closing gate |
|---|---|---|---|
| M0 — Architecture fixed and first runnable version | D0.1 | Frozen card, ABI and source-matched topology capture | M0-gate |
| M1 — Isolated-query B200 coverage repair | D1.1 | D0.1 isolated tensor contract and M0-gate | M1-gate |

- Timing baseline — [MEASURED, `arch_baseline.json`] `T_b` supplies the device-window reference. Its kernel and NCU inventories are empty.
- Architecture reference — [MEASURED, local matched replay and SM100a disassembly] Use the Worked Example for the launch signature of the current coverage candidate, the corresponding images of the two completed official sources, and the matched GB300 NCU baselines. Compare like workloads, launch order, exported target and source. Use a scoped probe for launch and runtime metrics. Keep SASS as report evidence.

## 3. Decision details

### M0 — Architecture fixed and first runnable version

#### D0.1 — Establish the B200 resource-topology and launch contract [VERIFY: ncu-direct]

- **Action** — Bind each input regime to a source-matched launch, ownership and resource contract, including empty rows and split-partial handoff.
- **Purpose** — Isolate official runtime failures by specialization, launch, destination ownership or timed-call completion while preserving the complete paged-attention contract.
- **Trigger condition** — Start with the highest-scoring incomplete trial's isolated-query failure, then the latest completed trial's short-page and wide-empty failures in the Worked Example. Dispatch by general input properties and verify the exact failed workload UUIDs on the matched export. While the direct-row trial is pending, diagnose the unchanged wide-empty route independently by replaying its full-empty, mixed and tail stores with the original descriptors, input layouts, stream and destination sentinels. Attribute a failure to the first stage with evidence.
- **Cost** — The short reduction uses CTA-local exchange. The isolated tensor path adds CTA-local operand and probability landing. Grouped attention keeps a page-index and K/V staging slot plus CTA-local exchange. The wide empty-row branch uses a mutually exclusive output tile. Split adds an FP32 device workspace and an ordered second launch. Apply the B200 occupancy, memory and scheduling budgets below.
- **Depends on** — None.

**Dispatch and ownership** [MEASURED, current matched launch replay and SM100a lowering]

| Regime | CTA ownership and state |
|---|---|
| Short page extent, small query grid | One launch. Each active CTA owns one row and KV-head group. The request-local causal cutoff applies to every page access. A guaranteed empty prefix can have whole-row writers and other empty rows can have group writers, with disjoint ownership. FP32 SIMT dot and value reductions feed BF16 O and FP32 LSE directly. |
| Isolated query, larger page extent that fits one tile | One launch. Each CTA owns a row and KV-head group, with padding in the MMA row tile and masked destinations. Cover the visible pages in one tile. Both BF16 MMA chains accumulate in FP32. The normalization and output pair stay within the CTA. |
| Grouped unsplit | One launch. A tile of active query rows and one KV-head group owns the running maximum, mass and output numerator. Carry those FP32 values across page tiles. Empty-row CTAs in the same grid write both destinations with masks. A full in-bounds empty output tile may use the descriptor store under the Worked Example settings. |
| Grouped split and merge | The primary grid combines a bounded persistent active grid with an empty-row grid. A split producer owns one request tile, KV head and partition. It publishes the FP32 unnormalized numerator, base-two maximum and mass exactly once in the partial workspace. The ordered join owns the final normalization for split requests. Unsplit requests complete in the primary launch. A zero-mass partition contributes zero and an empty row keeps the exact output pair. |

**Intermediate consumption-path and buffer ledger** [MEASURED, SM100a TTGIR and SASS from the matched launch replay]

| Owner and buffer | Producer → consumer and access atoms | Lifetime and falsification |
|---|---|---|
| Short CTA and split join collective scratch [SOURCE: smem] | CTA-local layouts and cross-warp partial reductions. Short CTAs use matrix exchange `STSM → LDSM` and scalar or vector `STS → LDS`. The join uses `STS → LDS` with warp shuffles. | Reuse after each collective consumes its values. The SIMT routes have no MMA-to-MMA operand. Local spill traffic or a device intermediate on a short route falsifies the budget. |
| Isolated tensor CTA, Q and K/V landing [SOURCE: smem] | Gathered or contiguous global vectors land through `STS.128`, then matrix `LDSM` supplies BF16 fragments for QK and PV. K's compiler layout exchange and output layout conversion share CTA scratch across dependent segments. | Operand tiles last through their own consumers. QK reads Q/K before PV consumes V. Additional shared allocations beyond the matched ceiling falsify the inventory. |
| Grouped active CTA, Q and page/K/V staging [SOURCE: smem] | Q uses `STS.128 → LDSM`. Page indices use `LDGSTS → LDS`. Gathered K and V use `LDGSTS.128 → LDSM` into the BF16 dot fragments. | Q survives the tile loop. K/V slots recycle after the tile's two consumers. Page IDs have a distinct slot reused for the following tile. The active branch shares physical scratch with the disjoint empty branch. |
| PV probability operand, isolated and grouped tensor CTAs [SOURCE: smem] | QK's FP32 result is query-head row × page column. PV needs the same logical row × page order with page as the reduction axis. The producer's MMA accumulator ownership and the consumer's A-fragment mapping differ. Pack BF16 weights from the accumulator layout through `STSM → LDSM` into the dot layout. | The score register range ends as the weights are formed. End the FP32 weight fragment's range at packing after the mass reduction. Keep only FP32 row statistics and the running numerator live into PV and the next tile. A cross-CTA weight tensor or local-memory spill falsifies this route. |
| Grouped full-empty descriptor tile [SOURCE: smem] | The empty-row CTA stages zero BF16 O with `STS.128 → UTMASTG`; it fences publication and drains the store. LSE and the pointer-store branch use predicated global stores. | This tile exists only on the full, in-bounds empty branch and may reuse the active branch's allocation. Any bulk store across an active or out-of-range row falsifies the contract. |

**Issue order and live-set budget** [MEASURED, matched SM100a TTGIR, SASS and `nvdisasm --print-life-ranges`]

| Segment | Order and simultaneous live fragments |
|---|---|
| Short SIMT [GATHER: serial] | The current row's index batch resolves the predicated K/V addresses. Independent lanes and CTAs cover the dependency. Q/K and score reductions precede weight/V reductions. Register-resident row scalars and the current V contribution outlive the score fragment only as needed by the value reduction. |
| Isolated tensor [GATHER: serial] | Resolve this tile's page IDs before its K/V loads. The QK and PV warp-level MMA chains are ordered by normalization and the probability exchange. No prior-trip wait or pipeline prologue applies. Q/K fragments coexist with scores in QK. V addressing and the row scalars can coexist with the current score-to-weight conversion, then packed weights/V coexist with the FP32 output fragment. |
| Grouped tensor [GATHER: prefetched] | Issue order — the prologue resolves the first page-index tile and issues its K/V copies, then issues the next page-index batch. The grouped wait covers current K/V and the following index batch, both issued before this loop body's consumption. QK and softmax run after the wait; PV consumes that same trip's weights and V. The ready index batch resolves the following K/V addresses after the current slot is released. The next batch's address work stays separated from the current tile's dependence chain. The score segment can coexist with resident row statistics and numerator, Q/K fragments and current address state. The normalization segment drops the scores as weights form. The PV segment retains weights/V and the updated FP32 state. |
| Split join and empty stores | The ordered stream handoff completes the producer before the join consumes recorded partials. Join live state comprises partition statistics, current numerator fragments and address state. The empty branch keeps row masks and zero-store addressing live through its own stores. The descriptor drain targets the bulk store of the same empty tile. |

- [SYNC: none] [PHASE: none] The same CTA warps stage and consume tiles. CTA-local collective barriers and copy waits coordinate reuse. The split handoff is stream ordering between launches.
- Use the worked live-GPR maxima as conservative upper bounds on the non-accumulator live set per regime. Reuse Q/operand and collective scratch by lifetime, then end upstream fragment lifetimes at conversion and keep only the next address state across the back edge. If local spills persist after those checks, the contracted coexistence budget is falsified for that specialization. Record the source-matched evidence before changing topology.
- [ESTIMATE, descriptor branch isolation] If a source-matched replay implicates the descriptor store, compare it with a diagnostic that uses predicated pointer stores for exactly the same empty-row owners and preserves the active path. A failure that persists with those stores, or occurs before launch or after both outputs validate, falsifies the descriptor hypothesis. Use the exact official B200 replay for the coverage comparison.
- [ESTIMATE, `prior/HARDWARE.md`] Keep ≤48 KiB shared per CTA under the default contract and ≤228 KiB shared per SM, counting static, dynamic, padding and resident CTA overlap. Apply 65,536 registers, 2,048 threads, 64 warps and 32 CTAs per SM, and the per-CTA and per-thread limits in the hardware profile. Use compiled allocation granularity and the strictest residency ceiling. Use zero TMEM and a single-CTA cluster in the measured topology. Keep scratch and all other allocations, including native and harness allocations, within 180,000,000,000 bytes with runtime headroom. Clamp persistent active CTAs, split counts and per-SM workspace dimensions to the effective `FK_TARGET_SMS` cap. Use the runtime device count when the override is absent.

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a same-tree `PROBE PASS max_diff=n/a` by compiling and synchronizing each delivered route and enabled empty-store form on its real shapes. Smoke each newly mounted high-risk launch mechanism individually. Cross-compile the exercised specializations for SM100a and file the closing exam as its own `M0-gate` row.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] Match the ordered launch count, grid and block dimensions in the Worked Example for the scoped cases. Keep static plus dynamic shared within the source-matched bounds, TMEM at the measured zero footprint, and local load and store sectors at zero. Record compiled registers and allocation granularity as inputs to the effective B200 residency calculation.
- [ ] **Mechanism-verification line — launch and handoff** [VERIFY: correctness] Require the scoped GPU probe verdict for exclusive active/empty ownership, the exact empty-row output pair from nonzero destination sentinels, and split producer-to-merge continuity. In the split case change a visible page contribution in a nonfirst partition and compare both destinations with the definition before and after the change. Match the launch signature to the measured reference row and attach SM100a access-atom and lifetime evidence.
- [ ] **Mechanism-verification line — indirect feed and tensor issue** [VERIFY: ncu-direct] With the same scoped GB300 probe setup, use [ESTIMATE, measured Worked Example rows] `stall_long_sb ≤ 1.25 ×` the matched row for the direct, grouped and join paths. On MMA rows require `tensor_pct ≥ 0.75 ×` the matched row. This allows sampling variation and catches extra exposed dependency waits or loss of tensor issue. Repeat a noisy capture in the same scope and use the recorded issue order for attribution.
- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge for both outputs on the entire group. Record official B200 timed coverage for the exact export when the result arrives. Official promotion requires the entire group timed, including the priority UUIDs.
- [ ] **Timing record** — Record the full-group device-window geomean against §0's [MEASURED] board baseline, with the device identified on each reading. M0 acceptance uses local full-card correctness, architecture and mechanism evidence.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record the passing line with its measured source. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response of the current lever with a mechanism explanation, and a named receiving milestone with a falsification test. This DAG has no receiving milestone. Coverage, correctness and structural conformance are rigid. |
| INFEASIBLE | Record the metric-by-metric comparison and evidence of blocked reachability under §6. Resolve every applicable line at the final structural gate. |
| N/A | Use only with evidence of structural inapplicability at runtime. |

### M1 — Isolated-query B200 coverage repair

#### D1.1 — Evaluate the isolated tensor route on the exact official seed [VERIFY: correctness]

- **Action** — Build a separate official candidate from the exact seed in the Worked Example and add the donor's existing SM100a one-tile BF16 QK and PV route with FP32 accumulation only for the isolated-query regime. Preserve the seed's dispatch and implementations outside that predicate, including its short-page path, active helper for the wide-empty case, empty stores, and grouped and split paths. Deliver the variant as its own RSI decision commit and export it for independent grading.
- **Purpose** — [ESTIMATE, complementary official B200 coverage in the Worked Example] Test whether the isolated tensor route repairs the seed's sole runtime error while retaining the workloads the seed already timed. An official timing miss anywhere on the combined candidate falsifies full coverage.
- **Trigger condition** — The latest completed donor times the seed's failed workload and the seed times both donor failures. Dispatch from host-visible input metadata for a single request with a single query and a logical page count in the donor's bounded one-tile range in the Worked Example. For all other calls, take the exact seed path. Preserve the frozen ABI, input layout and output ownership.
- **Cost** — The eligible call uses one launch with CTA-local operand and probability exchange and no device workspace. Use the Worked Example's donor launch and shared footprint as starting bounds. Check the compiled SM100a image against §0's B200 budgets and account for concurrent CTAs. The independent export needs its own official evaluation.
- **Depends on** — ⇐ D0.1

### M1 Gate

- [ ] **Mechanism-verification line — dispatch isolation** [VERIFY: correctness] Require a same-source launch probe to show the matched isolated tensor footprint in the Worked Example on the seed's failed UUID. The donor launch is the target and the seed's grouped launch is the control. Verify the seed's route signatures on both donor-failure UUIDs and audit the source diff against the exact seed for all other dispatch cases. Keep BF16 instruction and resource observations from the SM100a compile as supporting evidence.
- [ ] **Correctness** [VERIFY: correctness] Run a GB300 launch and value replay for the priority UUIDs on the exact candidate, including shifted-address inputs and both destinations. Pass the frozen full-card judge before export. Use these checks and the SM100a compile for local acceptance evidence.
- [ ] **Official coverage and performance** — Require [ESTIMATE, frozen card workload count] **38/38 official B200 timings** for promotion of the exact export. Record the completed submission ID, SOL and device-window geomean against §0's measured baseline, and use the official SOL to rank full-coverage results against the public leader. A missing official timing blocks promotion. Record its UUID and the first observable failure stage.

File `M1-gate` as a separate local gate row and attach the official promotion result to the exact export when it arrives. Apply M0's four-state ruling to applicable gate lines. M1 is the last gate and has no receiving milestone for deferral.

## 4. Known dead ends

| Evidence | Consequence for D0.1 |
|---|---|
| [MEASURED, official B200 106734] SOL 0.955312, timed 37/38, with an isolated-query runtime error. [MEASURED, official B200 107750] SOL 0.824712, timed 32/38, with six different runtime errors. Both exact source revisions pass the targeted local launch and value checks. | Local correctness and footprint measurements leave the B200 failure stage open. Replay the actual UUIDs and report the first observed failure, including whether the call launched, completed, produced both outputs and emitted a usable timing window. |

## 5. Global correctness / performance gate

- Use the card's per-workload SOL judge for both destinations, including shape, dtype, finite-value and paired negative-infinity checks. [ESTIMATE, frozen evaluator defaults] Match ratio ≥0.99 under `abs_error ≤ 0.01 + 0.01 × abs(reference)`, subject to the workload-specific judge settings.
- Preserve the frozen cache policy, inputs, outputs, workload group and device-window scope. Compare and rank candidates by complete official B200 results. Local GB300 timing and counters serve diagnostics.
- If a shared-traffic symptom is investigated, excess bank conflicts point to layout and swizzle while excess wavefronts with clean bank-conflict counters point to scalarized or repeated exchange. Compare each path with the same workload and source-matched launch.

## 6. Rules

- Deliver decisions in DAG order and keep the gate row separate. Within a phase, choose delivery granularity and account for the shared-resource envelope. Build-phase commits use compile and scoped GPU probe self-checks and are NEUTRAL. After first whole-machine PASS, record one reading per delivery and reuse a same-tree KEEP reading for a notes-only gate where applicable. Freeze the topology at M0 closure.
- Issue a launch smoke on every new high-risk mechanism before mounting another. If the same bundle fails whole-machine checks twice in a row, isolate the components and record each changed precondition. Any triggered temporary substitution is logged as `[PLACEHOLDER: D0.1 → <real form>]` and cleared with `[RESTORED: D0.1]` before gate closure.
- Mark measured results [MEASURED] with the source, target, workload and window as applicable. Mark inferred thresholds and candidate hypotheses [ESTIMATE] with their basis. A broader health band states the regression it catches and the variation it allows. Correctness and structural completion are binary.
- Use the frozen card and permitted prior sources. The milestone specifies decisions and interfaces. Implementation bodies and copied online code are outside the milestone. Keep hardware interface procedures in the Triton KB and apply the licence requirement before reusing source.
- For INFEASIBLE, give a metric-by-metric reference counter-proof under the B200 envelope. A source that meets the same criterion under the same envelope establishes reachability. Record the diagnosis with `cause_class: INFEASIBLE`, reachability BLOCKED and [ESTIMATE, policy threshold] `floor_opt > 1.20 × target` where applicable.

## Worked Example

- [MEASURED, frozen card and matched replay] Group `wl0` through `wl37`, with 32 query heads, 8 KV heads, a head width of 128 and one token per page. For the scoped rows, Q and O element strides are `(4096,128,1)`; K and V use `(1024,1024,128,1)`; LSE uses `(32,1)`. Offsets and page IDs have unit stride. The replay observed all tensor bases aligned at 16 bytes. Preserve the actual input layouts, offset arrays and page IDs from the UUID in the frozen card, including repeated page IDs where present.
- [MEASURED, current launch capture and SM100a cross-compile] Direct SIMT uses 2 warps, compiler starting stages 1, up to 4 logical pages and up to 128 query rows. Each active CTA owns a KV head and its 4 query heads. With one request, the guaranteed empty prefix occupies one CTA per row before the grouped CTAs. The direct tensor route uses 4 warps, compiler starting stages 1, up to 2 query rows and a 64-page tile for larger page extents in its regime. It uses a padded 16-row MMA tile and BF16 `HMMA.16816.F32.BF16`, with no INT4, packed INT4 or NVFP4 path.
- [MEASURED, current launch capture and SM100a cross-compile] Grouped unsplit uses 4 warps and 4 query rows per CTA, with a 32-page feed in the populated grouped rows below. The compiled stage setting starts at 3 and the measured indirect schedule allocates one page-ID slot and one K/V slot pair. The short grouped path handles small page extents outside the small query grid. Empty-row tile width is 1 below 512 query rows and 4 otherwise. The four-row full-empty branch stages 32,768 bytes of O.
- [MEASURED, current launch capture and SM100a cross-compile] The split route is selected from 512 total page IDs when at least 8 effective SMs are available. Split eligibility is per request with at least 512 pages and 1–16 active query rows. Start with a 128-page partition, 64-page split feed and a 32-page feed for unsplit requests in the primary launch. Use a 4-warp producer and join. The partial layout is partition × request × active-row slot × query head × FP32 record, with 16 row slots and a 132-float record containing 128 numerator values, one maximum, one mass and padding. For `wl37`, the effective cap is 148 and the active grid has 144 CTAs. The 20 reserved partitions occupy 91,914,240 device bytes. Cap partition extent and persistent active work independently of the empty-row CTAs.

**Official coverage priority** [MEASURED, `prior/B200_CAMPAIGN.json`, supplied live campaign snapshot and the frozen workload card]

| Submission and failure | Workload and UUID | Query rows / page IDs / empty rows observed in local replay |
|---|---|---:|
| 106734 · 0.955312 · 37/38 · RUNTIME_ERROR | wl1 · `25f2945c-c282-47a9-ac12-bbc702a218f4` | 1 / 34 / 0 |
| 107750 · 0.824712 · 32/38 · RUNTIME_ERROR | wl0 · `fc772d69-9b89-4dd5-b125-76b9cc673c85` | 34 / 1 / 33 |
| 107750 · RUNTIME_ERROR | wl4 · `b0d4771c-864f-476f-ab8d-c106277f90de` | 16 / 3 / 13 |
| 107750 · RUNTIME_ERROR | wl5 · `76331469-20ab-4e88-ad6a-6f165466df16` | 78 / 4 / 74 |
| 107750 · RUNTIME_ERROR | wl11 · `a48b24b5-9ff9-4ea6-ace7-8c7b6338d760` | 6,558 / 101 / 6,459 |
| 107750 · RUNTIME_ERROR | wl22 · `0f85513f-44b9-4f97-b8be-bef27590486c` | 2 / 3 / 0 |
| 107750 · RUNTIME_ERROR | wl34 · `81086b48-423a-4502-bd5d-070bef37404e` | 5 / 2 / 3 |

**Current candidate reference** [MEASURED, job 1795828265 full local eval and matched replay at `/tmp/rsi-fb015-d01-261128.2IobqPxX`]

The reference tree is `cfeb695842ad6d8a1376e435c522dc7a68551f00`, source SHA-256 beginning `b89e101d53a5`, pending as 107816 in the supplied snapshot. Grid and block dimensions, shared bytes, local-sector readings and NCU metrics come from GB300 launches. SM100a compiler metadata independently agreed on dynamic shared. Registers and live GPR are SM100a compiler observations. All rows had zero launch static shared, local load/store sectors, compiler stack and TMEM, and passed the local card judge and exact empty sentinel checks.

| Case and route | Grid × threads | Dynamic shared B | Allocated / peak live GPR per thread | GB300 stall_long_sb | GB300 tensor_pct |
|---|---:|---:|---:|---:|---:|
| wl1 isolated tensor | 8 × 128 | 18,432 | 72 / 65 | 5.65 | 0.08 |
| wl0 short SIMT | 41 × 64 | 1,024 | 28 / 25 | 11.62 | 0 |
| wl4 short SIMT | 37 × 64 | 1,024 | 40 / 36 | 4.28 | 0 |
| wl5 short SIMT, multiple requests | 624 × 64 | 1,024 | 40 / 38 | 13.26 | 0 |
| wl11 grouped unsplit | 2,184 × 128 | 32,768 | 96 / 90 | 8.06 | 1.11 |
| wl22 short SIMT, no empty rows | 16 × 64 | 1,024 | 40 / 36 | 6.97 | 0 |
| wl34 short SIMT | 19 × 64 | 1,024 | 40 / 36 | 4.29 | 0 |
| wl2 grouped unsplit, small physical cache | 3,651 × 128 | 32,768 | 91 / 84 | 20.82 | 0.48 |
| wl25 short grouped with wide empty store | 2,644 × 128 | 32,768 | 23 / 16 | 41.48 | 0 |
| wl37 split producer | 1,014 × 128 | 39,168 | 168 / 164 | 7.49 | 1.80 |
| wl37 split join | (17, 32) × 128 | 2,048 | 48 / 45 | 36.71 | 0 |

- [ESTIMATE, B200 register/shared envelope, rounded at 256 registers per warp] The short direct rows admit at most 32 CTAs per SM for the 28-register image or 25 for the 40-register images, and the isolated tensor row at most 7. Grouped MMA rows admit at most 5 and the split producer at most 3. The join admits at most 10. Check runtime occupancy for the actual resource allocations and take the stricter limit. These are capacity bounds, independent of B300 timing.
- [MEASURED, exact-source replay and SM100a disassembly] For `wl1`, seed 106734 (SHA-256 beginning `de8dde4acf32`) launches 9 CTAs of 128 threads with 39,168 dynamic shared bytes and 123 allocated registers per thread, using the grouped BF16 MMA loop. Trial 107750 (SHA-256 beginning `2acfb55eb296`) launches 16 CTAs of 128 threads with 4,096 dynamic shared bytes and 167 SM100a registers per thread, using FP32 SIMT reductions. The current one-tile tensor route cuts the seed's staged storage and the trial's register demand. The failed official seed also launched and passed locally.
- [MEASURED, exact-source replay and SM100a disassembly] The five short-page failures of 107750 used 128-thread fused grids of 66, 112, 206, 66 and 69 CTAs for `wl0/wl4/wl5/wl22/wl34`, respectively, with 512 or 1,024 dynamic shared bytes. The current grouped direct row specialization changes ownership and launch geometry for all five. `wl22` exercises active stores alone. `wl11` retains the same grouped launch and descriptor-store footprint across all three revisions. Prioritize the independent matched replay of that branch if its official failure recurs. The returned runtime-error statuses carry no finer failure stage.
- [MEASURED, matched replay and Compute Sanitizer] The `wl11` offsets yield 1,586 fully empty four-row tiles, 50 mixed four-row tiles and one mixed two-row tail. Both the exact 107750 source and the current tree passed the scoped GB300 judge and memcheck with zero errors. The SM100a images include the full-tile bulk store and the masked pointer-store path.
- [MEASURED, GB300 split perturbation probe] On `wl37`, replacing request 6's final logical page (position 2,508) with a different page from its first partition changed both destinations at query row 471. The frozen judge passed before and after the replacement.

**D1.1 isolated coverage trial**

- [MEASURED, `prior/B200_CAMPAIGN.json`, exact local source hash and supplied live official B200 results] Seed 106734 scored 0.955312 with 37/38 timed. Start from `prior/submission.py`, SHA-256 `de8dde4acf322a94165b4528f6ee68c64782eaa6fbc59e96cfc46b05c3bb79d3`. Its sole runtime error was `wl1` in the table above. Trial 107816 is now complete at 0.929725 with 36/38 timed. It timed `wl1` and returned runtime errors on `wl17` (`e24ab7f4-cee5-41a6-a346-0d3cf8389de1`) and `wl25` (`3b672ff1-11ba-4d30-bd7e-303472aecf0b`), both timed by the seed. The frozen card gives 42 query rows and 3 page IDs for `wl17` and 10,447 query rows and 1 page ID for `wl25`.
- [ESTIMATE, narrowed from the source-matched 107816 direct tensor dispatch] Select exactly 1 request, 1 total query row and 5–64 logical page IDs inclusive. Use the existing 64-page BF16 tile and isolated tensor starting configuration above. [MEASURED, job 1795828265 and matched SM100a cross-compile] The `wl1` target is one launch with 8 CTAs × 128 threads, 18,432 dynamic shared bytes, zero static shared and zero TMEM. Use the B200 residency bound above and check the actual compiled allocation. The combined candidate's official coverage and SOL remain to be measured.
