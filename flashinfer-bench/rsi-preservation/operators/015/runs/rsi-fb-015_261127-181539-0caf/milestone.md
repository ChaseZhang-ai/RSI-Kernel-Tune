# rsi-fb-015 milestone

## 0. Problem statement and target

- Scope — batched causal grouped-query attention prefill over a paged BF16 K/V cache. Use the full frozen group in `eval/leaderboard/problem.json`. Its definition supplies the correctness reference.
- Timing reference — [MEASURED, `arch_baseline.json`] SOL-ExecBench `T_b` is the B200 group geomean of **0.5467041419545887 ms** in the `cupti_kernel_span` device window. Architecture measurements for M0 are in §2 and the Worked Example.
- Hardware — apply the B200 ceilings in `prior/HARDWARE.md`, including concurrent CTA resources, total allocations and the effective SM cap. Verify the exported SM100 lowering and qualify it on B200. Use GB300 to collect local launch, correctness and compiler evidence.
- Stop line — [ESTIMATE, configured goal in `student/governor_ledger.jsonl`] The driver applies the existing device-window target.

target_ms: 0.0000641555
target_window: device

## 1. Problem contract (Math Spec)

- Frozen entry — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the BF16 output and FP32 base-two LSE to caller-provided destinations. Query axes are token, query head and channel. Cache axes are physical page, page token, KV head and channel. Offsets and page IDs are int32.
- The indptr arrays define each request's query and logical KV intervals. The page IDs map logical positions to physical cache pages. A query head uses the KV head of its group.
- For a request with *Q* query rows and *K* logical KV tokens, row *i* sees the prefix of length `clamp(i + K − Q + 1, 0, K)`. With scores `s_j = sm_scale × dot(q_i, k_j)`, return the softmax-weighted sum of the visible values and `log2(sum(exp(s_j)))`. An empty visible prefix gives exact zero output and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisite | Closing gate |
|---|---|---|---|
| M0 — Fixed architecture and first runnable version | D0.1 | Frozen card, ABI and matched-workload reference capture | M0-gate |
| M1 — Route-local latency trials | D1.1 | M0-gate and D0.1 | M1-gate |
| M1 — Route-local latency trials | D1.2 | M0-gate and D0.1 | M1-gate |
| M1 — Route-local latency trials | D1.3 | M0-gate and D0.1 | M1-gate |

- Timing evidence — the configured board baseline supplies the measured device-window timing in §0. Its kernel and NCU inventories are empty.
- Topology evidence — use the runnable, same-card Triton reference captures identified in the Worked Example. Match the workload, source, specialization, launch order, and toolchain. The current-workspace capture is the M0 benchmark for the route footprints. The archived seed capture corroborates the unchanged grouped and split paths. Collect direct launch and stall metrics through a workload-scoped GPU probe under the card runner. Attach matching compiled IR and disassembly as report evidence. Automatic NCU and the per-iteration census are disabled.

## 3. Decision details

### M0 — Fixed architecture and first runnable version

#### D0.1 — Commit the resource-topology contract [VERIFY: ncu-direct]

- **Action** — Establish and freeze the measured resource topology for the direct short, isolated-query, grouped unsplit, and grouped split-and-merge routes, including the empty-prefix stores.
- **Purpose** — Give each output one owner. Keep attention intermediates within that owner's CTA, except for the split producer's explicit handoff to the merge.
- **Trigger condition** — Before closing M0, check every route against the matched reference specialization in the Worked Example. Classify by request shape, active suffix and page extent using the dispatch settings there.
- **Cost** — Direct reductions and the merge use CTA-local collective scratch. Grouped attention spends shared memory on operand staging and probability exchange and keeps FP32 running state in registers. The split route adds FP32 device scratch and an ordered merge. Account for padding, allocation granularity and concurrent resident CTAs within the B200 envelope.
- **Depends on** — None.

| Route | Ownership, precision and issue order |
|---|---|
| Short and isolated-query direct reductions | A single launch assigns each owned active query row and query head to a CTA. The isolated-query launch writes both outputs directly. [GATHER: serial] Each CTA resolves page IDs before issuing the corresponding K/V loads. Q/K feed the FP32 score reduction, then the scalar normalization state and FP32 weights feed the value reduction. Collective exchanges end at their consuming reductions. Use the matching live-GPR peak in the Worked Example to bound transient state from score reduction through value reduction. [MEASURED, current-workspace launch and lowering in Worked Example] |
| Grouped unsplit | One launch. Each active CTA owns a query-row tile and KV head, including its entire group of query heads. BF16 Q/K and probability/V operands feed FP32 dots. Keep the FP32 maximum, denominator and output numerator resident across KV tiles. Write both final outputs from the same CTA. [MEASURED, job 1795797964, launch, TTGIR and SASS] |
| Grouped split and merge | The producer uses a B200-capped, grid-stride active grid. Each logical split tile owns its FP32 partial record containing the unnormalized numerator, base-two maximum and denominator. The record is indexed by split, request, active row and query head. One same-stream merge masks unowned slots, rebases valid records to their common maximum and normalizes once. The producer writes outputs for requests that stay unsplit. Merge exchange scratch stays CTA-local. Its only input from the producer is the partial buffer. [MEASURED, job 1795797964, launch and lowering] The tracked seed supplies the ABI. |
| Empty prefix | Disjoint CTA work in the primary launch writes exact empty-row values. A wholly empty wide tile uses a descriptor output store after staging that tile. Mixed and tail tiles use masked stores. [MEASURED, job 1795797964, TTGIR and SASS] |

| Grouped segment | Issue order and live-set contract [MEASURED, job 1795797964, TTGIR and SASS] |
|---|---|
| Supply and score | [SYNC: none] [PHASE: none] The same cooperating warps run both dots and softmax with compiler-managed CTA exchange. [GATHER: prefetched] The prologue waits for the first IDs and issues current K/V transfers and next-tile IDs before the first loop-entry wait. In steady state this wait covers current K/V and next IDs issued on the preceding trip. The ID transfer overlaps operand supply. The score dot adds current Q/K fragments and logits to the resident row state. |
| Softmax and value | Scalar softmax follows the score dot. Conversion ends the FP32 probability live range and hands a BF16 tile through the shared exchange into the value dot. The value segment holds the packed tile and current V fragment alongside the resident state. Release those fragments before another dot pair. |
| Refill and exit | After the value dot, the staged IDs address the next K/V transfers. Issue the following IDs before the next wait and drain outstanding copies before releasing staging. Q stays shared-resident across KV trips. Use the measured peak live GPRs in the Worked Example as conservative upper bounds on non-accumulator working sets. If spill sectors appear, shorten temporary live ranges, then reduce simultaneous address and operand fragments within the measured topology. Persistent spills or a changed consumption path falsify the contract. |

**Intermediate consumption-path ledger and shared buffer inventory**

| Owned resource and consumer | Path and lifetime | Write → read atoms and falsification |
|---|---|---|
| Grouped Q tile → score dot | [SOURCE: smem] Reused by the CTA through the KV loop. | [MEASURED, job 1795797964] Vector STS.128 → matrix LDSM. Repeated global Q fetches in place of shared reuse falsify this path. |
| Grouped K and V tiles → their respective dots | [SOURCE: smem] CTA-local K/V staging feeds each consuming trip. | [MEASURED, job 1795797964] Async vector LDGSTS → LDSM for K and transposed LDSM for V. Match stage ownership and wait targets. |
| Grouped page-ID batch → K/V address generation | [SOURCE: smem] One CTA stages the next batch through the wait and reuses it across both gathers. | [MEASURED, job 1795797964] Async LDGSTS → LDS. Moving ID issue below the consuming trip's wait falsifies the lookahead. |
| Grouped probability tile → value dot | [SOURCE: smem] The score and value operand share query/head row ownership and use different lane layouts. The narrowed probability tile lives through this CTA-local exchange only. | [MEASURED, job 1795797964] Matrix STSM → LDSM. A different compiled consumption path or a global probability temporary falsifies the exchange. |
| CTA collective and layout scratch → reductions or final stores | [SOURCE: smem] Direct and merge reductions and grouped layout conversions use transient compiler-managed exchanges. | [MEASURED, matched compiled captures in Worked Example] Shared STS → LDS, including vector and matrix layout transfers where the compiled route uses them. Include the scratch in launch shared bytes. A global round trip outside the split ABI falsifies CTA locality. |
| Fully empty output tile → descriptor store | [SOURCE: smem] Exclusive to a wholly empty tile until its output store drains. | [MEASURED, job 1795797964] Vector STS.128 → UTMASTG. A descriptor store that can reach an active row falsifies ownership. |

- **Closure** — Rule the topology predicates once at M0. On a miss, compare the same workload and lowering with its cited reference and fix the specific path or bring the counterevidence to meta. DEFERRED requires all three conditions in the gate table. A miss at the named receiving gate falsifies the contract there. This DAG has no receiving gate. After PASS the ownership, communication paths and lifetimes are frozen. Stage counts and compiler layout settings are starting values within those paths.

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain `PROBE PASS max_diff=n/a` on the delivery tree by compiling and launching the real short, isolated-query, grouped and split/merge routes and the enabled empty-prefix store forms. Mount each high-risk launch mechanism with its own smoke. File the closing exam as its own `M0-gate` row.
- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge on every workload for both outputs. Probe exact empty-row values from nonzero destination sentinels. To check split merge ownership, permute pages to move a distinguishable contribution across partitions and compare the fully visible query row with the definition before and after the change.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] Match the per-call launch count, order, grid and block dimensions on the Worked Example cases. Each launch must fit the corresponding measured static plus dynamic shared footprint with zero local load and store sectors. Record compiled registers and check the effective B200 resident allocation limits.
- [ ] **Mechanism-verification line — indirect feed** [VERIFY: ncu-direct] Require each direct or grouped producer's stall_long_sb at or below its matched Worked Example ceiling. This band catches excess dependency waiting and allows run-to-run noise. A miss prompts inspection of the index issue and wait target before M0 closes.
- [ ] **Mechanism-verification line — CTA-local exchange and split ownership** [VERIFY: correctness] Require a workload-scoped GPU probe verdict. In grouped fused and split producer specializations, trace the BF16 shared allocation into the value dot in compiled IR. Exercise the empty-store paths and the split producer-to-merge handoff through the frozen entry. Attach the access-atom and issue-order observations to the probe report.
- [ ] **Timing record** — Record complete coverage and the device-window group geomean against §0's [MEASURED] board baseline. Close M0 when smoke, correctness, and the mechanism and resource checks pass.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record the passing line and its [MEASURED, job] evidence. |
| N/A | Remove a preset line only when runtime evidence establishes structural inapplicability. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response to this phase's levers with an explanation, and a named later gate with a falsifiable receiving change. Correctness and structural conformance are rigid. This phase has no receiving gate. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and reachability counter-proof in §6. The final structural gate resolves all applicable lines. |

### M1 — Route-local latency trials

- **Goal** — Reduce wide-empty-store, short-attention and grouped-feed latency on the M0 topology. Try the decisions in the listed priority order, each as an independent correctness-tested commit on a locally green seed that includes the isolated-query repair.
- Check `prior/B200_CAMPAIGN.json` and the recent RSI decision history for overlapping trials. Give the coordinator each distinct correct source and continue with the next decision while official jobs run. Use local measurements for correctness, compilation and mechanism evidence. Use full-coverage official B200 results to rank the candidates and retain the strongest confirmed artifact. Check the previously failing isolated-query workload on every official result.

#### D1.1 — Classify single-request empty tiles from the boundary

- **Action** — Use a scalar tile-boundary predicate for the existing single-request wide output store.
- **Purpose** — Remove the tile-wide classification reduction before the descriptor store on the long empty prefix [ESTIMATE, single-request empty rows form a contiguous prefix].
- **Trigger condition** — The CTA owns a wide empty-store tile in a single request. Use the descriptor store only when the last row of the tile lies strictly before both the active suffix and the output extent. Keep the row masks for mixed tiles, the tail, and LSE stores.
- **Cost** — One uniform classification predicate [ESTIMATE, monotone row bounds]. Keep the existing CTA ownership, store width and shared staging. Reject any additional launch or workspace allocation and any descriptor write that reaches an active or out-of-range row.
- **Depends on** — ⇐ D0.1. Enter after M0-gate.

#### D1.2 — Specialize short attention with one visible key

- **Action** — In the direct short specialization proven to have a single visible key, return that page's V and retain the FP32 scaled QK score in base-two units for LSE.
- **Purpose** — Eliminate softmax normalization and the weighted value reduction on singleton rows [ESTIMATE, the sole softmax weight is unity].
- **Trigger condition** — Exactly one visible key is established for the owned row. Start with the singleton short specialization in the Worked Example. Preserve the existing ownership and math for empty and multi-key rows.
- **Cost** — Keep the page lookup, score reduction, and both stores. Use the existing CTA width and no additional staging or scratch. A wrong selected V or a changed LSE falsifies the specialization.
- **Depends on** — ⇐ D0.1. Enter after M0-gate.

#### D1.3 — Tune grouped-feed depth in the multi-tile path [GATHER: prefetched]

- **Action** — Vary the compiler pipeline depth in the existing multi-tile grouped KV loop at fixed tile and consumer granularity.
- **Purpose** — Test whether the depth setting improves indirect supply overlap or reduces its resource cost on B200 [ESTIMATE, each K/V stage feeds one consumption trip].
- **Trigger condition** — A split-producer part executes consecutive full KV trips, each supplied at the consuming tile's granularity. Keep the existing issue order: initial IDs resolve before current K/V issue, next IDs issue ahead of the consuming wait, and each wait covers the data and IDs its trip consumes. Drain before staging is reused outside the loop. Use the single-trip case in the Worked Example as a control.
- **Cost** — Extra staging and longer live ranges can reduce residency. Use the bounded settings in the Worked Example. Audit compiled shared memory, registers, TMEM and effective B200 CTA residency, including allocation granularity and concurrent CTAs. Require no spills, at least the reference residency on the trial route, and the existing B200 cap on the persistent grid and scratch.
- **Depends on** — ⇐ D0.1. Enter after M0-gate.

[EXPR: A=num_stages | B=tl.range(num_stages=...) | C=-]

Record a [MEASURED] rung A job that prints the API symbol and compiled value for each tested specialization. If A leaves the effective footprint identical or fails to compile, use the loop-local surface and record a [MEASURED] rung B probe verdict with the stage, issue and wait footprint, or the compile error. The toolchain-limit exit requires measured evidence from both rungs.

### M1 Gate

- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge for both outputs on all workloads. Record the measurement for each independent candidate and file `M1-gate` as its own row on the selected tree.
- [ ] **Mechanism-verification line — empty-store classification** [VERIFY: correctness] Require a GPU probe verdict over fully empty, mixed and tail tiles with prefilled destinations. Pass the mechanism check when matched SM100 lowering shows the classification reduction from unmodified M0 is gone [ESTIMATE, D1.1 boundary identity] and retains the descriptor store and boundary masks.
- [ ] **Mechanism-verification line — singleton normalization** [VERIFY: correctness] Require a GPU probe verdict for selected-page V and scaled-score LSE, including an empty-row and a multi-key control. Pass the mechanism check when matched SM100 lowering shows the singleton normalization exponentiation is gone and the QK score reduction remains [ESTIMATE, D1.2 identity and the M0 short-path capture in the Worked Example].
- [ ] **Mechanism-verification line — grouped-feed depth** [VERIFY: ncu-direct] Require a workload-scoped probe verdict against the matched M0 specialization. The proposed setting must change realized depth by at least one stage or outstanding wait-group slot [ESTIMATE, one requested stage step]. Verify that issue and wait targets retain the prefetch order and cover each consumer. Attach SM100 lowering, check the residency and spill bounds from D1.3, and record `stall_long_sb` for diagnosis. Apply the expressibility ladder when the compiled depth is unchanged.
- [ ] **Official B200 performance** — Require the full-coverage leader score in the Worked Example using the official arithmetic mean of per-workload SOL against the frozen per-workload board baselines. Match the submission source hash to the gate tree. Record the complete device-window geomean against §0 separately. Keep the gate open while the official result is pending or coverage is incomplete.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record [MEASURED, job or official submission] for each passing line. Verify each retained mechanism on the selected tree. Record paired evidence for any trial excluded from that tree. A passing score with a missed retained mechanism needs re-attribution before closure. |
| N/A | Remove a preset line only when runtime evidence establishes structural inapplicability. |
| DEFERRED | Requires matched reference reachability, measured non-response and explanation, and a named later gate with a falsifiable receiving lever. Correctness and structural conformance are rigid. This phase has no receiving gate. |
| INFEASIBLE | Supply the metric-by-metric reference comparison and reachability counter-proof in §6. Resolve all applicable lines at the final structural gate. |

## 4. Known dead ends

| Evidence | Scope |
|---|---|
| [MEASURED, `prior/B200_CAMPAIGN.json`, submission 106734] The seed missed the isolated-query workload with a B200 runtime error. [MEASURED, job 1795807031] Local memcheck completed on that seed route. [MEASURED, job 1795807191] This run's direct-reduction repair passed the local full-card run. | Preserve the repair as the isolated-query reference route. Official B200 coverage for the repaired source remains open. |

## 5. Global correctness / performance gate

- Equivalence judge — `eval/leaderboard.py` and the frozen card definition for each workload and output. Apply the card's shape, dtype, finite-value and element-match checks, including paired negative infinities. The usual element-match requirement is at least 0.99 under `abs_error ≤ 1e-2 + 1e-2 × abs(reference)` [ESTIMATE, frozen evaluator defaults].
- Timing — preserve both destinations, the card's cache policy, the full workload group and the single-call device-window protocol. Capture `device_window_basis` and investigate a missing kernel activity reading separately from correctness. Use official B200 SOL and full coverage to compare against the official leader in `prior/B200_CAMPAIGN.json`.

## 6. Rules

- Choose delivery granularity within the phase. Build-phase deliveries are NEUTRAL and use compile or GPU probe self-checks. Record smoke before the separate gate. Once green, record each commit's measurement once and reuse the same-tree KEEP reading for notes-only rows. Freeze M0 topology at closure.
- Join bundled decision IDs with `+` and ledger the shared resource budgets. A rejected bundle has one composite reading. Retry a member independently or record the changed precondition for the bundle. If the same bundle fails whole-machine checks twice in a row, unbundle it. Mark any triggered temporary substitution with `[PLACEHOLDER: <decision> → <real form>]` and restore with `[RESTORED: <decision>]` before closing the gate.
- Mark readings [MEASURED] with source and estimates [ESTIMATE] with a derivation or named source.
- Allowed inputs are the frozen card, working `kernel.py`, `prior/`, this milestone and relevant `hw_kb/triton/` entries. Use public material for mechanism descriptions in original words. Reject copied online or oracle implementation code, prior code without a permitting licence, access to sealed references or hidden assets, and changes to frozen evaluation inputs.
- INFEASIBLE requires a metric-by-metric reference comparison and evidence of blocked reachability. A metric the reference meets in the same resource envelope supports continued work. The stopping channel is a meta diagnosis with `cause_class: INFEASIBLE`, reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

### Tightness rules for performance metric lines (template §B)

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

| Item | Values and provenance |
|---|---|
| Frozen axes and group | [ESTIMATE, frozen card parameters] 32 query heads, 8 KV heads, 4 query heads per KV head, width 128 and page size 1. The full group has 38 workloads. |
| Direct and grouped routing | [ESTIMATE, checked-in route settings] The short path covers at most 4 total page indices. The isolated-query route uses one CTA per query head for one request with one query and 5–64 pages, with a 64-page tile, 4 warps, and 1 compiler stage in the current repair. The grouped tile is 4 query rows by 4 query heads, 128 channels and 4 warps. The K/V tile is 32 for general fused work and the long producer's unsplit branch, and 64 for the small-query fused and split-partition branches. |
| Long, merge and empty-store settings | [ESTIMATE, checked-in route settings] Long dispatch starts at 512 total indices with a qualified effective SM count. A request with 1–16 active rows and at least 512 KV tokens is eligible for 128-token parts. Globally cap split capacity and the persistent active CTA grid by the effective SM count. Empty-store CTAs are separate from that active grid. The partial record packs the 128-channel numerator, maximum and denominator into a stride of 132 FP32 elements. For wl37, the starting capacity is 20 parts × 17 requests × 16 active-row slots × 32 heads × 132 FP32 elements, or 91,914,240 bytes before allocator overhead. The producer has 144 active CTAs and 870 empty-store CTAs. Empty stores group 1 row below 512 total queries and 4 rows otherwise. Locally apply `FK_TARGET_SMS=148` clamped to the real device count [ESTIMATE, `prior/HARDWARE.md`]. |
| Grouped staging and liveness | [MEASURED, job 1795797964, same cubins] The initial compiler lowering stages one K tile and one V tile plus one tile of page IDs with lookahead of one tile. The route table gives the whole-function live-GPR peaks. These upper-bound the segmented working sets. The probability exchange uses STSM.16.M88 matrix shared stores and LDSM reloads. Stage settings are starting values within this topology. |
| Official coverage gap | [MEASURED, `prior/B200_CAMPAIGN.json` and frozen card] Submission 106734 timed 37 of 38 workloads. The missing UUID `25f2945c-c282-47a9-ac12-bbc702a218f4` is `wl1`, with 1 query row and 34 page indices. The reported partial score is 0.955312, the public B200 leader is 0.996676, and the campaign has no confirmed complete B200 score. |
| M1 official gate | Require SOL ≥ 0.996676 over 38/38 correctly timed workloads [MEASURED, public B200 leader in `prior/B200_CAMPAIGN.json` and coverage from the frozen card]. For each workload use the official score with its own frozen `T_b` and `T_SOL` from `eval/leaderboard/problem.json`. Submission 107410 is queued without a described change [MEASURED, campaign ledger]. |
| D1.1 empty-store cases | [MEASURED, `prior/baseline-b200.json`, older collection 106084] `wl16` and `wl25` took 24.496 µs and 16.992 µs, respectively. [ESTIMATE, frozen offsets and M0 tile width] Their single requests have 16,381 and 10,446 empty rows, respectively. Both have a boundary tile and `wl25` also has a partial output tail. |
| D1.2 singleton case | [ESTIMATE, frozen offsets] `wl0` has one visible key on its last query row and 33 empty rows. [MEASURED, current-workspace `wl0` lowering below] The short route has one `MUFU.EX2` for normalization. Use `wl4` for a multi-key short-path control [ESTIMATE, frozen offsets]. |
| D1.3 grouped-feed cases and bounds | [MEASURED, older collection 106084] `wl31` scored 0.967862. [ESTIMATE, frozen offsets and M0 tiles] Each of its requests has at most 3 keys versus a 32-key consumer tile, so use it as a single-trip control. In `wl37`, the request with 2,509 keys has full 128-key split parts consumed in two 64-key trips. Compare requested `num_stages=2` [ESTIMATE, two-trip bound] with `num_stages=3` [MEASURED, M0 `wl37` producer metadata]. Apply the trial to that split producer with its existing four warps and tile sizes. The M0 footprint permits 3 CTAs per SM [ESTIMATE, 128 threads × 168 registers, 39,168 shared bytes per CTA, and zero TMEM from the captured allocation]. To preserve this residency, the trial has a shared ceiling of 76 KiB/CTA with opt-in, or 48 KiB without it [ESTIMATE, B200 shared limits], subject to the stricter compiled residency limits in `prior/HARDWARE.md`. |

- **Current-workspace topology reference** — [MEASURED, locked GB300 workload-scoped capture] Source e63aab13ef9bac1f27f4a0eb67fe9b3f159b9fb3, kernel SHA-256 5fa30b61b5727ae2d54ddd1afb45918d8dd316932e98dac540b5f43694a55f91. NCU CSV, executed-specialization cubins, compiled IR and nvdisasm liveness are in /tmp/rsi-015-d01-reference.wRnUoyMr. The frozen runner used SM 1500 MHz, memory 3996 MHz and FK_TARGET_SMS=148. Job 1795807996 independently confirms the short launch footprint on the same source.
- **Archived corroboration** — [MEASURED, job 1795797964] The byte-matched tracked seed for the unchanged routes and its compiled artifact capture are in the configured reference history. The current isolated-query probe supplies its own footprint.

Each row below labels a per-call launch in the stated order. The measured shared bytes are the M0 ceilings at the reference configuration. All listed launches measured zero local load and store sectors. The register and liveness columns are observations for resource accounting. The producer ceilings use the measured raw NCU long-scoreboard ratio times 1.25 [ESTIMATE, policy §9]. The merge reads FP32 partials and its long-scoreboard ratio is diagnostic.

| Workload and route | Launch order, grid × block dimensions | Static + dynamic shared bytes per CTA | Allocated registers per thread / peak live GPRs | stall_long_sb measured → ceiling |
|---|---|---:|---:|---:|
| wl0 direct short and narrow empty store | [MEASURED, current-workspace wl0.csv and cubin] Primary, (66, 1, 1) × (128, 1, 1) | 0 + 512 | 32 / 30 | 20.22 → 25.275 [ESTIMATE] |
| wl1 isolated-query direct | [MEASURED, current-workspace wl1.csv and cubin] Primary, (32, 1, 1) × (128, 1, 1) | 0 + 2,048 | 56 / 50 | 8.35 → 10.4375 [ESTIMATE] |
| wl8 grouped fused and wide empty store | [MEASURED, current-workspace wl8.csv and cubin] Primary, (1569, 1, 1) × (128, 1, 1) | 0 + 32,768 | 91 / 84 | 12.68 → 15.85 [ESTIMATE] |
| wl37 split producer | [MEASURED, current-workspace wl37.csv and cubin] First, (1014, 1, 1) × (128, 1, 1) | 0 + 39,168 | 168 / 152 | 6.53 → 8.1625 [ESTIMATE] |
| wl37 split merge | [MEASURED, current-workspace wl37.csv and cubin] Second, (17, 32, 1) × (128, 1, 1) | 0 + 2,048 | 48 / 45 | 37.20 [MEASURED, diagnostic] |
