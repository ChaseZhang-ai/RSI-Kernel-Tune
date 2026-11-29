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
| M0 — Fixed architecture and first runnable version | D0.2 | D0.1 and the current delivery tree | M0-gate |
| M1 — Route-local latency trials | D1.1 | M0-gate and D0.1 | M1-gate |
| M1 — Route-local latency trials | D1.2 | M0-gate and D0.1 | M1-gate |
| M1 — Route-local latency trials | D1.3 | M0-gate and D0.1 | M1-gate |
| M1 — Route-local latency trials | D1.4 | D0.1 | M1-gate |

- Timing evidence — the configured board baseline supplies the measured device-window timing in §0. Its kernel and NCU inventories are empty.
- Topology evidence — use D0.2 and the current-run reference in the Worked Example for M0 verification. The archived same-card captures document the reference specializations described in D0.1. Match workload, source, specialization, launch order and toolchain. Collect launch and stall metrics with a workload-scoped GPU probe under the card runner. Attach matching compiled IR and disassembly as report evidence. Automatic NCU and the per-iteration census are disabled.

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

#### D0.2 — Certify the current-run D0.1 topology [VERIFY: ncu-direct]

- **Action** — Measure and freeze the route topology of the current locally green D0.1 delivery with workload-matched launch and disassembly evidence.
- **Purpose** — Give M0-gate a source-matched signature for the launched kernels, their data paths and B200 resource bounds before M1 trials use that foundation.
- **Trigger condition** — D0.1 first passes the full local correctness judge. Scope the frozen runner to each route in the Worked Example, including the official coverage gap, and correlate each ordered launch to the cubin from that specialization.
- **Cost** — A workload-scoped launch and correctness probe plus local and SM100 compiled artifacts. Record source hash, workload ID, target, specialization, launch geometry, static and dynamic shared bytes, local sectors, register allocation and peak live GPRs. Check concurrent CTA residency and scratch against the B200 limits.
- **Depends on** — ⇐ D0.1.

| Route | Current-run contract to certify |
|---|---|
| Direct short | One CTA owns an active query row and query head. Page IDs resolve before their K/V addresses. Keep FP32 score, normalizer and value reductions CTA-local, with collective scratch released after its consumer. |
| Grouped fused | The isolated-query coverage case uses the grouped path. Each CTA owns a query tile and KV head group. BF16 score and value operands use FP32 accumulators. Carry the online maximum, denominator and numerator through the KV loop. Record the prologue and per-trip issue and wait order, the target tile of each wait, and the fragments live alongside that state. |
| Split producer and merge | Keep the split and unsplit work in the capped producer grid. Producer CTAs own disjoint partial records for split requests and finish unsplit rows directly. Merge consumes only valid FP32 partial records, rebases to the common maximum and writes the normalized outputs. Verify the handoff with a change to a contribution across a partition boundary. |
| Empty prefix | Separate CTA work inside the primary launch owns the empty rows. Exercise full, mixed and tail tiles with prefilled outputs. The current reference uses masked global stores for both outputs. Inspect the store branch for destination masks and record its access atoms. |

| Current shared buffer and consumer | Observed use [MEASURED, current-run TTGIR and SASS in Worked Example] and falsification |
|---|---|
| Grouped Q → score dot | [SOURCE: smem] Vector STS → matrix LDSM. The CTA stages Q once and reuses it across its KV trips. Reloading Q from global on each trip would break that reuse. |
| Grouped page IDs → next K/V addresses | [SOURCE: smem] Async LDGSTS → LDS. Consume the staged IDs only after their wait. Same-trip serial index loads in steady state would break the lookahead. |
| Grouped K and V → respective dots | [SOURCE: smem] Async vector LDGSTS → LDSM for K and transposed LDSM for V. Both stages are owned by the consuming trip. An early overwrite would break operand ownership. |
| Narrowed score probabilities → value dot | [SOURCE: smem] The score and value operands share logical row ownership and have different compiled lane layouts. Convert the probabilities to BF16 and exchange them through matrix STSM → LDSM. A direct fragment alias would require a matching lane layout. A global temporary would break CTA locality. |
| Compiler collective and conversion scratch → reductions or output layout | [SOURCE: smem] STS → LDS or LDSM, as selected by the actual specialization. Lifetime ends at the consuming collective or conversion. Any global exchange outside the split partial ABI would break CTA locality. |

- **Measured schedule** — [MEASURED, current-run TTGIR and SASS in Worked Example] The grouped specializations show the same cooperating warps running the dots and normalization. The prologue issues and waits for the first ID batch, then issues current K/V and the next ID batch before the first loop-entry wait. Each subsequent loop-entry wait retires current K/V and next IDs issued on the preceding trip. The score segment holds Q/K fragments and logits with the running row state. The softmax/value segment narrows the probabilities, ending the FP32 probability live range, and exchanges them into the value dot with V and the running state. Refill uses the ready IDs to issue the next K/V and then following IDs, while the row state remains live. Drain outstanding copies before shared buffers are reclaimed. Use the matched whole-function live-GPR peaks as conservative segment bounds [ESTIMATE, bounds from measured disassembly].

- **Evidence ruling** — Use the current-run rows for closure and the archived D0.1 specializations for comparison. Trace each realized shared allocation to its consumer and record its write and read atoms in the probe. Pair the grouped issue/wait transcription with the coexisting fragments and conservative live-GPR bounds for supply/score, softmax/value and refill/exit. Check the exported SM100 lowering separately. Archived descriptor-store and isolated-query launch alternatives are [ESTIMATE] candidates for this tree and require a measured price to reopen. A missing or mismatched current-run observation leaves the gate open.

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain `PROBE PASS max_diff=n/a` on the delivery tree by compiling and launching each current route and enabled empty-prefix store form in the Worked Example. Mount each high-risk launch mechanism with its own smoke. File the closing exam as its own `M0-gate` row.
- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge on every workload for both outputs. Probe exact empty-row values from nonzero destination sentinels. To check split merge ownership, replace a logical page contribution with a page from a different partition and compare the fully visible query row with the definition before and after the change.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] Require the D0.2 probe on the gate tree. Match the ordered per-call launch count, grid and block dimensions in the current-run Worked Example rows. Each launch must fit its measured static plus dynamic shared ceiling with zero local load and store sectors. Record compiled registers for the effective B200 residency check.
- [ ] **Mechanism-verification line — indirect feed** [VERIFY: ncu-direct] Require each direct or grouped producer's stall_long_sb at or below its current-run matched Worked Example ceiling. This band catches excess dependency waiting and allows run-to-run noise. A miss prompts inspection of the index issue and wait target before M0 closes.
- [ ] **Mechanism-verification line — CTA-local exchange and split ownership** [VERIFY: correctness] Require a workload-scoped GPU probe verdict on the gate tree for empty-row destinations, active-row protection and split producer-to-merge continuity. Attach the matching compiled access-atom, issue-order and live-set observations described in D0.2. Admit M1 after the current-run certificate passes M0-gate.
- [ ] **Timing record** — Record complete coverage and the device-window group geomean against §0's [MEASURED] board baseline. Close M0 when smoke, correctness, and the mechanism and resource checks pass.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record the passing line and its [MEASURED, job] evidence. |
| N/A | Remove a preset line only when runtime evidence establishes structural inapplicability. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response to this phase's levers with an explanation, and a named later gate with a falsifiable receiving change. Correctness and structural conformance are rigid. This phase has no receiving gate. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and reachability counter-proof in §6. The final structural gate resolves all applicable lines. |

### M1 — Route-local latency trials

- **Goal** — Reduce wide-empty-store, short-attention and grouped-feed latency on the M0 topology. Apply each trial when its mechanism and trigger are present on the D0.2-certified tree. The descriptor-dependent trial requires a measured descriptor route on that tree. Evaluate in the listed priority order and use an independent correctness-tested commit for each applicable trial.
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

#### D1.4 — Certify D0.1 on the official coverage gaps [VERIFY: ncu-direct]

- **Action** — Record a workload-matched topology certificate for the existing isolated-query and empty-prefix routes, and replay them with the frozen official B200 judge and timing protocol.
- **Purpose** — Identify whether a missing official workload fails during specialization or launch, during output validation, or during collection of the device timing window. Use the measured ownership, access paths and launch footprint to distinguish those cases.
- **Trigger condition** — Prioritize the isolated-query failure in Worked Example D1.4, then the grouped wide-empty and direct short narrow-empty failures. Start with the highest-scoring incomplete source and compare the latest completed empty-store trial and the pending isolated-query source. While the official job runs, collect the two empty-route comparisons independently.
- **Cost** — Scope the same card and seed to each case for local diagnostics. Match source hash, dtype, strides, pointer alignment, specialization, stream and ordered launch list. Account for compiled static and dynamic shared space, register allocation granularity, concurrent CTA residency, TMEM and live working sets against the B200 limits. Record zero local load and store sectors where the matched reference has zero. The official check retains the full workload group.
- **Depends on** — ⇐ D0.1.

| Route | Topology contract and falsification |
|---|---|
| Isolated query | [SYNC: none] [PHASE: none] [GATHER: serial] The delivered specialization launches a single CTA grid. Each CTA owns a disjoint set of query heads sharing a KV head and writes both destinations directly. Each page-ID load supplies its trip's predicated K/V addresses. Lane and CTA parallelism cover the indirect-load latency. Keep the FP32 row maximum, denominator and output numerator resident across page tiles. The score segment holds Q/K and scores, the normalization segment holds scores and transient weights, and the value segment holds weights and the current V contribution alongside the running state. The next trip reuses the CTA's collective scratch after its consumers. [SOURCE: smem] The measured scalar path uses CTA-local Q layout and reduction exchanges through STS → LDS and warp shuffles. Record the live-GPR peak as a conservative segment cap. An additional launch, a global partial, a nonzero spill reading or a value write by a second owner falsifies the direct route. The matched grouped reference uses the BF16 tensor path and its shared probability exchange, as documented in D0.1. |
| Grouped wide empty | Active CTAs retain the grouped data path in D0.1. Separate tiles within the same primary grid own the empty rows. [SOURCE: smem] The descriptor branch stages a wholly empty output tile through STS.128 → UTMASTG. Mixed and tail tiles keep the destination masks. The masked-store trial removes this staging path and writes O and LSE through predicated STG. A write to an active or out-of-range row falsifies either store contract. |
| Direct short narrow empty | Active CTAs retain the short reduction. Disjoint work in the primary grid writes the empty rows through predicated global stores to O and LSE. This shape exercises the pointer-store branch on all compared sources. An extra launch, a bulk descriptor store on this specialization or a sentinel remaining on an empty row falsifies its contract. |

- **Evidence ruling** — Use the Worked Example D1.4 rows as the source-matched comparison. Attach SASS and compile-only SM100 lowering to the workload-scoped probe. Record the official result and the earliest failing stage supported by the replay or the returned error detail. The receipt, GB300 launches and compile-only SM100 evidence establish separate facts. Require official full coverage before selecting a B200 winner.
- **Candidate if a coverage error recurs** — [ESTIMATE, the two empty cases share CTA-local row classification and use different store forms] Once a source-matched fault implicates the empty branch or its launch, run an isolation trial that gives only empty-row ownership to a separate stride-aware masked writer. Preserve the active launch path and both destination contracts. The isolation trial allows one additional launch on affected input regimes, with no device workspace or TMEM for the writer. If the same failure persists or the trace fails outside the empty branch, discard this hypothesis. Adopting a changed launch topology requires a measured reopen price and ranking by full-coverage official B200 SOL.

### M1 Gate

- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge for both outputs on all workloads. Record the measurement for each independent candidate and file `M1-gate` as its own row on the selected tree.
- [ ] **Mechanism-verification line — empty-store classification** [VERIFY: correctness] Require a GPU probe verdict over fully empty, mixed and tail tiles with prefilled destinations. Pass the mechanism check when matched SM100 lowering shows the classification reduction from unmodified M0 is gone [ESTIMATE, D1.1 boundary identity] and retains the descriptor store and boundary masks.
- [ ] **Mechanism-verification line — singleton normalization** [VERIFY: correctness] Require a GPU probe verdict for selected-page V and scaled-score LSE, including an empty-row and a multi-key control. Pass the mechanism check when matched SM100 lowering shows the singleton normalization exponentiation is gone and the QK score reduction remains [ESTIMATE, D1.2 identity and the M0 short-path capture in the Worked Example].
- [ ] **Mechanism-verification line — grouped-feed depth** [VERIFY: ncu-direct] Require a workload-scoped probe verdict against the matched M0 specialization. The proposed setting must change realized depth by at least one stage or outstanding wait-group slot [ESTIMATE, one requested stage step]. Verify that issue and wait targets retain the prefetch order and cover each consumer. Attach SM100 lowering, check the residency and spill bounds from D1.3, and record `stall_long_sb` for diagnosis. Apply the expressibility ladder when the compiled depth is unchanged.
- [ ] **Mechanism-verification line — D0.1 coverage topology** [VERIFY: ncu-direct] Obtain a workload-scoped launch and correctness probe verdict for the selected tree. Compare the ordered launch count, grid and block dimensions and summed shared bytes with the matched D1.4 readings in the Worked Example. The isolated path retains one direct launch and CTA-local state. The two empty cases retain one primary launch each, with zero local load and store sectors. Check both empty-row sentinels and the active outputs. File source-matched SASS and SM100 compiler resource observations with the report. The official B200 line adjudicates timed coverage of these workloads.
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
| Archived direct and grouped routing | [ESTIMATE, checked-in route settings] The short path covers at most 4 total page indices. The isolated-query route uses one CTA per query head for one request with one query and 5–64 pages, with a 64-page tile, 4 warps, and 1 compiler stage in the current repair. The grouped tile is 4 query rows by 4 query heads, 128 channels and 4 warps. The K/V tile is 32 for general fused work and the long producer's unsplit branch, and 64 for the small-query fused and split-partition branches. |
| Long, merge and empty-store settings | [ESTIMATE, checked-in route settings] Long dispatch starts at 512 total indices with a qualified effective SM count. A request with 1–16 active rows and at least 512 KV tokens is eligible for 128-token parts. Globally cap split capacity and the persistent active CTA grid by the effective SM count. Empty-store CTAs are separate from that active grid. The partial record packs the 128-channel numerator, maximum and denominator into a stride of 132 FP32 elements. For wl37, the starting capacity is 20 parts × 17 requests × 16 active-row slots × 32 heads × 132 FP32 elements, or 91,914,240 bytes before allocator overhead. The producer has 144 active CTAs and 870 empty-store CTAs. Empty stores group 1 row below 512 total queries and 4 rows otherwise. Locally apply `FK_TARGET_SMS=148` clamped to the real device count [ESTIMATE, `prior/HARDWARE.md`]. |
| Archived grouped staging and liveness | [MEASURED, job 1795797964, same cubins] The initial compiler lowering stages one K tile and one V tile plus one tile of page IDs with lookahead of one tile. The route table gives the whole-function live-GPR peaks. These upper-bound the segmented working sets. The probability exchange uses STSM.16.M88 matrix shared stores and LDSM reloads. Stage settings are starting values within this topology. |
| Official coverage gap | [MEASURED, `prior/B200_CAMPAIGN.json` and frozen card] Submission 106734 timed 37 of 38 workloads. The missing UUID `25f2945c-c282-47a9-ac12-bbc702a218f4` is `wl1`, with 1 query row and 34 page indices. The reported partial score is 0.955312, the public B200 leader is 0.996676, and the campaign has no confirmed complete B200 score. |
| M1 official gate | Require SOL ≥ 0.996676 over 38/38 correctly timed workloads [MEASURED, public B200 leader in `prior/B200_CAMPAIGN.json` and coverage from the frozen card]. For each workload use the official score with its own frozen `T_b` and `T_SOL` from `eval/leaderboard/problem.json`. Submission 107410 is queued without a described change [MEASURED, campaign ledger]. |
| D1.1 empty-store cases | [MEASURED, `prior/baseline-b200.json`, older collection 106084] `wl16` and `wl25` took 24.496 µs and 16.992 µs, respectively. [ESTIMATE, frozen offsets and M0 tile width] Their single requests have 16,381 and 10,446 empty rows, respectively. Both have a boundary tile and `wl25` also has a partial output tail. |
| D1.2 singleton case | [ESTIMATE, frozen offsets] `wl0` has one visible key on its last query row and 33 empty rows. [MEASURED, archived prior-run `wl0` lowering below] The short route has one `MUFU.EX2` for normalization. Use `wl4` for a multi-key short-path control [ESTIMATE, frozen offsets]. |
| D1.3 grouped-feed cases and bounds | [MEASURED, older collection 106084] `wl31` scored 0.967862. [ESTIMATE, frozen offsets and M0 tiles] Each of its requests has at most 3 keys versus a 32-key consumer tile, so use it as a single-trip control. In `wl37`, the request with 2,509 keys has full 128-key split parts consumed in two 64-key trips. Compare requested `num_stages=2` [ESTIMATE, two-trip bound] with `num_stages=3` [MEASURED, M0 `wl37` producer metadata]. Apply the trial to that split producer with its existing four warps and tile sizes. The M0 footprint permits 3 CTAs per SM [ESTIMATE, 128 threads × 168 registers, 39,168 shared bytes per CTA, and zero TMEM from the captured allocation]. To preserve this residency, the trial has a shared ceiling of 76 KiB/CTA with opt-in, or 48 KiB without it [ESTIMATE, B200 shared limits], subject to the stricter compiled residency limits in `prior/HARDWARE.md`. |

### Current-run D0.2 topology reference

- [MEASURED, current run, locked GB300 card runner] Commit `888ef69a826db539c48d01f9f8de09b2393f09b3`, source SHA-256 `5925f4899aebc7eeb0bec00d69ed12e8068895c85d7f74f5704121ec5f575c85`. The scoped launch CSVs, executed cubins, TTGIR and SASS liveness are under `/tmp/rsi-fb-015-204915-d01.WYQmx0zb`. This capture uses `FK_TARGET_SMS=148` and matches the source that passed the frozen local judge over all 38 workloads [MEASURED, job 1795814163]. Submission 107671 is pending in the live B200 feedback for that source [MEASURED, submission receipt].
- [MEASURED, current-run `verify.log`] The sentinel and split-boundary probe returned `PROBE PASS max_diff=n/a` on all eight scoped workloads. The probe observed exact empty-row outputs and checked active outputs against the definition. Replacing the page at the first split boundary on `wl37` changed its fully visible output row and matched the definition.
- [MEASURED, current-run TTGIR and SASS] The grouped specializations use `HMMA.16816.F32.BF16`, one staged Q tile, one K and one V tile, and one page-ID batch that looks ahead one trip. The scored probability tile moves through the BF16 STSM/LDSM exchange. The empty branches use predicated global `STG` for O and LSE. For the wide-store controls, O uses `STG.E.128`. The narrow and wide empty branches share their launch with active work.
- [MEASURED, compile-only SM100 check, `export.log`] The full-card cache yielded 33 distinct launch specializations and each compiled for SM100. The grouped paths retained the BF16 HMMA and the shared probability handoff. The exported wide empty paths retained masked global stores. Maximum compiled dynamic shared allocation was 39,168 bytes, with zero compiled TMEM and zero local stack allocation. The split producer used 168 registers per thread and the isolated-query grouped specialization used 123. At their compiled block widths, the register and shared budgets permit at most 3 split-producer CTAs and 4 isolated-query grouped CTAs per B200 SM [ESTIMATE, register allocation rounded to the compiler allocation granularity and concurrent shared use checked]. These observations inform B200 resource accounting. Official B200 coverage and performance are still pending.

The current-run rows are [MEASURED, scoped GB300 launch CSV and corresponding cubin liveness]. Shared bytes are the M0 ceilings for the matched launches. Each launch measured zero local load and store sectors. The long-scoreboard ceilings use the measured ratio × 1.25 [ESTIMATE, policy §9]. The producer ceilings catch increased feed waiting and allow the reference band. The merge reading is diagnostic.

| Workload and route | Ordered launch | Grid × block | Static + dynamic shared bytes per CTA | Allocated registers per thread / peak live GPRs | stall_long_sb measured → ceiling |
|---|---|---|---:|---:|---:|
| wl0, short and narrow empty | 1. `_fused` | (66, 1, 1) × (128, 1, 1) | 0 + 512 | 32 / 30 | 15.87 → 19.8375 |
| wl1, isolated query, grouped fused | 1. `_fused` | (9, 1, 1) × (128, 1, 1) | 0 + 39,168 | 123 / 110 | 2.69 → 3.3625 |
| wl8, grouped fused and wide empty | 1. `_fused` | (1569, 1, 1) × (128, 1, 1) | 0 + 21,632 | 91 / 84 | 8.25 → 10.3125 |
| wl12, grouped fused and wide empty | 1. `_fused` | (482, 1, 1) × (128, 1, 1) | 0 + 21,632 | 96 / 89 | 7.19 → 8.9875 |
| wl16, short and wide empty | 1. `_fused` | (4192, 1, 1) × (128, 1, 1) | 0 + 1,024 | 32 / 27 | 18.21 → 22.7625 |
| wl24, grouped fused and wide empty | 1. `_fused` | (2281, 1, 1) × (128, 1, 1) | 0 + 21,632 | 96 / 90 | 5.81 → 7.2625 |
| wl25, short and wide empty tail | 1. `_fused` | (2644, 1, 1) × (128, 1, 1) | 0 + 512 | 32 / 30 | 22.51 → 28.1375 |
| wl37, split producer with empty CTAs | 1. `_long` | (1014, 1, 1) × (128, 1, 1) | 0 + 39,168 | 168 / 152 | 4.68 → 5.8500 |
| wl37, split merge | 2. `_join` | (17, 32, 1) × (128, 1, 1) | 0 + 2,048 | 48 / 45 | 36.82 (diagnostic) |

### Archived same-card comparison

- **Archived prior-run topology reference** — [MEASURED, locked GB300 workload-scoped capture] Source e63aab13ef9bac1f27f4a0eb67fe9b3f159b9fb3, kernel SHA-256 5fa30b61b5727ae2d54ddd1afb45918d8dd316932e98dac540b5f43694a55f91. NCU CSV, executed-specialization cubins, compiled IR and nvdisasm liveness are in /tmp/rsi-015-d01-reference.wRnUoyMr. The frozen runner used SM 1500 MHz, memory 3996 MHz and FK_TARGET_SMS=148. Job 1795807996 independently confirms the short launch footprint on the same source.
- **Archived corroboration** — [MEASURED, job 1795797964] The byte-matched tracked seed for the unchanged routes and its compiled artifact capture are in the configured reference history. The current isolated-query probe supplies its own footprint.

The archived rows below label per-call launches in the stated order. The shared bytes describe those archived specializations. All listed launches measured zero local load and store sectors. The register and liveness columns are observations for resource accounting. The producer ceilings use the measured raw NCU long-scoreboard ratio times 1.25 [ESTIMATE, policy §9]. The merge reads FP32 partials and its long-scoreboard ratio is diagnostic.

| Workload and route | Launch order, grid × block dimensions | Static + dynamic shared bytes per CTA | Allocated registers per thread / peak live GPRs | stall_long_sb measured → ceiling |
|---|---|---:|---:|---:|
| wl0 direct short and narrow empty store | [MEASURED, archived prior-run wl0.csv and cubin] Primary, (66, 1, 1) × (128, 1, 1) | 0 + 512 | 32 / 30 | 20.22 → 25.275 [ESTIMATE] |
| wl1 isolated-query direct | [MEASURED, archived prior-run wl1.csv and cubin] Primary, (32, 1, 1) × (128, 1, 1) | 0 + 2,048 | 56 / 50 | 8.35 → 10.4375 [ESTIMATE] |
| wl8 grouped fused and wide empty store | [MEASURED, archived prior-run wl8.csv and cubin] Primary, (1569, 1, 1) × (128, 1, 1) | 0 + 32,768 | 91 / 84 | 12.68 → 15.85 [ESTIMATE] |
| wl37 split producer | [MEASURED, archived prior-run wl37.csv and cubin] First, (1014, 1, 1) × (128, 1, 1) | 0 + 39,168 | 168 / 152 | 6.53 → 8.1625 [ESTIMATE] |
| wl37 split merge | [MEASURED, archived prior-run wl37.csv and cubin] Second, (17, 32, 1) × (128, 1, 1) | 0 + 2,048 | 48 / 45 | 37.20 [MEASURED, diagnostic] |

### D1.4 matched topology and B200 replay cases

The earlier D0.2 capture documents its archived source tree. The observations below identify the active D0.1 tree and both official comparison sources by hash.

| Replay priority | Official evidence and frozen shape |
|---|---|
| Isolated query | [MEASURED, official B200 submission 106734 and frozen card] 0.955312 SOL, 37/38 timed. `wl1` (`25f2945c-c282-47a9-ac12-bbc702a218f4`) returned `RUNTIME_ERROR`. It has 1 request, 1 query row, 34 logical page IDs and 51 physical pages. The delivered path covers a single request and query with 5–64 page IDs, assigns 2 query heads per CTA and uses a 32-page tile on this case [ESTIMATE, checked-in configuration]. The second trip includes 2 valid pages. Submission 107750 carries that repair and is running in the injected campaign feedback [MEASURED, submission receipt]. |
| Grouped wide empty | [MEASURED, official B200 submission 107671 and frozen card] 0.92861 SOL, 36/38 timed. `wl8` (`cb90a0b7-c882-4866-bb26-844316d0c27f`) returned `RUNTIME_ERROR`. It has 30 requests, 4,803 queries, 66 logical page IDs and 111,721 physical pages. The matched probe found 4,737 empty and 66 active rows. |
| Direct short narrow empty | [MEASURED, official B200 submission 107671 and frozen card] `wl18` (`69d78884-3306-4c00-8cfb-24607b27b1c5`) returned `RUNTIME_ERROR`. It has 1 request, 398 queries, 3 logical page IDs and 14,547 physical pages. The matched probe found 395 empty and 3 active rows. |

- [MEASURED, locked GB300 replay under the frozen card runner, `/tmp/rsi-fb-015-232022-matched.5VOgD0`] The files `runner.log` and `*/wl*/launch.csv` tie each reading to the source, card seed and B200 SM cap. SHA-256 values are `de8dde4acf322a94165b4528f6ee68c64782eaa6fbc59e96cfc46b05c3bb79d3` for 106734, `5925f4899aebc7eeb0bec00d69ed12e8068895c85d7f74f5704121ec5f575c85` for 107671 and `2acfb55eb296b443418a5ed522756fdfcf33faab406a511d10006dce1c2f0215` for 107750 (D0.1 commit `8e71e99482f986caf4c614c774380ae7b707c4ac`).
- [MEASURED, scoped GPU probe] Each source passed the card's output comparison and the exact empty-row sentinel checks on all three cases. The query and O tensors were BF16 with element strides `(4096, 128, 1)`. K and V were BF16 with strides `(1024, 1024, 128, 1)`. LSE was FP32 with strides `(32, 1)`. The int32 offsets and IDs had unit stride. All observed tensor pointers were 16-byte aligned. On official replay record the actual strides, pointer alignment, route and any runtime prerequisite that differs.
- [MEASURED, local job 1795821914] The delivered D0.1 tree passed the full 38-workload local correctness run. This reading establishes local coverage. The official B200 leader remains 0.996676 and the injected campaign feedback has no confirmed full-coverage result [MEASURED, official campaign data].

All launch rows are [MEASURED, scoped GB300 CSV and matching cubin disassembly]. One launch was observed per call with a block of (128, 1, 1), zero static shared bytes in the launch metrics and zero local load and store sectors. The final column is an attribution reading.

| Source | Workload | Kernel and grid | Dynamic shared bytes per CTA | Compiled registers per thread / peak live GPRs | `stall_long_sb` |
|---|---|---|---:|---:|---:|
| 106734 seed | `wl1` | `_fused`, (9, 1, 1) | 39,168 | 123 / 110 | 2.92 |
| 107671 masked stores | `wl1` | `_fused`, (9, 1, 1) | 39,168 | 123 / 110 | 2.99 |
| 107750 two-head direct | `wl1` | `_single_query`, (16, 1, 1) | 4,096 | 156 / 138 | 1.07 |
| 106734 seed | `wl8` | `_fused`, (1569, 1, 1) | 32,768 | 91 / 84 | 13.13 |
| 107671 masked stores | `wl8` | `_fused`, (1569, 1, 1) | 21,632 | 91 / 84 | 7.59 |
| 107750 two-head direct | `wl8` | `_fused`, (1569, 1, 1) | 32,768 | 91 / 84 | 13.25 |
| 106734 seed | `wl18` | `_fused`, (494, 1, 1) | 1,024 | 32 / 27 | 19.75 |
| 107671 masked stores | `wl18` | `_fused`, (494, 1, 1) | 1,024 | 32 / 27 | 18.98 |
| 107750 two-head direct | `wl18` | `_fused`, (494, 1, 1) | 1,024 | 32 / 27 | 21.83 |

- [MEASURED, matching SASS and SM100 compile-only export] On `wl1`, the seed and masked-store sources have identical local instruction streams with BF16 `HMMA.16816.F32.BF16`. The direct specialization uses FP32 arithmetic and reductions with masked global gathers and two-output stores. On `wl8`, the delivered tree and seed have identical local instruction streams with the grouped BF16 dot and `UTMASTG.2D` empty store. The masked-store trial retains the grouped dot and replaces the bulk empty store with predicated global stores. On `wl18`, all three local instruction streams are identical and use pointer stores without `UTMASTG`. The empty failures therefore warrant independent replay of both store forms and their launch and timing prerequisites.
- [MEASURED, `scoped-export.log` and `current-export.log`] All nine scoped cubins and all 33 cached full-card specializations of D0.1 cross-compiled to SM100. The exported D0.1 cubins use zero TMEM and have at most 39,168 bytes of compiler-reported dynamic shared allocation. The scoped D0.1 cubins have no local stack allocation. For the exported isolated, grouped-wide and narrow-empty specializations, respectively, the observed register counts are 167, 91 and 32. Apply the B200 limits including compiler allocation granularity. [ESTIMATE, register, warp and shared ceilings from `prior/HARDWARE.md`] The corresponding aggregate resource ceilings are 3, 5 and 16 resident CTAs per SM, subject to stricter launch restrictions. A separately accounted 1,024-byte shared reservation from the cubin resource report would stay within the per-CTA and aggregate caps for these ceilings. These are resource bounds for replay. Current B200 coverage and score await the official result.
