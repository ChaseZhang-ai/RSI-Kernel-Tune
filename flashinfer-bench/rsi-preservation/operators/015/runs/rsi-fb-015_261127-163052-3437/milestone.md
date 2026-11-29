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

- Profileable topology reference — the checked-in seed `kernel.py` at `2c163f8` (the same bytes as `prior/submission.py`) for its short, grouped and split routes [MEASURED, job 1795797964]. The single-query repair already present at `05f04e6` supplies that route's reference footprint [MEASURED, job 1795797992]. Both captures used the frozen card inputs on locked GB300 with the B200 SM cap. The configured board baseline anchors the device timing and official SOL comparisons.
- Evidence collection — match workload, kernel specialization, launch order and target in each NCU row and its corresponding cubin. The configured `T_b` archive contains timing and has empty kernel and NCU inventories. The loop disables automatic NCU and the per-iteration SASS census, so use an explicit workload-scoped GPU probe for gate evidence and retain the disassembly in the probe report.

## 3. Decision details

### M0 — Fixed architecture and first runnable version

#### D0.1 — Commit the resource-topology contract [VERIFY: ncu-direct]

- **Action** — Freeze the route-specific launch structure, shared exchanges and accumulator residency of the profiled attention path.
- **Purpose** — Assign every output row to an owner and keep intermediate attention state local to its consumer except for the explicit split merge.
- **Trigger condition** — Apply before M0 closes. Select the reference row for the active ownership regime: empty prefix, direct short or isolated query, grouped unsplit, or grouped split and merge. The Worked Example gives the matching frozen inputs and settings.
- **Cost** — The grouped path spends shared memory on operand staging and the probability exchange. FP32 row state occupies registers across tiles. The split path adds device scratch and an ordered merge launch. Price residency with the compiled static plus dynamic footprint and target allocation granularity.
- **Depends on** — None.

| Topology item | Contract and evidence |
|---|---|
| Kernel and CTA ownership | One primary launch includes disjoint empty-prefix store work and active-row work. Direct reductions assign an active row and head to a CTA. The grouped route assigns grouped query rows and a KV head to a CTA. The long route distributes owned partitions with a B200-capped active grid and issues one same-stream merge. Empty-prefix and unsplit rows are written by the primary launch. [MEASURED, jobs 1795797964 and 1795797992] |
| Precision and split ABI | Keep the running maximum, denominator and output numerator in FP32 across tiles. The direct route reduces in FP32. The grouped route uses BF16 operands, including the narrowed probability tile at the value dot, with FP32 accumulation. Split scratch is indexed by split, request, active query row and query head. Each owned entry contains the unnormalized FP32 numerator, base-two maximum and denominator. The merge masks unowned slots, rebases the valid partials to their common maximum and normalizes once. [MEASURED, job 1795797964, TTGIR and SASS] |
| CTA roles and indirect feed | [SYNC: none] [PHASE: none] The CTA's cooperating warps own both dots and the intervening softmax. Compiler-managed CTA synchronization protects local exchanges. The grouped route has [GATHER: prefetched] batched page IDs staged ahead of their use. Its issue order stages the next tile's IDs before the loop-entry wait that covers the current K/V and those next IDs. The direct routes have [GATHER: serial] page-to-address dependencies within their one-shot reduction, covered by lane and CTA parallelism. [MEASURED, jobs 1795797964 and 1795797992] |
| Issue sequence and wait targets | [MEASURED, job 1795797964, TTGIR and SASS] The grouped prologue stages and waits for the first tile's IDs, then issues its K/V copies and the following tile's IDs. In steady state the CTA waits on current K/V and next IDs issued in the preceding trip. The current score dot precedes the scalar softmax and probability exchange, then the value dot consumes that tile. The preceding trip's index transfer can run alongside the operand transfers, and the next K/V supply is built from those staged IDs after the current value dot. The sampled MMA is synchronous and uses no cross-role MMA wait. Drain outstanding copies before releasing the staging storage. |
| Segmented live set and register residency | [MEASURED, job 1795797964, TTGIR and SASS liveness] Keep the FP32 output numerator and row statistics resident across trips. The score segment adds the current Q/K fragments and the resulting logits. The softmax segment holds scores, row temporaries and next-page staging. Packing to BF16 ends the FP32 probability live range at the exchange. The value segment adds the packed probability and current V fragments, then releases them before the next dot pair. Q is shared-resident across trips and is reloaded as a dot fragment when consumed. Use the disassembly's peak live GPR count in the Worked Example as a conservative upper bound on the non-accumulator working set. If spill sectors appear, shorten temporary lifetimes first, then narrow the simultaneous address and operand fragments within this topology. Persistent spill or a changed consumer path sends the contract back to meta. |

**Intermediate consumption-path ledger and shared buffer inventory**

| Buffer and consumer | Ownership and ruling | Write → read atoms and falsification |
|---|---|---|
| Score MMA → softmax → value MMA probability operand | The accumulator and the value dot's A operand both use grouped query/head rows by KV columns. Their lane layouts differ in the captured lowering. [SOURCE: smem] The BF16 conversion goes through a tile-local exchange to the next dot. | [MEASURED, job 1795797964] Matrix shared store `STSM` → matrix shared load `LDSM`. A different exchange dependency in the compiled consumer falsifies this ruling. A global probability temporary violates it. |
| Q → score dot | CTA-local query tile reused across KV trips. [SOURCE: smem] | [MEASURED, job 1795797964] Vector shared store `STS.128` → `LDSM`. Falsify if repeated global query loads replace the shared reuse. |
| K and V → score and value dots, respectively | One current operand tile per consumer, staged by the cooperating CTA. [SOURCE: smem] | [MEASURED, job 1795797964] Async vector `LDGSTS` → `LDSM` for K and transposed `LDSM` for V. Check producer-to-consumer correspondence and the wait target. |
| Page IDs → grouped K/V address generation | A CTA-local batch of indices supplies both operand gathers. [SOURCE: smem] | [MEASURED, job 1795797964] Async `LDGSTS` → `LDS`. A compiled dependency that moves all ID loads to their consuming trip falsifies the lookahead. |
| Reduction and layout scratch → same-CTA scalar or epilogue consumers | Compiler-generated exchange in the direct, grouped and merge paths. [SOURCE: smem] It has no cross-CTA lifetime. | [MEASURED, jobs 1795797964 and 1795797992] Shared `STS`/`LDS` families, including vector transfers and matrix loads for layout conversion where present. Account for it in launch shared bytes. Falsify if temporary state requires a global round trip outside the split ABI. |
| Full empty tile → descriptor output store | The wide empty-prefix specialization stages only a wholly empty tile. [SOURCE: smem] Partial tiles use masked stores. | [MEASURED, job 1795797964] Vector `STS.128` → `UTMASTG`. A descriptor store that can reach a mixed tile violates output ownership. |

### M0 Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain `PROBE PASS max_diff=n/a` on the delivery tree by compiling and launching the real short, isolated-query, grouped and split/merge routes and the enabled empty-prefix store forms. Mount each high-risk launch mechanism with its own smoke. File the closing exam as its own `M0-gate` row.
- [ ] **Correctness and coverage** [VERIFY: correctness] Pass the frozen judge on every workload for both outputs. Probe exact empty-row values from nonzero destination sentinels. To check split merge ownership, permute pages to move a distinguishable contribution across partitions and compare the fully visible query row with the definition before and after the change.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] On each Worked Example workload, match launch count, launch order, `block_size_dims` and `grid_size_dims`. Bound `smem_static + smem_dynamic` by the matched reference footprint. Record `regs_per_thread` and verify the target's aggregate residency limits using allocation granularity. Require `spill_ld_sectors = spill_st_sectors = 0` [MEASURED, jobs 1795797964 and 1795797992].
- [ ] **Mechanism-verification line — indirect feed** [VERIFY: ncu-direct] Check the matching primary launch's `stall_long_sb` against the per-workload ceiling in the Worked Example. The band allows cross-job measurement noise and catches excess scoreboard waiting. A miss requires checking index and operand issue placement before closing M0 [MEASURED, jobs 1795797964 and 1795797992].
- [ ] **Shared probability exchange** [VERIFY: correctness] Obtain a GPU probe verdict on the compiled grouped and split specializations. Trace the narrowed probability tile through CTA-local staging into the value dot and confirm both outputs with the frozen judge. Attach SASS access-atom and schedule observations to the probe report.
- [ ] **Timing record** — Record the group geomean and complete workload coverage in the card's device window, with the board timing reference in §0. M0 closes on smoke, correctness and architecture conformance.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record the passing line and its [MEASURED, job] evidence. |
| N/A | Remove a preset line only when runtime evidence establishes structural inapplicability. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response to this phase's levers with an explanation, and a named later gate with a falsifiable receiving change. Correctness and structural conformance are rigid. This phase has no receiving gate. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and reachability counter-proof in §6. The final structural gate resolves all applicable lines. |

## 4. Known dead ends

| Evidence | Scope |
|---|---|
| [MEASURED, `prior/B200_CAMPAIGN.json`, submission 106734] The seed missed the isolated-query workload with a B200 runtime error. [MEASURED, job 1795797319] Local memcheck completed on that seed route. [MEASURED, job 1795797497] The direct-reduction repair passed the local full-card run. | Preserve the repair as the isolated-query reference route. Official B200 coverage for the repaired source remains open. |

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
| Direct and grouped routing | [ESTIMATE, checked-in route settings] The short path covers at most 4 total page indices. The current isolated-query route uses one CTA per head for one request with one query and 5–64 pages, padding the page extent to a power of two. The grouped tile is 4 query rows by 4 query heads, 128 channels and 4 warps. K/V tile width is 32 for general fused work and 64 for the small-query fused or split partition route. |
| Long, merge and empty-store settings | [ESTIMATE, checked-in route settings] Long dispatch starts at 512 total indices with a qualified effective SM count. A request with at most 16 active rows and at least 512 KV tokens is eligible for 128-token parts. The partial record packs the 128-channel numerator, maximum and denominator into a stride of 132 FP32 elements. Empty stores group 1 row below 512 total queries and 4 rows otherwise. Locally apply `FK_TARGET_SMS=148` clamped to the real device count [ESTIMATE, `prior/HARDWARE.md`]. |
| Grouped staging and liveness | [MEASURED, job 1795797964, same cubins] The initial compiler lowering stages one K tile and one V tile plus one tile of page IDs with lookahead of one tile. The whole-function peaks from `nvdisasm` are 84 live GPRs per thread for the grouped fused kernel and 152 for the long producer. The probability exchange lowers to `STSM.16.M88.2` for the narrower tile and `STSM.16.M88.4` for the wider tile, then `LDSM` on both. Stage settings are starting values within this topology. |
| Official coverage gap | [MEASURED, `prior/B200_CAMPAIGN.json` and frozen card] Submission 106734 timed 37 of 38 workloads. The missing UUID `25f2945c-c282-47a9-ac12-bbc702a218f4` is `wl1`, with 1 query row and 34 page indices. The reported partial score is 0.955312, the public B200 leader is 0.996676, and the campaign has no confirmed complete B200 score. |

Same-workload launch ceilings apply to the shape and route named in each row. The last column is the measured primary-launch `stall_long_sb` multiplied by the policy's 1.25 noise allowance [ESTIMATE, policy §9]. Zero local load and store sectors were measured for all listed launches. The compiler register counts are observations.

| Workload and route | Job evidence | Grid × block dimensions | Static + dynamic shared bytes per CTA | Observed registers per thread | `stall_long_sb` measured → ceiling |
|---|---|---|---:|---:|---:|
| `wl0` short plus empty prefix | [MEASURED, job 1795797964] | (66, 1, 1) × (128, 1, 1) | 0 + 512 | 32 | 16.71 → 20.8875 [ESTIMATE] |
| `wl1` isolated-query direct repair | [MEASURED, job 1795797992] | (32, 1, 1) × (256, 1, 1) | 0 + 8,192 | 107 | 3.02 → 3.775 [ESTIMATE] |
| `wl8` grouped fused plus wide empty store | [MEASURED, job 1795797964] | (1569, 1, 1) × (128, 1, 1) | 0 + 32,768 | 91 | 12.23 → 15.2875 [ESTIMATE] |
| `wl37` split producer | [MEASURED, job 1795797964] | (1014, 1, 1) × (128, 1, 1) | 0 + 39,168 | 168 | 6.65 → 8.3125 [ESTIMATE] |
| `wl37` same-stream merge | [MEASURED, job 1795797964] | (17, 32, 1) × (128, 1, 1) | 0 + 2,048 | 48 | 36.84 [MEASURED, recorded for attribution] |
