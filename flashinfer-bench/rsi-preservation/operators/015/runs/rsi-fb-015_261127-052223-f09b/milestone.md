# rsi-fb-015 milestone

## 0. Problem statement and target

- Operator — batched causal grouped-query attention prefill over a paged BF16 K/V cache, with BF16 attention output and FP32 base-two log-sum-exp. Scope is the full frozen SOL-ExecBench workload group in `eval/leaderboard/problem.json`.
- Performance reference — board scoring baseline `T_b`, B200 group geomean **0.5467041419545887 ms** [MEASURED, `arch_baseline.json`], in the `cupti_kernel_span` device window. The frozen definition reference supplies the values for the equivalence judge in §5.
- Hardware and toolchain — develop on GB300 and validate on B200 using the pinned profiles in `prior/HARDWARE.md`. Query device capability and SM count for resource-sensitive launches. Cross-compile the portable Triton source for SM100 and validate the pinned B200 route on device.
- Stop line provenance — [ESTIMATE] configured device-window goal from `student/governor_ledger.jsonl`. Reachability is open and awaits a student evaluation.

target_ms: 0.0000641555
target_window: device

## 1. Problem contract (Math Spec)

- Frozen destination-passing entry — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. BF16 query has axes `[query token, query head, channel]`. BF16 K and V have axes `[physical page, page token, KV head, channel]`. The indptr and page-index arrays are int32 and `sm_scale` is float32.
- Each request owns the query interval from `qo_indptr` and the logical KV page interval from `kv_indptr`. The cache rows follow the page IDs in `kv_indices`. Query head `h` uses KV head `floor(h / heads_per_group)`.
- For a request with `Q` query rows and `K` KV tokens, local query row `i` sees the first `clamp(i + K - Q + 1, 0, K)` KV tokens. Let `s_j = sm_scale · dot(q_i, k_j)` over that visible prefix. The output is `sum_j exp(s_j) v_j / sum_j exp(s_j)`, rounded to BF16, and `lse` is `log2(sum_j exp(s_j))` in FP32. An empty visible prefix gives exact zero output and negative-infinite LSE.

## 2. Decision DAG + phase order

| Phase | Entry | Prerequisite | Closes with |
|---|---|---|---|
| M0 — Architecture and first runnable version | D0.1 | Frozen card and ABI | `M0-gate` |

- Reference evidence — `arch_baseline.json` supplies the measured device time and has an empty NCU and kernel inventory. `loop.toml` disables NCU and the Triton run lacks the iteration census. The gate uses a GPU probe for architecture and feed verification. The board reference does not run in the student timing job.
- Foundation evidence — the checked-in starter `kernel.py` matches `prior/submission.py` by SHA-256. Its route and ABI inform D0.1. `prior/SOURCES.json` records an unknown licence for the prior copy. `prior/baseline-b200.json` records incomplete timing activity, so the prior result cannot certify this gate.

## 3. Decision details

### M0 — Architecture and first runnable version

#### D0.1 — Establish the paged causal attention routes [VERIFY: correctness]

- **Action** — Deliver the starter's page-aware Triton architecture with disjoint empty-row and active-row ownership, a fused path for short and unsplit work, and split-KV partials with a stream-ordered merge for long, low-query work.
- **Purpose** — Keep empty rows off the K/V path, reuse each gathered K/V tile across its query-head group, and distribute long reductions when there are few active query tiles.
- **Trigger condition** — Start here on a fresh lineage. Use the card's request lengths and page count to select the regimes in the Worked Example. Derive each request's active suffix from its own indptr intervals.
- **Cost** — Request lookup and indirect K/V loads on the active path, CTA-local operand exchange and resident FP32 state on the tensor-core path, and FP32 scratch traffic plus a merge launch on the split route.
- **Depends on** — None.

| Foundation item | Contract |
|---|---|
| Work and ownership | Each request's empty prefix has dedicated work inside the first launch. Use rectangular stores where the full output tile is empty and the descriptor path is qualified for the target and address. Use masked pointer stores for mixed or tail tiles and when the descriptor path is unavailable. One CTA owns a grouped query tile and one KV head on the tensor-core path. In the long route, a bounded physical grid covers every logical tile or split by grid stride. |
| Numerical representation | Carry scores, the row maximum, the rescaled denominator, and the output numerator in FP32. Use base-two scores with the softmax scale converted on the host. The short route uses direct FP32 reductions. The grouped route uses BF16 Q/K/V and BF16 probabilities at the value-MMA boundary with FP32 accumulation. |
| Split producer → merge | The host allocates FP32 device scratch indexed by split, request, active query row, and query head. Each producer owns and writes its full logical record: unnormalized output numerator, base-two maximum, and denominator. Slots outside valid ownership remain uninitialized and the merge masks them. An empty valid partition contributes a neutral record. The same stream orders the merge after the producer. The merge rebases shard statistics to the common maximum, normalizes once, and writes the final outputs for split requests. Unsplit requests write both outputs in the first launch. |
| Operand and CTA roles | [SYNC: none] [PHASE: none] A CTA's cooperating warps perform both dots and the softmax in the same role. Shared staging and any waits are compiler-managed. The merge is ordered by the stream between kernels. |
| Indirect K/V feed | [GATHER: serial] Gather the current tile's page IDs in parallel within the CTA. Each lane's page-ID dependency precedes its K/V loads in that tile. Keep the query operand resident across KV tiles and reuse the page addresses across both operands. The long route amortizes latency across CTAs. |
| Issue sequence and live set | Source contract [ESTIMATE]. The score stage keeps the query operand, current K tile and FP32 running state. The softmax stage adds the current score tile and row statistics. Conversion ends the FP32 probability live range before the value dot. The value stage holds the narrowed probability tile, current V tile, and the rescaled numerator. The non-accumulator working set is bounded by one logical query fragment, the current operand fragments, and their current tile address and row vectors. Waits for compiler staging protect the consuming tile. Record the actual lowering, lookahead and any spills as build evidence. If spilling occurs, shorten temporary live ranges before asking meta to revisit the tile. |

**Intermediate consumption-path ledger**

| Producer → consumer | M/N ownership and path | Access and falsification |
|---|---|---|
| Score MMA → softmax → probability operand of the value MMA | Each probability row keeps its original grouped-query ownership and the KV dimension becomes the contraction axis. [SOURCE: smem] The starter's compiled probability fragment passes through CTA-local shared memory. Keep this exchange tile-local. | [MEASURED, starter cross-compile in stock Triton on SM103 and SM100] TTGIR shows a BF16 shared allocation and local read into the next dot. PTX shows shared stores and matrix loads as report evidence. A lowering with no shared exchange falsifies the physical ruling and goes to meta with the compilation evidence. An extra materialized global probability tensor violates the contract. |

- Shared memory inventory — compiler-managed Q/K/V operand staging and the probability exchange on tensor-core routes, plus short-lived output staging if the descriptor-store branch is selected. The probability buffer serves the ledger row above. Operand staging serves its respective dot, and output staging serves only the fully empty tile store. Inspect compiled resource use on both targets. The reference provides no wavefront or stall baseline for a numeric hardware-counter acceptance band.

### M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a `PROBE PASS max_diff=n/a` from the GPU on the delivery tree. Use real card inputs that exercise the short, grouped and split/merge specializations and each enabled empty-row store route. Every launched kernel must lower and complete. Submit the gate as a separate `M0-gate` row.
- [ ] **Whole-machine correctness** [VERIFY: correctness] The frozen judge passes every workload for both outputs under §5. On rows with empty visibility, verify exact zero and negative-infinite LSE from a nonzero/finite destination sentinel. Verify that covered rows and the split merge respond to changed input.
- [ ] **Mechanism-verification line — dispatch and split coverage** [VERIFY: correctness] In a GPU probe of the submitted entry point, count its launches and check against the route counts in the Worked Example. For a split query row that sees the entire request, permute the request's logical page order to move a distinguishable contribution between partitions. Match the definition on both outputs before and after the permutation. Require `PROBE PASS`. This catches missing work or a merge that reads only the first partition.
- [ ] **Mechanism-verification line — indirect page feed** [VERIFY: correctness] `stall_long_sb` is unavailable in the run. Use a GPU probe with distinct physical K/V pages and vary `kv_indices` at fixed Q and offsets. Require the selected row's two outputs to follow the definition and unchanged requests to retain their results. This checks data-dependent routing. Stall attribution remains unmeasured.
- [ ] **Architecture conformance — CTA-local exchange** [VERIFY: correctness] In the grouped and split GPU smoke specializations, use the compiled TTGIR to probe for the BF16 shared probability tile feeding the value dot. Require a probe verdict on that producer-to-consumer path. Keep PTX and SASS observations in the report.
- [ ] **Timing record** — Record one valid device-window reading for every workload and the group geomean against the board reference in §0. Preserve the timer's `device_window_basis`. Investigate missing activity separately from numerical or compile failures. M0 acceptance is correctness, smoke, and architecture conformance.

| Gate ruling | Required evidence |
|---|---|
| PASS | Record the passing line and its [MEASURED, job] evidence. |
| N/A | Remove a preset line only when runtime evidence reveals structural inapplicability. |
| DEFERRED | Requires [MEASURED] reference feasibility in the same resource envelope, [MEASURED] non-response to this phase's levers with a mechanism explanation, and a named later gate with a falsifiable receiving change. Correctness and structural completion are rigid. M0 is currently the only phase. |
| INFEASIBLE | Supply the metric-by-metric reference comparison and reachability counter-proof in §6. The final structural gate must close any deferred line or resolve it through this ruling. |

## 4. Known dead ends

None in the student trajectory. The run stopped before its first evaluation.

## 5. Global correctness / performance gate

- Equivalence judge — `eval/leaderboard.py` against the frozen definition and workload inputs. Per output, require the same shape and dtype and an element-match ratio of at least 0.99 under `abs_error ≤ 1e-2 + 1e-2 × abs(reference)` [ESTIMATE, frozen evaluator thresholds]. The workload flags allow paired negative infinities. Other nonfinite results fail.
- Timing — use the frozen single-call device window with the card's cache flush and board CUPTI basis. Both outputs are in scope and are preallocated for the student call. A missing workload reading leaves the group geomean incomplete. Check launch completion and activity collection before attributing a missing sample. The configured target in §0 is the driver stop line.

## 6. Rules

- Use the frozen `kernel.py` interface, `eval/`, `gpu_entry.sh`, and `window.toml`. In the build phase, deliveries are NEUTRAL and use compile or GPU probe self-checks. The separate gate row runs the whole-machine judge. After green, record each delivery's evaluation once and reuse the same-tree KEEP reading for notes-only rows. Keep the architecture and ABI fixed after the closing gate.
- For a multi-decision delivery, join the IDs with `+` and record shared resource budgets. A rejected bundle has one composite dead-end row. Retry its members independently or record the changed precondition for retrying the bundle. Mount each high-risk launch mechanism individually with a smoke certificate. If the same bundle fails a whole-machine check twice, unbundle it before retrying. Mark any temporary form `[PLACEHOLDER: <decision> → <real form>]` and ledger its restoration with `[RESTORED: <decision>]` before the gate can close.
- Mark reference readings and probe evidence [MEASURED] with their source. Mark proposed values [ESTIMATE] with their basis. For source-backed architecture values, cite the starter. Report new numbers for the target and timer that produced them.
- Read the working `kernel.py`, frozen card, `prior/`, this milestone and the selected `hw_kb/triton/` entries. Use public documentation for mechanisms in your own words and cite the source. Forbidden sources include oracle paths, sealed reference or hidden workload assets, and other agents' candidate trees. Reject deliveries containing copied oracle or online implementation code, prior code without a permitting licence, or edits to frozen evaluation inputs.
- INFEASIBLE requires a metric-by-metric reference comparison and a measured reachability counter-proof. A reference that meets the line in the same resource envelope supports continued work on that line. Only a meta diagnosis with `cause_class: INFEASIBLE`, reachability BLOCKED and `floor_opt > target × 1.20` can request a stop [ESTIMATE, policy threshold].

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
| Frozen axes | [ESTIMATE, card contract] 32 query heads, 8 KV heads, 4 query heads per KV head, head dimension 128, page size 1. The frozen group contains 38 workloads. |
| Grouped starting tile | [ESTIMATE, starter `kernel.py`] A tile groups 4 query rows and 4 heads into 16 MMA rows, with 128 channels and 4 warps per CTA. The regular key tile is 32, or 64 for at most 2 total query rows in fused dispatch and for split parts in long dispatch. One logical KV tile supplies one dot pair. Stock compiler staging defaults are starting settings. |
| Dispatch and merge | [ESTIMATE, starter `kernel.py`] With at most 4 total indices, the short path uses one active row and one query head per CTA. With fewer than 512 total indices the entry launches once. At 512 or more total indices it launches a producer and merge, splitting each request with at most 16 active rows and at least 512 KV tokens into 128-token parts. |
| Partial record | [ESTIMATE, starter ABI] FP32 numerator at offsets 0–127, maximum at 128, denominator at 129, stride 132 elements. The row axis has capacity 16. With 2,560 total indices the split capacity is 20, rounded to 32 lanes for the merge reduction with the excess masked. |
| Empty-store width | [ESTIMATE, starter `kernel.py`] Store work groups 1 query row below 512 total queries and 4 otherwise. The larger whole-empty output tile spans 128 consecutive head rows by 128 channels. |
| Smoke inputs | [MEASURED, frozen card and packed offsets] `wl0` has 34 query rows and 1 KV token, with 33 empty rows. `wl8` has 4,803 query rows and 66 indices and exercises grouped attention and large empty output tiles. `wl37` has 3,478 query rows and 2,560 indices, with a request of 1 query row and 2,509 KV tokens that exercises the split and merge. `wl5` and `wl8` have archived missing timing-activity records [MEASURED, `prior/baseline-b200.json`]. |
| Compile evidence | [MEASURED, stock Triton 3.6.0 compile-only of the checked-in starter] The representative masked short path, grouped path, descriptor-enabled long producer and merge lowered for SM103 and SM100. The sampled grouped and long specializations used `mma.sync`; the probability exchange appeared in TTGIR on both targets. This qualification covers lowering. Gate smoke and pinned B200 execution are pending. |
