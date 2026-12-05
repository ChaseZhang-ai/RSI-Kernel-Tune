# rsi-fb-015 milestone

## 0. Problem statement and target

Bring up the supplied Triton implementation of batched paged causal grouped-query attention prefill on B200 (SM100). The frozen workload group and per-workload constants are in `eval/leaderboard/problem.json` and summarized in the Worked Example.

target_ms: 0.0000641555
target_window: device

[ESTIMATE] The configured target in `task.toml` matches the rounded geometric mean of the card's model-based `t_sol_ms` entries. [MEASURED] The board scoring baseline T_b is 0.5467041419545887 ms across the same group (`arch_baseline.json`). The device window is the board's single-call CUPTI kernel span with a cold L2, under the card's clock lock. The eager definition supplies correctness values through `eval/leaderboard.py`. See `window.toml` for the timed inputs and outputs. Achievability is open.

## 1. Problem contract (Math Spec)

`run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the destination buffers in place.

| Argument | Shape and type |
|---|---|
| `q`, `output` | Token-major `[total_q, Hq, D]`, BF16 |
| `k_cache`, `v_cache` | Page-major `[num_pages, page_size, Hkv, D]`, BF16 |
| `qo_indptr`, `kv_indptr` | Per-request prefix offsets into query rows and the page-index vector, respectively, INT32 |
| `kv_indices` | Logical KV page order, INT32 |
| `sm_scale` | FP32 scalar |
| `lse` | `[total_q, Hq]`, FP32 |

For request lengths Q and K in tokens, query row r within the request sees logical keys j with `0 <= j < min(K, r + 1 + K - Q)`. K and V follow the request's page-index order. Query head h uses KV head `floor(h / (Hq / Hkv))`. For the visible keys, logits are scaled Q·K dot products. The output is the softmax-weighted sum of V, rounded to its destination type, and LSE is the base-two logarithm of the sum of exponentials of the logits. An empty visible set writes exact zero output and negative-infinity LSE.

## 2. Decision DAG + phase order

**M0 → M0-gate.** Establish destination passing and disjoint row ownership, then bring up the tiled attention path and its conditional merge on the existing tree.

- D0.1 → D0.2 → D0.3 → D0.4 → M0-gate.
- **Timing reference** [MEASURED] T_b in §0 anchors the group geomean report. Its NCU fields in `arch_baseline.json` are empty.
- **Architecture reference** [MEASURED, job 1796485890] The raw card NCU CSV profiles the supplied starting kernel on the default representative. The harness parser reports the launch footprint and direct `stall_long_sb` used below. [MEASURED, job 1796487610] The long representative log records the partial and merge launches in order. The post-exit collector's report-suffix mismatch leaves no usable stall dossier for the other representatives.

## 3. Decision details

### M0 — First runnable build

#### D0.1 Destination interface and work ownership [VERIFY: correctness]

- **Action** — Use the supplied `kernel.py` as the starting implementation and preserve the frozen entry point, routing on legal input shapes and request offsets.
- **Purpose** — Give the masked prefix and active suffix disjoint output ownership so each query row and head gets both destinations written.
- **Trigger condition** — Every call. Requests with no visible key use the empty-row contract, and an empty query tensor has no work.
- **Cost** — Offset decoding and bounded stores. Check the fully empty output tiles and the mixed or tail tiles independently, including descriptor-store launch coverage on the existing bulk-fill branch.
- **Depends on** — Frozen card ABI.

#### D0.2 Query-stationary paged attention [VERIFY: correctness]

- **Action** — Retain fused direct output for the short regime and query-stationary online attention for the regular regime, sharing each gathered KV tile across the query heads it serves.
- **Purpose** — Maintain stable softmax and use the same request-local page mapping for K and V while avoiding logits or probabilities in global scratch.
- **Trigger condition** — For active rows, use the direct reduction for the tiny page-count domain in the Worked Example and grouped tiled reduction elsewhere.
- **Cost** — The query tile, FP32 peak, denominator and weighted-value accumulator persist across key tiles. Page IDs for the current tile precede the dependent K/V addresses. The CTA carries the dependency and the scheduler can interleave independent CTAs. Keep BF16 operands on the grouped dot path and FP32 dot accumulation, row statistics and rescaling. The direct reduction uses FP32 arithmetic. Use the runtime scale in the base-two internal domain, consistent with the exported LSE.
- **Depends on** — ⇐ D0.1

[GATHER: serial] The dependency is within each current tile. Page IDs are read as a tile and reused for K and V, with no cross-trip index lookahead contract.

#### D0.3 Partition and merge ABI [VERIFY: correctness]

- **Action** — Retain the partial-and-merge route for the long-key dispatch and direct output for requests within that launch that require no partition.
- **Purpose** — Expose independent key partitions for requests with few active queries, then combine their contributions in the same normalization domain.
- **Trigger condition** — Use the starting dispatch and per-request thresholds in the Worked Example. Derive partition eligibility from the active query count and request-local key length.
- **Cost** — The split route adds a launch and FP32 global scratch indexed by partition, request, local active query and query head. Each written record contains the unnormalized value numerator, logit peak and denominator. The merge reads only valid records and rescales both numerator and denominator to the common maximum. A partition with no visible key contributes zero mass. Stream order makes the producer writes visible to the merge. The direct-output and empty-row branches own their destinations independently of merge.
- **Depends on** — ⇐ D0.2

#### D0.4 CTA topology and resource contract [VERIFY: ncu-direct]

- **Action** — Keep the starting CTA geometry and compiler-managed Triton operand lowering, with one cooperative thread team per CTA and no dedicated producer or second consumer team.
- **Purpose** — Freeze output ownership and the query-stationary working set before accepting the first correct build.
- **Trigger condition** — Every nonempty dispatch. Use the path-specific starting tiles in the Worked Example.
- **Cost** — The persistent working set contains Q and the row accumulators. The trip-local set holds the page addresses, operand fragments and scores through their consumers. The source-level sequence is page IDs and current K, score dot and row statistics, then current V and the value dot. Score liveness ends after formation of the BF16 probability operand. Each trip consumes its own KV tile and publishes its statistics before the next update. Stage settings, register allocation and operand layout conversions use the existing compiler defaults.
- **Depends on** — ⇐ D0.2, D0.3

[SYNC: none] Cooperative warps execute the CTA's supply and compute. The inter-kernel scratch handoff uses stream ordering.

[PHASE: none] There is one cooperative consumer team per CTA.

| Resource-topology item | Starting contract and evidence |
|---|---|
| Intermediate consumption-path ledger | No direct MMA-accumulator alias to another MMA operand is prescribed. The score dot's result is transformed by masking, row reductions and exponentiation into a new probability operand. Triton lowers that operand's layout conversion. The value accumulator stays local until final output or partition scratch. |
| Exchange-buffer inventory | No explicitly allocated CTA shared-memory exchange buffer. Compiler-managed transient storage is allowed. [MEASURED, job 1796485890] The short representative allocates dynamic shared memory even though there is no source-level shared buffer. Its allocation is diagnostic. The grouped dot's physical operand source and live register count are unverified. |
| Launch footprint | [MEASURED, jobs 1796485890 and 1796487610] The representative direct path is fused. The long representative launches a producer followed by a merge. An extra helper launch, a missing merge, or a divergent CTA footprint on the measured path falsifies the corresponding launch contract. |

### M0-gate — Gate

- [ ] **Prerequisite.** Obtain a whole-machine smoke certificate against the delivery tree. Submit a `PROBE_REQUEST` script in `notes/` that uses the card's real inputs and allocated DPS outputs, calls the regular `run` entry and synchronizes CUDA. Cover the dispatch paths and reproduction priorities in the Worked Example. Record the workload IDs and completed launches with `PROBE PASS max_diff=n/a` only after all launches complete.
- [ ] **Correctness** [VERIFY: correctness] Submit `M0-gate` as a separate ledger row after smoke. Require the frozen SOL-ExecBench judge to pass both outputs across the full workload group, with the empty-prefix and split-boundary contracts in §1 and §5.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] Match the starting short-path launch count, grid and block footprint in the Worked Example [MEASURED, job 1796485890]. On the long representative, obtain a scoped launch trace showing one producer and one merge per call, in that order [MEASURED, job 1796487610, starting-tree launch trace].
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] On the short representative, read the direct `stall_long_sb` counter from the card's NCU CSV and stay at or below the Worked Example band, based on the archived short-path value [MEASURED, job 1796485890]. Use the same harness extraction. On the grouped and split paths use the correctness check below for feed and handoff coverage where a comparable stall reference is unavailable.
- [ ] **Feed and data-flow continuity** [VERIFY: correctness] On the direct grouped and split routes, check a legal page-index change to a different populated page against the card definition. Require agreement for both outputs and a changed output on a visible query row for which the definition changes. Prefill the destinations before each checked call to expose missed writes. An unchanged result on a changed reference row falsifies feed or handoff continuity.
- [ ] **Timing record** [MEASURED, gate evaluation] Record the full-group device geomean and `vs_ref_device` against T_b in §0. M0 closes on correctness, conformance and mechanism evidence. The configured target is the run's stop criterion.

| Gate ruling | Required record |
|---|---|
| PASS | Cite one measured result per satisfied line. A passing timer reading alone cannot close a missed mechanism line. |
| DEFERRED | Require a measured reference pass in the same resource envelope, measured non-response to the local levers with a mechanism explanation, and a named later gate whose lever falsifies that explanation. This M0-only graph has no receiver. |
| INFEASIBLE | At final closure apply §6 after a metric-by-metric comparison and a supported reachability counter-proof. |
| N/A | Remove only lines found structurally inapplicable at runtime. Correctness and applicable structural completion are binary. |

## 4. Known dead ends

- No student decision has been evaluated. The iteration-zero exit came from the missing milestone.
- The post-exit collector's `.ncu-rep` expectation missed the emitted `.ncu-repz` reports (`ncu-format-evidence.json`). Use raw card NCU CSV for the short baseline and launch evidence for the long route.
- `prior/CAMPAIGN.md` records historical runtime failure priorities. Reproduce them on the delivery tree before attributing a root cause.

## 5. Global correctness / performance gate

Use the unchanged `eval/leaderboard.py` judge for every workload and take its per-output tolerance, matching ratio and sanity criteria from the frozen card. Matching negative infinities are allowed where the definition emits them. Timing uses the full group's device geomean and the window in §0.

| Signal | Health or failure diagnosis |
|---|---|
| Empty-prefix or short-tail mismatch | Check request-local causal offset, page bounds and disjoint masked-store ownership. |
| Active-row error or stale destination | Check grouped head mapping and page addressing. On the split path also check merge record indexing, zero-mass partitions and stream order. |
| Short-path launch or long-scoreboard miss | Compare with the applicable starting-tree trace. Check for unintended extra launches, reloaded page indices or a longer intra-tile address dependency. |
| Group latency | Report `device_median_ms` and `vs_ref_device` using the frozen board baseline. Diagnose individual shapes from the emitted workload results. |

## 6. Rules

- Choose the delivery granularity. Decision substeps use compile and local probe self-checks during build, with NEUTRAL rows until first green. Submit the milestone gate on its own. After green, measure each code commit once and revert clear regressions outside declared companion groups. Record bundled IDs joined with `+`, shared budgets and one verdict for the bundle. Attribute failure to the bundle unless unbundled evidence identifies a member.
- Smoke high-risk runtime mechanisms one at a time when mounting them. If the same whole-machine bundle FAILs twice in a row, unbundle and use a conservative form temporarily for the implicated mechanism. Record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` on the restoration. Clear the placeholder ledger before submitting the gate.
- Freeze the signature and resource topology at M0 closure. Record readings with [MEASURED] and the job or artifact. Mark derived values and hypotheses [ESTIMATE].
- Allowed reading includes the workspace's starting file, frozen card and harness, `prior/` and the target Triton KB. Reuse prior code only with a permissive license recorded in `prior/SOURCES.json` and preserve its notices. The warmstart is supplied as the existing tree. Its prior copy has unknown licensing. The supplied `prior/submission.py` is listed as Apache-2.0. Oracle and unauthorized implementation trees are out of scope. Reject copied online code, unauthorized code reuse, and kernel bodies in milestones.
- INFEASIBLE requires a metric-by-metric reference comparison and a measured or otherwise supported physical counter-proof. A reference success within the same envelope rules out that argument. The driver stops only on meta diagnosis `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, template threshold]. An open reachability result carries no stop ruling.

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

- [ESTIMATE, frozen card constants] Hq = 32, Hkv = 8, head dimension = 128, page size = 1 and group ratio = 4. Use all 38 entries (`wl0`–`wl37`) of `problem.json` for correctness and group timing.
- [ESTIMATE, starting-tree parameters] Use 4 warps per CTA. The grouped compute tile owns 4 query rows for one KV head, giving 16 query/head rows. The fused grouped path uses 32 keys per tile (64 when total queries ≤ 2). The split producer uses 64 keys per tile, with 128 keys per partition before the existing cap adjustment. The unsplit requests on the long path use 32 keys per tile.
- [ESTIMATE, starting-tree parameters] With at most 4 total KV index entries, the short route owns one query/head per CTA and uses the existing 1/2/4-entry page widths, including width 1 for an empty vector. The long dispatch starts at 512 total KV entries with at least 8 effective SMs. A request is split when it has at least 512 keys and 1–16 active rows. Keep its current effective-SM partition cap. The empty-row tile covers 1 row below 512 total queries and 4 rows otherwise. Whole empty tiles on the wide branch use descriptor write-back and mixed tiles use masked stores.
- [ESTIMATE, starting-tree ABI] Split scratch has layout `[parts_capacity, requests, 16, 32, 132]` in FP32. Each slot has 128 numerator elements, one peak, one denominator and two padding elements. Producer and merge share the same partition count and bounds.
- [ESTIMATE, smoke selection from the frozen card and prior campaign] Use `wl0` and `wl30` for the short route and `wl37` for the long route. Include `wl1` (few queries with a longer KV prefix), `wl2`, `wl3` (large multi-request outputs) and `wl26` (multi-request grouped attention) as historical reproduction priorities. These runs exercise scalar short compute, tiled direct compute, narrow and wide empty-row stores, and the long producer and merge.
- [MEASURED, job 1796485890] On `wl0`, the starting `_fused` route reports one kernel per call, grid 66 × 1 × 1, block 128 × 1 × 1, 512 bytes of dynamic shared memory and `stall_long_sb = 11.39` in the harness digest. [ESTIMATE] Use `stall_long_sb ≤ 14.24` (reference × 1.25, rounded) as the short-path health band. The margin allows run-to-run variation and catches a substantial increase in issue-normalized long-scoreboard stalls.
- [MEASURED, job 1796487610] The `wl37` trace alternates `_long` and `_join` in the real launch window. [ESTIMATE, derived from card fixture offsets] Use the request with 1 query and 2509 KV entries for the split-route continuity check.
- [ESTIMATE, frozen judge settings] Each finite output is checked with absolute and relative coefficients of 0.01 and a matched fraction of at least 0.99. The harness excludes matching negative-infinity pairs before its finite error check.
