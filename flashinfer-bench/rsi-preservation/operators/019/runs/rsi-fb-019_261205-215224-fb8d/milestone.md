# Causal paged MLA prefill milestone

## 0. Problem statement and target

- Scope: the frozen SOL-ExecBench group in `eval/leaderboard/problem.json`. The device is B200 (SM100), and the implementation language is Triton.
- Reference and judge: the card's definition is the correctness oracle. The board's `T_b` geometric mean is the scoring and timing reference, `1.9569179874062397` ms [MEASURED, arch_baseline.json, board T_b]. Compare the geometric mean over the complete group in the card's CUPTI kernel-span window.
- The stop threshold is the task's explicit device-time override [ESTIMATE, configured target from task.toml, no achieved timing implied].

target_ms: 0.0011783232
target_window: device

## 1. Problem contract (Math Spec)

- Positional destination-passing interface: `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Write both preallocated destinations in place and return nothing. Queries, caches and `output` are BF16, pointer and page arrays are int32, and `sm_scale` and `lse` are FP32 [ESTIMATE, interface values specified by the frozen card].
- For request `b`, the adjacent query and KV pointers define its two half-open spans. Let `Q` and `K` be their lengths. The local key position `j` resolves through the request's slice of `kv_indices` to the same physical page in both cache streams. A query at local position `i` sees exactly the keys in that span with `j ≤ K − Q + i`.
- For each query and head, the visible logit is `sm_scale × (dot(q_nope, ckv_page) + dot(q_pe, kpe_page))`. The output is the softmax-weighted mean of the visible compressed cache rows. The LSE is `log₂(sum(exp(logit)))`. Compressed rows provide both keys and values.
- Requests with no query rows write no output. A request with an empty KV span has zero output and negative-infinity LSE. The frozen definition and its judge decide nonfinite behavior, including a fully masked row in a nonempty KV span.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing row |
| --- | --- | --- |
| M0 | D0.1 → D0.2. Establish request ownership and the causal page contract, then fill both destinations with a query-stationary, fused Triton path. D0.1 is selectable from the empty trajectory. | `M0-gate`, submitted separately after both decisions and whole-machine smoke. |

## 3. Decision details

### D0.1 Live request and page mapping

- Action: Establish the positional DPS entry and the device-side contract for mapping a packed query token to its owning request, its causal KV range and the shared page-ID stream for both caches. [VERIFY: correctness]
- Purpose: Keep request boundaries, page selection and output ownership correct when metadata or its addresses change between calls.
- Trigger condition: At M0 entry, use the frozen definition and each call's live pointers and page IDs. Reproducible metadata cases include unequal request lengths, an empty request span and a nonidentity page list.
- Cost: Per-work metadata reads and address dependencies before the cache read [ESTIMATE]. Use neighboring requests' differing page selections to check boundary ownership on the GPU.
- Depends on: None (root) | ⇒ D0.2

Feed ruling: [GATHER: serial] The device reads live request metadata and page IDs before issuing the associated cache reads. Independent query CTAs and independent keys within a tile provide the available latency cover [ESTIMATE].

### D0.2 Fused query-stationary Triton path

- Action: Assign each CTA one query token's heads, keep the query and running softmax/output state CTA-local, and stream causally bounded KV tiles through a single fused launch per nonempty call [ESTIMATE, topology candidate]. Use FP32 score accumulation, softmax state and value accumulation [ESTIMATE, starting precision contract]. [VERIFY: correctness]
- Purpose: Share compressed cache reads across heads and between the score and value uses. Keep the attention matrix and cross-kernel intermediates out of global memory.
- Trigger condition: D0.1 establishes the mapping contract. Use the same fused ownership rule across the frozen group, with runtime bounds from the live metadata.
- Cost: Long requests extend the CTA's key loop. The query and value accumulator stay live across tiles, and independent query tokens can reread overlapping KV pages [ESTIMATE]. Starting tile, warp and stage settings are in Worked Example.
- Depends on: ⇐ D0.1

Topology contract [ESTIMATE, from the card's data flow and the fused path described by the historical prior]:

- Use cooperative warps with compiler-managed staging and a current-tile dependency from page ID to cache operands. [SYNC: none] [GATHER: serial] [PHASE: none]. There is no explicit producer/consumer split or relative consumer phase schedule.
- The persistent live set is the query tile, row statistics and output accumulator. The rolling live set is the current tile's gathered operands and score or probability operand for each consumer. Use a single KV tile as the supply and consumption unit at the starting stage setting. Retire tile-local state before reusing its storage.
- Intermediate consumption-path ledger [SOURCE: smem]: row-major probability tile, produced from the score and row statistics, feeds the value dot as its query-by-key operand through compiler-managed CTA-local exchange. The exchange offers a layout-conversion point without pinning an RS fragment mapping. This is the only intended exchange buffer. The write and read atoms are compiler-selected and unprofiled. Record the actual lowering and resource use as build evidence. Cross-kernel intermediate ledger: none.
- Falsification: an extra kernel, a global intermediate or incorrect page-dependent results falsifies the fused topology. If live-set pressure prevents this path from clearing smoke, record the compiler resources for meta rather than accepting an unverified topology.

### M0 Gate — `M0-gate`

- [ ] Whole-machine smoke prerequisite: record a passing GPU launch probe on the delivery tree for each specialization at real card inputs. Exercise both destination writes and synchronize to surface launch errors. Smoke checks launch completion.
- [ ] Architecture conformance: on that tree, inspect a GPU activity trace from the fused route. Each nonempty call has a single Triton kernel [ESTIMATE, launch count derived from D0.2]. Use the frozen call boundary and exclude setup and the judge. The fused launch count is a topology check, independent of device time.
- [ ] Correctness [VERIFY: correctness]: the unmodified card passes both destinations across the complete group. See §5 for the tolerance.
- [ ] Mechanism-verification line [VERIFY: correctness]: use a same-tree GPU probe with a reference check for both destinations. Permute physical pages consistently in both cache streams and remap the live page IDs inversely. Expect unchanged results within the frozen judge tolerance [ESTIMATE, equivalent logical KV stream]. As a positive control, change a visible compressed row without changing its page ID and require the affected output to track the reference's change. Include a masked future row or a neighboring request as an unaffected control. This substitutes a direct dependency check for the unavailable NCU `stall_long_sb` reference-band test. The preflight failed before profiling and `arch_baseline.json` has no stall anchor.
- [ ] Timing evidence: record valid CUPTI samples for the complete group, then report the device-window geomean and its ratio to the measured `T_b` in §0. M0 closes on correctness, architecture and mechanism evidence. The separately configured target controls the run's stop threshold.

Apply these four states per checklist line. A fast reading with a missed mechanism line leaves the gate open.

| State | Ruling |
| --- | --- |
| PASS | Record the observed value and its job or probe in one `[MEASURED]` line. |
| DEFERRED | Only for an eligible metric after a measured same-envelope reference pass, measured local nonresponse with a mechanism explanation, and a named later gate whose lever can falsify the explanation. Correctness and structural completion are rigid. This initial graph has no receiving phase. |
| INFEASIBLE | Provide the metric-by-metric reference comparison and the reachability counter-proof in §6. The last structural gate must close every deferred line or give a final INFEASIBLE ruling. |
| N/A | Remove a line that proves structurally inapplicable at runtime. An environment failure is not proof of structural inapplicability. |

## 4. Known dead ends

- No evaluated student attempts are recorded. The iteration-zero exit occurred before evaluation because the milestone was missing.

## 5. Global correctness / performance gate

- Use the frozen card's per-output elementwise test and per-workload overrides. The defaults are `max_atol = 0.01`, `max_rtol = 0.01` and required matched ratio `0.99` [ESTIMATE, declared judge settings from `eval/leaderboard.py`]. Accept negative infinity only at matching reference positions under the workload's flag. Preserve the judge's nonfinite and all-zero sanity checks.
- Require successful runtime and valid CUPTI timing activity for every workload before reporting the device-time geomean. Reference ratio uses the same complete group and window as the arch baseline. Treat missing activity as a coverage failure and diagnose the timing or launch path before attributing it to numerical error.
- If correctness fails at query or request boundaries, check the live pointer interpretation and local causal extent first. If LSE passes but output fails, check the value operand, normalization and destination write-back. If the mechanism probe fails, check both caches' physical-page resolution and per-request masks.

## 6. Rules

- Deliver one decision or a dependency-valid bundle. Record each green-phase commit's reading and provenance. Build-phase decision rows are NEUTRAL and use build probes. File the closing gate under its own ID with no decision changes.
- After green, keep changes only within the performance ratchet and measured noise. In a bundle, record shared resource budgets, join decision IDs with `+`, and attribute a revert to the full combination. Retry a smaller set or record the changed precondition.
- Smoke each newly mounted high-risk runtime mechanism separately. If the same bundle fails whole-machine twice in a row [ESTIMATE, policy threshold], unbundle it. If a high-risk member then needs a temporary conservative form, register it with `[PLACEHOLDER: …]` and clear it with `[RESTORED: …]` before accepting a gate.
- Mark quantitative receipts `[MEASURED]` with their source. Mark proposed bands, configurations and analytic expectations `[ESTIMATE]` with their basis. Freeze the DPS signature and resource topology on M0 close. Stage count is a starting lever.
- Read the frozen card, the local prior manifest and prior files, and the applicable Triton KB as permitted. The listed prior kernel has unknown license and is reference-only. Write an independent Triton kernel. Keep optimized implementation bodies out of the milestone and probes, and keep online code out of the milestone, KB and probes. Reject copied bodies and edits to the judge, timing path or frozen contract. Observe the card's dependency and submission rules.
- To declare INFEASIBLE, give a metric-by-metric reference comparison and a reachability counter-proof. The stop is issued through meta's INFEASIBLE diagnosis only when reachability is BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy cutoff]. The current reading is OPEN.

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

- Frozen shape and scope [ESTIMATE, declared axes and workload count from the card]: 16 heads, compressed width 512, positional width 64, page size 1, and 38 workloads (wl0–wl37). A CTA's head tile is 16 rows and its key tile starts at 32 positions, with 4 cooperative warps and 1 pipeline stage [ESTIMATE, starting values from the historical packed short path in `prior/kernel.py`]. D0.2 applies these starting values to the fused path. They have no new performance certification.
- For wl0, the single request has 33 query tokens and 34 KV indices [ESTIMATE, declared card axes]. Its earliest query sees the first two logical keys and its last query sees all 34. Include a multi-request card case in the boundary probe and retain wl0, wl17, wl21 and wl23 in full launch coverage [MEASURED, historical runtime failure cases in task/prior.md].
- The historical warmstart passed 38/38 on the board [MEASURED, task/prior.md, submission 107558]. It motivates the packed head tile and required launch coverage. Its aggregate board latency serves as historical context, while M0 records its timing against `arch_baseline.json` in the configured device window.
