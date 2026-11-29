# rsi-fb-001 milestone

## 0. Problem statement and target

- **Operator and scope** — Fused Add + RMSNorm over the official workload group in `eval/leaderboard/problem.json`. See the Worked Example for the fixed workload set.
- **Correctness reference** — The card's definition reference, run by `eval/bench.py` and judged by `eval/leaderboard.py`.
- **Timing reference** — [MEASURED] The B200 SOL-ExecBench scoring baseline in `arch_baseline.json` is **0.0062792266902288955 ms** device-time geomean for the full group. `window.toml` gives the common input-to-output boundary. Use the existing per-call CUPTI device span and the locked runner. The reference NCU signature is unavailable for this run.
- **Target** — The absolute device-window target is configured in `../../task/task.toml`. [ESTIMATE] Its implied speedup over the timing reference is ≈4.47766×, calculated as the measured baseline divided by the configured target.
- **Hardware** — B200 SM100 is the official target. Use the local GB300 SM103 runner for the runtime smoke and check the exported SM100 path separately. Apply the B200 limits in `prior/HARDWARE.md` to both targets, including residency, shared memory and HBM. Size per-SM resources and persistent grids using the queried SM count clamped by `FK_TARGET_SMS` when set.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
| --- | --- | --- |
| `hidden_states`, `residual` | batch × hidden width | BF16, contiguous row-major |
| `weight` | hidden width | BF16, contiguous, shared across rows |
| `output` | batch × hidden width | BF16, contiguous row-major, caller allocated |

- **Entry** — `run(hidden_states, residual, weight, output)` writes the result to the supplied destination on the current device stream.
- **Math** — For row index `b` and column index `j`, let `x[b,j]` be the FP32 sum of the two inputs and `r[b]` the reciprocal square root of the row mean of `x[b,j]^2` plus epsilon. Compute the statistic and normalization in FP32 and return `BF16((x[b,j] * r[b]) * FP32(weight[j]))`. The fixed epsilon is in the Worked Example.

## 2. Decision DAG + phase order

| Phase | Decision order | Closing gate |
| --- | --- | --- |
| M0 — Seed architecture and workload coverage | `D0.1` (root) → `D0.2` | `M0-gate` |

## 3. Decision details

### M0 — Seed architecture and workload coverage

#### D0.1 Qualify the seed launch across the official workload group

- **Action** — Qualify the existing seed dispatch through the public entry point, starting with the workload identified by the official runtime error in the Worked Example.
- **Purpose** — Establish a runnable foundation and distinguish target compilation, launch submission and asynchronous completion failures before any timing-oriented change.
- **Trigger condition** — Run at the start of M0, where the student lineage has no full-group coverage verdict.
- **Cost** — An SM100 compile check, a GB300 smoke at the card shapes and the existing full-group evaluation. Collect diagnostic synchronization in the smoke alone so the timed entry point and runner keep their existing behavior.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Use the full-group harness verdict and a job-backed launch probe. In a `PROBE_REQUEST` job, check that the exported dispatch derives the target from the device, compile the exported native source for `sm_100` in compile-only mode, and record that result separately from the local SM103 execution. Run the reported failing workload first at its real shape and through its expected dispatch. For every official workload, capture the selected path, target, grid, block and cluster configuration where applicable. Report compilation, module loading where applicable, launch return and synchronized completion on the launch stream as separate outcomes. Identify reuse of an already loaded module. Record the first failing stage and any CUDA error name, code or compiler log the tools return.

| Seed contract | Basis and expected cost |
| --- | --- |
| Algorithm | [ESTIMATE] From `prior/submission.py`, each call fuses the FP32 residual sum, full-row statistic and weighted BF16 output in one selected kernel. Small aligned batches use independent CTAs that each compute the full row statistic and own disjoint output slices. Larger aligned batches reuse weights across a row pair and guard its tail. The existing Triton alignment path owns a full row per program. Replication repeats row work but needs zero inter-CTA reduction and zero cross-kernel workspace. |
| Resource topology | [ESTIMATE] The aligned paths keep the row values and available weights live in registers through reduction and normalization. A CTA holds only its row statistics in shared scratch between the warp reduction and epilogue. The Triton alignment path uses its compiled row reduction. There is no MMA or TMEM allocation and no staged producer pipeline. Check compiled resource metadata against the B200 limits. Reject the source-derived footprint if the compilation or smoke shows an extra kernel, a different dispatch, an unsupported launch or resource usage beyond those limits. |
| Intermediate consumption-path ledger | None for MMA-to-MMA or inter-kernel intermediates. The native CTA scratch carries FP32 statistic partials from warp writers to epilogue readers through shared-memory scalar accesses and a CTA barrier. |
| Orchestration rulings | [SYNC: none] CTA-local reduction only. [GATHER: none] Affine input addresses. [PHASE: none] No same-role consumer warpgroups. |

#### D0.2 Certify the seed issue order and segmented live set

- **Action** — Record a job-backed topology certificate for each existing seed dispatch path.
- **Purpose** — Pair the compiled order of the load, reduction and epilogue segments with the register-fragment lifetimes that order requires.
- **Trigger condition** — Run after seed launch qualification, before closing M0.
- **Cost** — A notes-only certificate from compiled binaries and launch evidence. Carried row and weight fragments occupy registers across the CTA-local statistic exchange. The Worked Example gives the per-segment budget.
- **Depends on** — ⇐ `D0.1`.
- **Verification** — [VERIFY: correctness] Use a `PROBE_REQUEST` verdict or reuse the job evidence for identical seed builds. Match the binaries to the dispatches exercised through `run`. Record the compiled instruction order, the fragment classes carried at each boundary, the peak live general-purpose register words per segment and spill evidence. Record the SM100 compile-only reading and the SM103 launched-binary reading separately. Deliver the certificate in notes.

[MEASURED, job 1795797988] Read each row in segment order. The order describes compiled instructions and their data dependencies. Address and predicate state may coexist with the listed data fragments where used.

| Seed dispatch | Before first warp shuffle | First warp shuffle to first CTA barrier | First CTA barrier to first BF16 pack | BF16 pack through output store |
| --- | --- | --- | --- | --- |
| `small` | Residual and hidden vector loads, then a predicated weight load. Input fragments give way to FP32 row sums and thread-local square partials. Output-owning lanes carry weights. | Warp shuffles produce statistic partials for the shared write. Row and weight fragments needed by output owners remain resident. | The CTA barrier precedes vectorized shared reads and the row reciprocal square root. Output owners carry row fragments, weights and the shrinking set of statistic partials through scale formation. | The output slice is normalized, weighted, packed and stored. The consumed FP32 output fragment retires when its BF16 pack is formed. |
| `row_pair` | Residual and hidden vectors for the first row issue before the corresponding vectors for its partner. The shared weight vector loads before the warp shuffles and can interleave with local row arithmetic. Both row fragments, their thread-local square partials and the weight fragment can coexist. | Warp shuffles interleave the two statistic chains before the shared writes. Both row fragments and the common weight survive the partial writes. | The CTA barrier precedes the vectorized shared reads and scale formation for each row. Both row fragments and the common weight coexist with the active partials and scales. | The valid partner's pack and store precede the first row's. Each consumed FP32 output fragment retires at its own pack. The first row and reusable weight remain live through the partner epilogue where needed. |
| `_unaligned_row` | Scalar hidden and residual loads feed FP32 row fragments and thread-local square partials. | Scalar weight loads interleave with the warp shuffles before the first shared write. Row fragments, arriving weights and statistic partials coexist. | A CTA barrier and shared read precede a warp combine, shared write, second CTA barrier and final shared read. The reciprocal square root follows. Row and weight fragments remain resident beside the active statistic. | Normalization and weighting feed BF16 packs interleaved with scalar stores. The consumed FP32 output fragment retires when its BF16 pack is formed. |

- **Asynchronous overlap** — [MEASURED, job 1795797988] N/A for copy staging, MMA chain overlap and cross-iteration producer/consumer waits on every path. Each shared read follows the CTA barrier for the statistic write in the same launch. Ordinary loads may interleave with arithmetic or shuffles as shown above.
- **Spill yield order** — If a certificate shows an over-budget segment or spills, check for redundant FP32 copies after a pack first, then for address temporaries carried beyond their segment. If the seed still exceeds the budget or spills, report the path and segment to meta as a falsified contract.

#### M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a job-backed `PROBE PASS` for lowering, launch submission and synchronized completion of every delivered kernel at a real card shape, exercising each official workload and the seed alignment path. Require a successful SM100 cross-compile and record it separately from the per-workload runtime outcomes. The smoke measures launchability only.
- [ ] **Correctness and integrity** [VERIFY: correctness] — Run the unchanged full-group card with the workload scope unset. Require every official workload to pass the definition-reference and integrity checks in §5 before making timing-oriented changes.
- [ ] **Architecture conformance** [VERIFY: correctness] — Probe the selected kernel, grid, block, cluster request and compiled resources against the seed contract and the Worked Example. The exported source must retain the applicable SM100 dispatch and select its target at runtime.
- [ ] **Topology mechanism-verification line** [VERIFY: correctness] — Require the `D0.2` probe verdict for every seed path. The compiled phase order and same-launch shared handoffs must match the contract, each live set must stay within the measured cap in the Worked Example, and the probe must show zero register spills and no staged async copy or MMA pipeline.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — [ESTIMATE] The seed dispatch selects exactly one completed kernel per entry call: its alignment branch returns after launching the Triton kernel and the aligned branch issues one native launch. Require the job probe to show that footprint and zero launch or completion errors for the full group, including the previously failing workload. Use the probe as the observable because the timing reference has no NCU launch signature.

Submit `M0-gate` as a separate record. Apply the following rulings to each gate line. Use DEFERRED or INFEASIBLE only when measured attempts leave the target unmet.

| State | Ruling |
| --- | --- |
| PASS | Record one line with the observed result and `[MEASURED, job N]` evidence. |
| N/A | Remove a line shown at runtime to be structurally inapplicable. |
| DEFERRED | For an eligible line, require ref reachability in a comparable resource envelope, measured insensitivity within the current scope and a named later gate with a falsifiable receiving decision. Follow the template's first-principles exception when no comparable ref signature exists. Correctness and structural completion are rigid. |
| INFEASIBLE | Record a measured, metric-by-metric reference comparison under §6 and route the ruling to meta. |

## 4. Known dead ends

- None established by the student trajectory. [MEASURED] The run log records exhaustion at iteration zero because the milestone was missing. The campaign records an official runtime failure on the highlighted workload for a different source hash. The record supplies no failing source or CUDA error detail.

## 5. Global correctness / performance gate

- **Correctness and integrity** — Require a full-group PASS under the per-workload tolerance and integrity checks in the unchanged card. The SOL-ExecBench elementwise bound is `max_atol + max_rtol × abs(reference)`; the fraction of matching elements must meet the configured `required_matched_ratio`. Apply the card's output, finite-value, nonzero-reference, and thread and timing integrity checks as implemented. The Worked Example gives the active tolerances.
- **Performance** — Use the geomean of all official workloads in the device window against the timing reference and configured target in §0. The M0 gate is a correctness, architecture and mechanism gate. Preserve the card's inputs, cold-cache timing protocol and coverage.
- **Official validation** — Rank speed candidates by full-coverage official B200 SOL. Use local GB300 jobs for compilation, launch diagnostics and correctness. A local SM103 launch and an offline SM100 compile are separate evidence. A new official B200 evaluation establishes runtime coverage for a changed export.

## 6. Rules

- **Delivery** — Choose commit granularity within the DAG. Record each measured tree and its source. Build-phase deliveries use the local probe and NEUTRAL accounting, with the whole-machine reading on the separate gate row. After green, use the existing KEEP/REVERT ratchet and the same-tree reading for an eligible notes-only gate. Record the shared resource budget and all decision IDs for a bundle. Attribute a bundle outcome to the bundle.
- **Build failures** — Smoke each newly mounted high-risk launch mechanism separately. If the same bundle FAILs twice in a row, unbundle it and narrow the failure before retrying. If that failure requires a temporary conservative form, track it with `[PLACEHOLDER: D<x>.<y> → <real form>]` and record `[RESTORED: D<x>.<y>]` when restored. Clear the ledger before submitting the gate.
- **Evidence** — Mark measurements with the job or official record and estimates with their derivation. A failed mechanism line keeps the gate open pending attribution and a valid ruling. The API and resource topology freeze when M0 closes.
- **Sources** — Read this milestone, the current workspace's `kernel.py`, `prior/`, `eval/`, `gpu_entry.sh`, `window.toml`, the repository's read-only infrastructure and `hw_kb/triton/sm100/`. The in-tree seed carries an Apache-2.0 SPDX header. Oracle source, equivalent implementations at the reference source locations named by the card, and other git branches are forbidden. Public research is for mechanisms. Keep public code out of the milestone, KB and probes. Boundary violations void the iteration.
- **INFEASIBLE** — Compare the missed gate with the ref metric by metric and provide the reachability counter-proof to meta. The driver handles a stop through the diagnosis channel.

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

- **Card constants** — [MEASURED] `eval/leaderboard/problem.json` specifies hidden width **2048**, epsilon **1e-6** and the seven workloads below. [MEASURED] `eval/leaderboard.py` gives the active SOL-ExecBench defaults for this card: `max_atol = 1e-2`, `max_rtol = 1e-2`, `required_matched_ratio = 0.99`.
- **Source-derived launch values** — [ESTIMATE] For card-aligned inputs, the seed uses **128 threads per CTA**. The `small` grid has **16 CTAs per row for batch 1** and **2 per row for the other small workloads**. The `row_pair` grid has **ceil(batch / 2)** CTAs. The existing Triton path covers pointers failing the **32-byte** alignment guard with **one program per row and four warps per program**. The native scratch sizes from the declared FP32 arrays are **64 B** for `small` and **32 B** for `row_pair`. Check the job's actual grid and compiled resources.

| Workload | Batch size [MEASURED, card] | Aligned dispatch [ESTIMATE, seed source] |
| --- | ---: | --- |
| wl0 | 6 | `small`, 12 CTAs |
| wl1 | 1 | `small`, 16 CTAs |
| wl2 | 34 | `small`, 68 CTAs |
| wl3 | 79 | `small`, 158 CTAs |
| wl4 | 16254 | `row_pair`, 8127 CTAs |
| wl5 | 12383 | `row_pair`, 6192 CTAs |
| wl6 | 64 | `small`, 128 CTAs, required cluster width 1 and no preferred-cluster attribute |

- **First smoke case** — [MEASURED] `prior/B200_CAMPAIGN.json` identifies `wl6` (UUID `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc`) as the workload with `RUNTIME_ERROR` in submission **106670**, which timed **6/7**. The checked-in kernel and prior seed hashes both match submission **106232**, which timed **7/7** and scored **0.615563 SOL**. The recorded leader is **0.721444 SOL**. The hash for **106670** differs from the seed hash.

- **Seed live-set caps** — [MEASURED, job 1795797988] The probe exercised the official workloads and the unaligned variant of `wl6` on SM103 and cross-compiled all seed paths for SM100. The cap for each segment is the larger of the two targets' peaks from `nvdisasm` liveness, in 32-bit general-purpose register words per thread. The count includes statistic accumulators, so it conservatively bounds the non-accumulator working set. Segment boundaries are the first warp shuffle, first CTA barrier and first BF16 pack, each counted in its starting segment.

| Seed dispatch [MEASURED, job 1795797988] | Input | Warp reduction | CTA exchange and scale | Pack and store | Peak cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `small` | 43 | 43 | 46 | 31 | 46 |
| `row_pair` | 57 | 53 | 58 | 55 | 58 |
| `_unaligned_row` | 46 | 43 | 43 | 33 | 46 |
