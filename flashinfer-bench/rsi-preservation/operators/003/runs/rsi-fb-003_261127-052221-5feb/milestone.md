# rsi-fb-003 milestone

## 0. Problem statement and target

- **Operator** — Fused BF16 residual add and row-wise RMS normalization with a shared weight vector. The Worked Example lists the frozen workload group.
- **Correctness reference** — The FP32-intermediate definition in `eval/leaderboard/problem.json`, exercised by the frozen `gpu_entry.sh` and `eval/leaderboard.py` card.
- **Timing reference** — The B200 SOL-ExecBench board baseline `T_b` is the run's declared architecture timing reference. [MEASURED] `arch_baseline.json` records a device-time geometric mean of **0.012032396474720137 ms** for the complete group (`cupti_kernel_span`, board kernel 212). The configured stop value below is the board's modeled SOL geometric mean [ESTIMATE], as recorded in the run's `task.toml` and driver ledger.
- **Hardware** — The supplied target profile specifies B200 SM100 for official grading and GB300 SM103 for development. The local launch signature was collected under the card's locked-clock profile. Preserve the starter's runtime device-specific compilation and use the pinned B200 card for official coverage.

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, residual, weight, output)` writes the preallocated output. `hidden_states`, `residual` and `output` are contiguous row-major BF16 tensors of shape `(B, H)`. `weight` is a contiguous BF16 vector of shape `(H,)`. The input tensors are read-only.
- **Definition** — For each row `b`, form `s[b,h] = FP32(hidden_states[b,h]) + FP32(residual[b,h])`. The row factor is `(mean_h(s[b,h]^2) + epsilon)^(-1/2)`, with the fixed epsilon from the Worked Example. Multiply `s[b,h]` by that factor and then by `FP32(weight[h])`, and round the final result to BF16. The reference uses FP32 through these intermediates.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate |
|---|---|---|
| M0 — Adopt and verify the runnable starter | `D0.1`, root | `M0-gate`, submitted separately after delivery and smoke |

## 3. Decision details

### M0 — Adopt the starter's row ownership

#### D0.1 Batch-dependent CTA ownership [VERIFY: ncu-direct]

- **Action** — Adopt the supplied fused launch with batch-dependent CTA replication for underfilled aligned batches and a whole-row CTA for each row on the large-batch and alignment-fallback paths.
- **Purpose** — Expose more parallel work when the batch offers few independent rows while keeping the output write unique for every valid element.
- **Trigger condition** — At initial M0 delivery, select the starter regime from the batch extent and pointer alignment using the values in the Worked Example. Record `D0.1` as delivered if the supplied `kernel.py` already realizes this decision.
- **Cost** — With replication factor `P`, each CTA computes the full FP32 row statistic and writes its disjoint `H/P`-element stripe. This uses `P` reductions and repeated activation reads per row. The whole-row path uses one reduction per row. Normalization and the final write stay within the same launch, with no inter-CTA statistic buffer or global scratch.
- **Depends on** — None.

- **Resource topology** — Row values and the FP32 statistic stay CTA-local. The aligned starter uses CTA-local shared memory for scalar warp partials between the warp and CTA reductions. Reduction communication ends before the normalized output stripe is written. Intermediate consumption-path ledger for MMA-to-MMA operands — none.
- **Synchronization** — [SYNC: none] All threads have the same reduction role. CTA-local reduction synchronization serves the scalar warp partials.
- **Addressing** — [GATHER: none] Inputs use affine row and column addresses.
- **Consumer phase** — [PHASE: none] The row reduction has no MMA consumer warpgroup schedule.

#### M0-gate — Gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Obtain a passing GPU smoke probe on the delivered tree. The kernels selected across the real workload group must lower and finish their launches. Exercise the existing alignment fallback with in-scope dimensions if the group's buffers all select the aligned path. Compare numerical values at the correctness check below.
- [ ] **Full-group correctness** [VERIFY: correctness] — The separate whole-machine gate row reports `PASSED` for every workload in the frozen group under §5.
- [ ] **Mechanism-verification line — launch footprint** [VERIFY: ncu-direct] — On the delivered tree, record the GPU-observed kernel launches and total grid CTAs for each official workload. With routine NCU disabled on this card, a GPU probe can collect CUPTI kernel activity and assert the same launch predicate. For each nonempty call, expect a single fused launch with `B × P` CTAs on the aligned path or `B` CTAs on the alignment fallback [ESTIMATE], derived from the starter's row and stripe ownership. Use the matching alignment regime and the Worked Example for expected counts. Job 1795756978 supplies the measured wl0 anchor. Record the probe job and per-workload readings. A mismatch keeps the gate open even when the outputs pass.

**Gate ruling**

- **PASS** — Record one line per satisfied check using `PASS: <check> [MEASURED, job N] <reading>`.
- **DEFERRED** — Requires evidence that the reference meets the line in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate whose change can falsify the attribution. Correctness and structural conformance are rigid. Give any deferred line a final ruling by the last structural gate.
- **INFEASIBLE** — Give the metric-by-metric reference comparison and follow §6.
- **N/A** — Remove a line only when a structural inapplicability is discovered at runtime.

**Advisory NCU analysis** — [MEASURED, job 1795756978] The GB300 starter preflight on wl0 recorded a median kernel time of 5,056 ns and 0% tensor activity. These values describe the starter for that workload. The board timing reference supplies no matching NCU signature, and the preflight covers one workload.

## 4. Known dead ends

- None recorded. The driver stopped before the first student submission because the milestone was missing.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench group verdict. Each workload must pass the card's shape, dtype and finite-value checks and its elementwise tolerance. The frozen card requires a matched fraction of at least `0.99` with `abs(output - ref) <= 0.01 + 0.01 × abs(ref)` from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py`.
- **Timing and health** — Require valid device timing records for the complete group. Use their device-time geometric mean for comparison to the board `T_b` and the run target in §0. The M0 acceptance lines are smoke, correctness and launch conformance.

## 6. Rules

- **Delivery** — Choose commit granularity within the DAG. Submit each gate row on its own. Build-phase delivery records are `NEUTRAL` with compile and probe checks. After first green, record one reading per delivered tree with its source, reusing the tree's existing reading where the driver permits.
- **Measurement and bundle ledger** — Label readings `[MEASURED, job N]` and derived expectations `[ESTIMATE]` with their basis. A bundled record joins its decision IDs with `+` and names shared budgets and knobs. The bundle receives one reading and one verdict. After a revert, retry its members separately or retry the bundle with a changed precondition. Apply the performance ratchet above measurement noise and account for declared companion-group intermediates at their closing gate.
- **Runtime failure path** — Smoke each newly mounted high-risk mechanism before mounting another. If the same multi-decision bundle fails whole-machine twice in a row, unbundle it before retrying. Use the driver's placeholder and restoration ledger when temporarily downgrading in response to those failures.
- **Freeze** — Commit the signature and topology at M0 and preserve them in later decisions. Deliver only the decisions in phase order.
- **L0 and sources** — Read the current workspace `kernel.py`, card and harness, supplied `prior/` materials, and the Triton SM100 hardware KB. Public material may inform mechanisms. Reuse local code only under a permitting license. Keep kernel implementation bodies out of the milestone. Keep code viewed online out of the milestone, KB and probes. Keep the original oracle implementation and alternate branches of it out of the student read set. A disclosure violation voids the delivery.
- **INFEASIBLE** — Present a metric-by-metric comparison to the reference before declaring a line infeasible. A reference that passes in the same resource envelope rules out that basis for an INFEASIBLE claim. Only meta's `cause_class: INFEASIBLE` diagnosis can stop the run, subject to the driver's reachability check.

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

- **Card constants** — `H = 7168`, `epsilon = 1e-6`, from `eval/leaderboard/problem.json`.
- **Starter regime** — [ESTIMATE] Source-derived expectations from `prior/submission.py`. With all four pointers aligned to 32 bytes, `P = 4` for `B <= 40`, `P = 2` for `40 < B <= 64`, and `P = 1` for `B > 64`. The output stripe widths are 1792, 3584 and 7168 elements, respectively. For an unaligned pointer the existing Triton route uses `P = 1`. An empty batch returns without launching.
- **Measured starter signature** — [MEASURED, job 1795756978] wl0 used grid `(7, 4, 1)` and block `(448, 1, 1)` on GB300. The trace records 56 static shared-memory bytes per CTA for warp partials. The other launch counts below are [ESTIMATE] from `B × P` for aligned buffers and need readings on the delivered tree.

| Workload | Card batch `B` | Aligned `P` | Expected aligned grid CTAs [ESTIMATE] | Board B200 `T_b` (ms) [MEASURED] |
|---|---:|---:|---:|---:|
| wl0 | 7 | 4 | 28 | 0.004992 |
| wl1 | 1 | 4 | 4 | 0.004608 |
| wl2 | 32 | 4 | 128 | 0.004928 |
| wl3 | 18 | 4 | 72 | 0.0050555 |
| wl4 | 539 | 1 | 539 | 0.007584 |
| wl5 | 14521 | 1 | 14521 | 0.156384 |
| wl6 | 11949 | 1 | 11949 | 0.1299045 |
| wl7 | 64 | 2 | 128 | 0.004976 |
