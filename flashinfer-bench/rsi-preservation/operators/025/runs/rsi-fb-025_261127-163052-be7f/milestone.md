# rsi-fb-025 milestone

## 0. Problem statement and target

- RMSNorm scales each BF16 row by its inverse RMS and a shared per-column weight. The frozen workload group is in **Worked Example**.
- The SOL-ExecBench scoring reference supplies a B200 single-call device geomean of **0.014883222483670928 ms** [MEASURED, `arch_baseline.json`]. B200 reference topology equivalence is **unverified**. The archive supplies device timing only, with empty kernel and NCU records. The card's eager definition is the numeric golden. Use `gpu_entry.sh`, `eval/leaderboard.py` and `window.toml` for the frozen evaluation protocol.
- Target hardware is B200 (SM100/SM100a) and local validation uses GB300 (SM103). The resource and scheduling ceilings for both are in `prior/HARDWARE.md`. Keep the exported Triton path compatible with SM100.
- The run governor sets the full-group device threshold from the archived B200 baseline. The baseline-to-target ratio is approximately 7.408 [ESTIMATE, baseline divided by the configured threshold]. The machine-read threshold and window come from `student/governor_ledger.jsonl`.
- target_ms: 0.0020090193
- target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes to caller-provided output storage and preserves the inputs. Hidden states and output are BF16 matrices of logical shape `(R,H)`. Weight is a BF16 vector of length `H` shared by all rows.
- With input and weight values interpreted in FP32, the result at row `r`, column `c` is `BF16((x[r,c] * rsqrt(mean_j(x[r,j]^2) + ε)) * weight[c])`. The mean covers the entire row. The fixed `H` and `ε` are in **Worked Example**.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate |
|---|---|---|
| M0 | D0.1 | Standalone `M0-gate` before any M1 work |

## 3. Decision details

### M0 — Fused RMSNorm foundation

#### D0.1 Fused RMSNorm resource topology

- **Action**: Deliver and verify a fused Triton launch whose CTAs each own a disjoint output slice and compute its full-row FP32 statistic locally before scaling and writing BF16 to the destination.
- **Purpose**: Keep normalization and scaling in one launch with CTA-local intermediates while using multiple output owners to expose parallel work for small row grids.
- **Trigger condition**: Establish the topology before M1. The existing correctness KEEP can supply the runnable delivery if the same tree meets the topology predicates. Use the packed path when the tensors satisfy the layout and alignment predicate in **Worked Example**. Use actual element strides and whole-row ownership on the stride-aware path. An empty batch returns without launching.
- **Cost**: For `P` output owners per row, activation reads and reduction work can scale up to `P` full-row passes [ESTIMATE, each owner independently forms the same statistic]. All warps in a CTA cooperate on the row. Budget registers for row data and FP32 reduction state, and shared memory for CTA-local scalar exchange. The grid is nonpersistent and uses zero operator-managed global scratch or tensor memory [ESTIMATE, fused data flow].
- **Depends on**: —.
- [VERIFY: ncu-direct] Observe the launch footprint and resource allocation on the delivery tree using the gate below. The representative GB300 profile anchors the local contract. B200 reference equivalence remains unverified.
- [SYNC: none] Cooperating warps exchange scalar reduction partials inside their CTA. [GATHER: none] Input, weight and output addresses come from row and column coordinates and strides. [PHASE: none] All warps in each CTA cooperate on the same row statistic.

| Intermediate | Owner and consumer | Residence and lifetime |
|---|---|---|
| Activation fragment and FP32 partials | Row or slice CTA, consumed by its full-row reduction | Keep the activation needed by the epilogue CTA-local. The reduction ends the FP32 partials' lifetime. |
| Inter-warp scalar partials | Cooperating warps of the same CTA, consumed by the row reduction | Compiler-managed scalar shared-memory writes and reads during reduction. Shared storage is limited to that exchange and its compiler padding. |
| Inverse RMS and owned activation and weight fragments | Same CTA, consumed by its scaling epilogue | Registers through the two FP32 scale operations. Final BF16 conversion ends the FP32 result's lifetime. |

- **Issue order and live set** [ESTIMATE, active Triton data flow]. Budget each lane's packed reduction segment for a packed input word, its unpacked FP32 values, a square sum and a packed weight word per lane-local packed slot, plus reduction scalars and address state. On the stride-aware path budget activation, weight and square state per lane-local element, plus those scalars and addresses. These are logical live-set bounds. The inverse RMS is ready before scaling. Keep the epilogue live set to the owned activation and weight fragments, scale results and row scalar. The ledger covers scalar reduction and pointwise consumption. There are no MMA operand paths, asynchronous supply stages or cross-CTA intermediate handoffs. If the compiled variant spills, first shorten transient and conversion lifetimes, then trim epilogue liveness to the owned slice. Continued spills falsify the proposed live set and leave M0 open for meta review.

### M0 Gate — M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate**. Obtain driver-recorded `PROBE PASS max_diff=n/a` for the delivery tree. Launch the real DPS entry at every frozen workload shape and synchronize. Exercise the empty path and stride-aware controls with noncontiguous and contiguous misaligned tensors at the card width.
- [ ] **Correctness** [VERIFY: correctness]. Require frozen-evaluator PASS on every workload. A notes-only gate may reuse the same tree's existing whole-machine KEEP.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Use GPU launch records from CUPTI or a profiler probe for isolated calls across all dispatch regimes and stride-aware controls. Require one kernel launch per nonempty call with the expected variant, grid `(R,P,1)` and block `(32 × W,1,1)`, and zero launches on the empty path [ESTIMATE, one CTA per row/output slice and hardware warp width]. Compare with **Worked Example**, including the B200 SM cap for partitioned launches. An extra launch, wrong route or wrong geometry falsifies the contract. Record observations with their job IDs.
- [ ] **Resource conformance** [VERIFY: ncu-direct]. Record compiled or profiled static and dynamic shared bytes, registers and spills for each launched variant. Require shared allocation consistent with the scalar exchange ledger, resources within the B200 limits in `prior/HARDWARE.md` including concurrent CTAs, and zero spill load/store sectors or zero reported compiler spills [ESTIMATE, CTA-local reduction and epilogue]. Use compiler resource metadata where the profiler path is unavailable. A missing reading or failed predicate keeps M0 open.

| Ruling | Required evidence or action |
|---|---|
| PASS | Record the observed result and job ID in one line per passing item. |
| N/A | Remove a line only if runtime evidence establishes structural inapplicability. Record the reason. |
| DEFERRED | Requires measured same-envelope reference reachability, measured nonresponse with a mechanism explanation, and a named receiving gate with a falsifiable change. Correctness and topology conformance must close at M0. |
| INFEASIBLE | Give the metric-by-metric comparison and reachability evidence required by §6. Refer unresolved final gate lines to meta for a final ruling. |

## 4. Known dead ends

No rejected decisions are recorded in the active trajectory.

## 5. Global correctness / performance gate

- **Correctness**: `eval/leaderboard.py` applies the frozen per-workload SOL-ExecBench checks. The frozen card's `SOL_TOLERANCE_DEFAULTS` specifies a matched ratio of 0.99 under `|error| ≤ 0.01 + 0.01 × |golden|`. The frozen evaluator's shape, dtype, finite-value and numeric checks govern acceptance.
- **Performance**: Record the full-group geometric mean of the single-call cold-L2 CUPTI kernel span and compare it to the §0 device target. M0 closes on smoke, correctness and topology evidence. Official B200 evaluation determines SOL and requires timing coverage of the full group.
- **Health checks**: Extra launches point to fusion or dispatch. Unexpected grid or block dimensions point to ownership or the selected launch regime. Spills point to live-set pressure. B200 reference resource and stall bands are unavailable in the timing archive.

## 6. Rules

- **Delivery granularity**. Deliver one decision or a dependency-ready bundle. Record build self-checks and compilation as NEUTRAL. Keep `M0-gate` on its own row. After first correctness PASS, record one whole-machine measurement per code delivery. A notes-only gate can reuse a same-tree KEEP.
- **Regression and bundle accounting**. Revert clear independent regressions beyond measurement noise. For a declared companion group, record expected intermediate regressions and settle the performance account at its gate. Join bundled decision IDs with `+`, record shared budgets and attribute the measurement and verdict to the bundle. Require a changed precondition to retry a rejected bundle unchanged.
- **Failure handling**. Smoke-test each newly introduced launch-sensitive mechanism separately. If the same bundle FAILs whole-machine twice in a row, unbundle before retrying. If a temporary conservative form is needed after that trigger, record its placeholder and restore it before accepting the gate.
- **Freeze and evidence**. Freeze the DPS signature and resource topology after M0 closes. Label measurements [MEASURED] with provenance and derivations [ESTIMATE] with their basis. Attach GPU job IDs to probe and evaluation readings.
- **Anti-plagiarism**. Use the active workspace, frozen card, authorized `prior/` sources and `hw_kb/triton/sm100/` plus permitted public material. The prior manifest lists an unknown license for the prior source, so it supplies design evidence. Reject copied implementation bodies, copied online code and changes to the protected harness. Hidden oracle sources and unauthorized branches are outside the read set.
- **INFEASIBLE**. Give the metric-by-metric reference comparison and measured attempts to meta. POLICY §3 permits a stop through the meta diagnosis only with a BLOCKED reachability proof (`floor_opt > target × 1.20`, policy threshold). Other cases remain open for diagnosis.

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

**Frozen card** (`eval/leaderboard/problem.json`): `H = 4096`, `ε = 1e-5` and BF16 input, weight and output. The full scoring group is listed below.

| Workload | Rows `R` | Workload | Rows `R` |
|---|---:|---|---:|
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10827 |
| wl2 | 34 | wl9 | 8804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14418 | wl11 | 79 |
| wl5 | 11832 | wl12 | 14509 |
| wl6 | 64 | wl13 | 15 |

**D0.1 starting dispatch** [ESTIMATE, transcribed from the active KEEP tree]. The packed path requires all caller tensors to be contiguous and aligned to 4 bytes. For partitioned packed launches, start from the table's `P` and halve it while `P > 1` and `R × P` exceeds the effective SM count. Use the real queried count clamped by `FK_TARGET_SMS` when present (148 locally per `prior/HARDWARE.md`). Each CTA reduces all 4096 columns and owns `4096/P` contiguous logical output columns. The starting stage setting is 1. Apply the stride-aware row when the packed predicate fails.

| Regime | Predicate | Starting `P` | Warps `W` | Threads per CTA |
|---|---|---:|---:|---:|
| Packed singleton | `R = 1` | 8 | 8 | 256 |
| Packed small | `1 < R ≤ 16` | 4 | 8 | 256 |
| Packed intermediate | `16 < R ≤ 79` | 2 | 4 | 128 |
| Packed whole-row | `79 < R ≤ 256` | 1 | 4 | 128 |
| Packed large | `R > 256` | 1 | 8 | 256 |
| Stride-aware | Packed ineligible, `R > 0` | 1 | 4 | 128 |

- [MEASURED, job 1795798230] On locked GB300, the active `wl0` profile shows one kernel group, grid `(7,4,1)`, block `(256,1,1)`, 0 B static and 32 B dynamic shared memory per CTA, 28 registers per thread and zero local load/store sectors. The eight records are repeated calls in the representative profile.
- [MEASURED, job 1795797558] The active tree's full-group correctness KEEP covered all 14 workloads and recorded a 0.0073 ms GB300 device geomean. Other dispatch regimes still require their topology readings for M0.
- [MEASURED, `prior/B200_CAMPAIGN.json`] The latest official trial (106673) reported runtime errors at `wl7` and `wl8`, with 12 of 14 workloads timed. Include both cases in smoke and preserve full-group acceptance. The campaign's full-coverage best is 0.715703 SOL and its recorded public leader is 0.90406. The active tree's official B200 result is unverified.
