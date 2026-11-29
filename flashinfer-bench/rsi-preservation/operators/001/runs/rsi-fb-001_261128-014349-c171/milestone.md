# Fused Add + RMSNorm milestone

## 0. Problem statement and target

target_ms: 0.0014023456
target_window: device

- Deliver the Triton fused add and row-wise RMS normalization through the card's destination-passing `run(hidden_states, residual, weight, output)` entry. The fixed workload group is in Worked Example.
- [MEASURED, `arch_baseline.json`] The reference declared in `loop.toml` is the official B200 SOL-ExecBench scoring baseline `T_b`, with a group geometric mean of 0.0062792266902288955 ms in the CUPTI kernel-span window. `eval/bench.py` runs the card, `eval/ncu_run.py` provides launch diagnostics, and `eval/leaderboard/problem.json` supplies the FP32 definition judge. The reference timing is archived and the card does not time it side by side.
- [ESTIMATE, configured objective] The device-window target above is the absolute threshold from `task/task.toml`. M0 closes on correctness and topology evidence. Rank full-coverage candidates by official B200 SOL.
- [ESTIMATE, hardware policy bounds] Target B200 SM100/SM100a with 148 SMs. Local GB300 SM103 is for launch, correctness, and diagnostics. Normalize every operation and precision budget to B200 = 1.0 and apply `prior/HARDWARE.md` on both devices. A matched B200 instruction-throughput or bandwidth measurement is unavailable in this run.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Storage | Contract |
| --- | --- | --- | --- |
| `hidden_states`, `residual` | `[B, H]` | BF16 | Read-only rows |
| `weight` | `[H]` | BF16 | Read-only feature weights shared across rows |
| `output` | `[B, H]` | BF16 | Preallocated destination, one value per row and feature |

- Interpret elements in logical row and feature order. The card supplies dense inputs and destination. Use the actual strides and addresses to establish any stronger layout or alignment premise.
- In FP32, let `x[b,h] = float(hidden_states[b,h]) + float(residual[b,h])`. For each row compute `m[b] = sum_h(x[b,h]^2) / H` and `s[b] = rsqrt(m[b] + epsilon)`. Store `BF16((x[b,h] * s[b]) * float(weight[h]))`. Each weight applies to the corresponding feature. Epsilon is specified in Worked Example.

## 2. Decision DAG + phase order

- **M0** — D0.1 → M0-gate. D0.1 is the root. Close the gate on the same source tree as the smoke and mechanism evidence.
- **Evidence boundary** — `arch_baseline.json` supplies `T_b` and has an empty NCU signature. The confirmed seed's representative GB300 profile in job 1795830332 can ground the one-launch sanity check. The B200 scoring reference's per-route launch footprint, the seed's large-route profiler footprint and the exact SM100 runtime failure sites are open evidence gaps. Collect route-level launch evidence with the M0 probe. Leave reference-relative stall and traffic bands unset.

## 3. Decision details

### M0 — Fused row topology and runnable dispatch

#### D0.1 Fused row ownership and SM100-compatible dispatch

- **Action** — Fit a single-launch Triton row-reduction topology to underfilled grids, dense streaming grids, and the general strided route. [VERIFY: ncu-direct] [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose** — Give each output element one writer and retain FP32 residual sums through row-local normalization. Stripes expose more CTA parallelism when the row grid underfills the scheduling budget. Grouped rows reuse weights on the dense streaming route. Both routes write directly to the output ABI.
- **Trigger condition** — Use stripes when the available row grid underfills the effective SM budget and disjoint stripes cover the feature dimension. Use the packed streaming route when batch size amortizes row grouping and the runtime architecture, dtype, pointer, stride, and pack-boundary checks all hold. Route all other supported layouts through the stride-aware full-row mapping, with stripes where valid. Prioritize SM100 module load and synchronized dispatch on the two small workload regressions in Worked Example, followed by the packed streaming tail. The reported runtime status leaves the failure stage and cause open.
- **Cost** — Each striped CTA repeats the full reduction for its row, so reductions and input reads scale with stripe multiplicity. Grouping rows extends live ranges for activations and weights and can reduce residency. [ESTIMATE] The M0 resource envelope uses 4 warps per CTA, at most 128 registers/thread and 64 B total shared scratch per CTA, zero spills, and zero global workspace/TMEM. The register cap budgets 4 CTAs per SM from `65,536 / (128 threads × 128 registers/thread)` before allocation rounding and other residency limits. The shared bound covers the seed's representative 64 B CTA reduction scratch [MEASURED, job 1795830332]. For replicated stripes, cap replication using `FK_TARGET_SMS` clamped to the queried count. When the override is absent, use the queried count. Ordinary independent row tiles may span multiple scheduling waves. Check residency with allocation granularity and count all concurrent CTA resources against `prior/HARDWARE.md`.
- **Depends on** — None. The DPS interface and mathematical contract are inputs.

| Topology contract | Ownership, lifetime and evidence |
| --- | --- |
| CTA and grid | A stripe CTA reduces its complete row and owns its stripe stores. A streaming CTA owns a group of independent complete rows. Select by input properties and target support. Starting tile and stage values are in Worked Example. Exact stripe multiplicity, grouping threshold, and compiler staging are tuning values within this topology. [ESTIMATE] |
| CTA-local reduction exchange | A row reduction may exchange only FP32 warp partials through compiler-managed CTA-local scratch, from partial write through final sum. Endorsement: warp partials → final row reducer. The seed's representative static allocation is measured in job 1795830332; exact Triton scratch access atoms and the streaming-route footprint are unmeasured. Check compiled shared bytes and confirm the reduction scope in the route probe. MMA intermediate consumption ledger: none. Inter-kernel intermediate ledger: none. |
| Issue order and live set | Load and widen row data, form the residual sum and row partials, finish the CTA-local statistic, then scale, weight, and store. Keep the live FP32 residual values needed for the owned output and each active row's reduction state. Release partials after the statistic and release FP32 results at BF16 writeback. Allow weight reuse across the active row group only. The register and scratch caps above bound all segments. A spill falsifies the current live set; check temporaries that outlive reduction or writeback before changing tuning values. Exact per-segment allocations are unmeasured. [ESTIMATE] |
| Precision and packed tail | Pack adjacent BF16 elements into an aligned access word only when each operand and every addressed row meet the pack premises. Widen to FP32 for add, square, normalization, and weighting, and round to BF16 at the store. This is BF16 storage packing with FP32 arithmetic. Packed INT4, native INT4, and NVFP4 have no role in this topology. Mask invalid rows before activation/residual loads and destination stores. Cover any in-bounds remainder that cannot form a full aligned pack with the stride-aware route, preserving exactly-once stores. Record the actual SM100 lowering if a packed FP32 instruction form is used. [ESTIMATE] |

#### M0-gate — Gate checklist

- [ ] **Entry prerequisite** — Present a passing whole-machine smoke certificate for the delivery tree. Lower each selected route and synchronize after its launch on real card workloads. Start with the failed UUIDs in Worked Example, then smoke the full group. Exercise the stride-aware route by independently varying pointer alignment and strides within supported layouts. Cross-compile the exported source for SM100/SM100a across every dispatched specialization and log target, selected route, block/grid and resource metadata. Use SM103 only for local execution. Record B200 compile evidence and B200 runtime evidence per case as distinct readings.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Observe one actual GPU launch per nonempty call on compact, streaming, and general strided cases using a per-call launch trace or the NCU launch footprint. [MEASURED, job 1795830332] The seed's representative compact route launches one kernel per call on GB300. [ESTIMATE] Preserve that launch count across the fused routes, with zero additional launches for statistics, staging, or output. A trace with an extra launch fails this line regardless of latency. The scoring reference's NCU signature is unavailable.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Record block/grid geometry and compiler resources for each route. Check the D0.1 caps and verify geometry matches the claimed row or stripe ownership, with replication respecting the effective SM budget. Use exact compiler allocation values as observations. Use a route probe to check complete, disjoint stores, including the final valid streaming row and an untouched output guard beyond it.
- [ ] **Correctness** [VERIFY: correctness] — Pass the unchanged card judge and integrity checks for every workload. In the targeted probe, check the dense odd tail and the stride-aware path against the definition judge and verify output guards. A failed launch, missing workload, wrong route, or out-of-bounds access keeps the line open. B200 full workload timing and correctness are required for official promotion. Prior SM103 passes and an SM100 build leave target runtime validation open.

**Per-line ruling**

| State | Record |
| --- | --- |
| PASS | Cite the measured job and the predicate it satisfied on the gate tree. |
| N/A | Remove a line only when its structural inapplicability emerges at runtime. |
| DEFERRED | Requires a measured ref pass in the same envelope, measured local non-response with an explanation, and a named later gate with a falsification test. Correctness and structural completion stay in M0. M0 is the terminal phase here, so every applicable line needs a final ruling. |
| INFEASIBLE | Give the metric-by-metric reference comparison and reachability evidence required by §6. |

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json` and official feedback] The submissions in the Worked Example regression matrix had incomplete coverage and are ineligible for promotion. Their grader detail is empty. Reproduce the failing dispatch and tail cases before attributing them to compiler, launch, layout, or bounds behavior. Treat the failure as evidence about the tested combination.

## 5. Global correctness / performance gate

- [ESTIMATE, frozen judge settings in `eval/leaderboard.py`] The card requires the specified shape and BF16 dtype, at least 0.99 matched elements under `|actual − ref| ≤ 1e-2 + 1e-2 × |ref|`, and its existing nonfinite and integrity verdicts for every workload. Use the card's own checker.
- Timing is the card's group geometric mean in the CUPTI kernel-span device window. Compare to the archived B200 `T_b` for the configured device target. Treat local device timings, host enqueue readings, and stall counters as diagnostics. Check route selection and masks after a missing workload, extra launch after a launch-count mismatch, and live ranges or CTA resource usage after a spill or resource violation.

## 6. Rules

- Freeze the signature and row topology at M0. Deliver substeps as build self-checks and file the closing gate separately on the measured tree. In the build phase, validate local steps by compile and probe. After green, record each delivery's eval and apply the performance watermark. For any multi-decision bundle, record shared budgets and the joint reading against the combined delivery ID.
- Mount each new launch-risk mechanism individually and rerun whole-machine smoke after each mount. If the same bundle fails whole-machine twice, unbundle it before retrying. Track any temporary failure-response substitution with the driver's placeholder/restored ledger and clear it before closing the gate.
- Mark observations `[MEASURED]` with their job or official record and use `[ESTIMATE]` for design values and derived budgets. Preserve the workload group, judge, timed boundary, and integrity checks.
- Read the card, local starting tree, permitted `prior/` artifacts, and certified hardware KB. Reuse code only where the applicable license permits. Oracle or sealed implementation bodies are off limits to the student. Public code is off limits to copying into the milestone, probes, or KB. Reject implementation-body disclosures under POLICY §4.
- Report INFEASIBLE through meta diagnosis only after the required metric-by-metric reference comparison and the driver's reachability check. A same-envelope reference pass calls for further diagnosis.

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

- [MEASURED, card definition] `H = 2048` and `epsilon = 1e-6` throughout. [ESTIMATE, starting values from the current Triton route] Use the following stripe counts and row groupings as initial values. Start with 4 warps and 1 stage. The dense streaming threshold starts at 256 rows, with two BF16 elements per 32-bit access word, unit feature strides, even row strides in BF16 elements, and four-byte alignment for all packed bases. Use these properties for dispatch and the UUIDs for validation.

| Workload | Batch | Official UUID | `T_b` in device ms | Starting mapping |
| --- | ---: | --- | ---: | --- |
| wl0 | 6 | `906efdc6-aa3b-4b4f-a291-3a2be509d354` | 0.00328 | 8 stripes per row |
| wl1 | 1 | `1526086b-0c06-41a1-b7b9-47b5cfc830d7` | 0.003264 | 16 stripes per row |
| wl2 | 34 | `78c9b621-e151-4fb2-9162-f1b39afe573a` | 0.0031995 | 4 stripes per row |
| wl3 | 79 | `7fd454c3-9611-4376-a920-3d1c30639790` | 0.003072 | 1 stripe per row |
| wl4 | 16,254 | `724a6dfa-06ff-45b7-9972-d174a0e23737` | 0.0385445 | 2 rows per CTA |
| wl5 | 12,383 | `5ede385e-9b04-4b49-903f-375a5180d815` | 0.0318875 | 2 rows per CTA with a one-row final tile |
| wl6 | 64 | `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc` | 0.002976 | 2 stripes per row |

Workload and `T_b` columns [MEASURED, `eval/leaderboard/problem.json`].

| Official B200 result [MEASURED, campaign and latest grader feedback] | Required diagnostic |
| --- | --- |
| 107709 · SOL 0.475321 · 6/7 timed · wl1 `RUNTIME_ERROR` | Batch 1: isolate the small-grid dispatch. Capture target, chosen variant, grid and immediate synchronized launch status on first and repeated calls. Record whether a failure occurs at compilation, module load, launch, or synchronization. Check complete, disjoint stripe stores. |
| 107781 · SOL 0.282006 · 5/7 timed · wl0 and wl5 `RUNTIME_ERROR` | Batch 6: repeat the SM100 dispatch checks for a multi-row replicated grid. Batch 12,383: check the final one-row tile, the actual alignment and strides of every packed operand, and the output guard on both packed and stride-aware paths. Check for invalid reads as well as wrong stores in the tail probe. |
| 107847 · SOL 0.530056 · 7/7 timed · latest completed | Full-coverage comparator for the next SM100 trial. The current tree still needs its own official run. |
| 106232 · SOL 0.615563 · 7/7 timed · best full seed | Retain this artifact for official comparison. The public leader, 104624 at SOL 0.721444, is the campaign goal. |

- [MEASURED, GB300 jobs 1795830921 and 1795831053] The current Triton tree passed the full card locally. The representative compact route used one launch per call and 16 B of shared scratch with zero recorded spill sectors. Exact failed-source runtime metadata, a dedicated same-tree smoke certificate, an all-route SM100 compilation record, and target execution and packed-tail guard readings for the delivery tree are still needed for the relevant gate lines or promotion.
