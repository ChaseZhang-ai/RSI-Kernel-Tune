# rsi-fb-026 milestone

## 0. Problem statement and target

- **Operator** — Row-wise RMS normalization with a shared feature weight. The frozen workload group is listed in the Worked Example.
- **Correctness reference** — The eager FP32 math in `eval/leaderboard/problem.json`, called by `eval/leaderboard.py`. The frozen timed boundary is in `window.toml`.
- **Performance reference** — [MEASURED] SOL-ExecBench board scoring baseline `T_b` on B200, 0.02049079642723441 ms device geomean over the frozen group (`arch_baseline.json`, `cupti_kernel_span`). The eager golden reference supplies correctness. The staged Triton entry supplies M0 architecture evidence.
- **Hardware** — Official B200 (SM100, 148 SMs), local GB300 (SM103, 152 SMs), with the card's 1500 MHz graphics and 3996 MHz memory lock. The hardware profiles in `prior/HARDWARE.md` and `agent/student.md` specify an 8 TB/s peak HBM bandwidth. Use the device capability and queried SM count for device-sensitive choices. The reduction has no tensor-core dependency.
- **Target** — Use the governor's configured device stop threshold (`student/governor_ledger.jsonl`, policy row). The ratio to the board baseline uses the same workload group and timing window.

target_ms: 0.001858118
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states` | `[B, H]` | BF16, contiguous row-major |
| `weight` | `[H]` | BF16, contiguous and shared across rows |
| `output` | `[B, H]` | BF16, contiguous row-major, allocated by the caller |

- For each row \(r\), \(q_r = H^{-1}\sum_{c=0}^{H-1} x_{r,c}^{2}\) and \(y_{r,c} = \operatorname{bf16}((x_{r,c}(q_r+\epsilon)^{-1/2})w_c)\). The golden reference evaluates the statistic and scaling in FP32. The frozen definition supplies \(\epsilon\), recorded in the Worked Example.
- The destination-passing interface is `run(hidden_states, weight, output)`. Its result is the completed contents of `output` for all rows.

## 2. Decision DAG + phase order

| Phase | Goal | Dependencies |
|---|---|---|
| M0 | Evaluate the staged fused normalization across the frozen group. The precision and output contract determine the row ownership and the local live set. | `D0.1 → D0.2 → D0.3 → M0-gate` |

- Reuse the staged `kernel.py` to deliver decisions it already satisfies. Record their evidence and supply only any missing foundation work.
- **Mechanism evidence** — The governed board baseline supplies timing. [MEASURED, job 1795757135] The separate local startup profile of the staged entry on the representative workload records the launch dimensions, no static shared memory, 64 B/block dynamic shared memory, and zero local load/store sectors (`.jobs/1795757135/log.txt`). The startup job repeats the entry for profiling. The M0 launch-count predicate applies to one invocation.
- NCU comparisons are advisory beyond the launch geometry. Report compiler-reported spills and shared-memory use by dispatch regime when available. The startup profile covers the representative workload. The other launch geometries follow the staged configuration in the Worked Example.

## 3. Decision details

### D0.1 Fused row normalization and precision

- **Action** — [VERIFY: correctness] Fuse the row statistic, inverse RMS and weighted BF16 output in the existing destination-passing launch, using FP32 arithmetic through the weighted result.
- **Purpose** — Compute the golden row normalization within the frozen output ABI. Keep the row statistic within the launch with zero cross-kernel workspace.
- **Trigger condition** — Each call covered by the frozen card.
- **Cost** — A full reduction over the valid features precedes scaling. A CTA retains input values needed by its output lanes through the reduction.
- **Depends on** — None.

### D0.2 Row and output-slice ownership

- **Action** — [VERIFY: ncu-direct] Use the staged dispatch and warp budgets in the Worked Example. At low batch, replicate the full-row statistic with disjoint output slices. Use full-row ownership in the other regimes.
- **Purpose** — Expose additional CTAs where rows alone provide little parallelism and keep output ownership unique at every batch size.
- **Trigger condition** — Select the staged replica count or full-row regime by the batch predicates in the Worked Example.
- **Cost** — With replica count \(P\), each row has \(P\) full reductions and \(P\) logical passes over the input. The owned output slices collectively cover \(H\) features once.
- **Depends on** — ⇐ D0.1.

### D0.3 CTA-local reduction and live set

- **Action** — [VERIFY: none] Keep the staged reduction state CTA-local with register-resident input values across the row statistic and compiler-managed exchange of partial reduction values. Use the padded whole-row tile or exact-width segments specified in the Worked Example.
- **Purpose** — Bound the working set while preserving the fused data flow and all valid contributions to the row statistic.
- **Trigger condition** — Every CTA completes the statistic for its assigned row before producing its owned output slice.
- **Cost** — [ESTIMATE] In the padded regime the logical input live set is bounded by the padded width, with out-of-row elements contributing zero. In the segmented regime the live set consists of one row of BF16 input, one FP32 partial tile of segment width and CTA reduction state. During output the normalized row scalar and current weight slice replace the reduction state. End the temporary FP32 input live range after its contribution and the output live range after its store. Compiler allocation determines physical register use.
- **Depends on** — ⇐ D0.2.
- **Resource-topology contract** — MMA intermediate consumption-path ledger: none. Explicit shared exchange buffers: none. The compiler's CTA reduction scratch is local to each launch block and lives through its reduction. Affine addresses and a single cooperative CTA reduction require no producer/consumer handoff or alternating consumer phases. [SYNC: none] [GATHER: none] [PHASE: none]

### M0-gate

- [ ] **Entry smoke** — Obtain a passing whole-machine GPU smoke certificate for the current delivery. Invoke `run` at each frozen shape, confirm lowering and synchronized launch completion, and record the job's `PROBE PASS max_diff=n/a`. Numerical comparison belongs to the gate eval.
- [ ] **Correctness** — [VERIFY: correctness] The unchanged evaluator reports PASS over the complete frozen group under §5.
- [ ] **Mechanism-verification line** — [VERIFY: ncu-direct] [ESTIMATE] Expect one GPU compute launch per invocation on each frozen workload, from the fused row-local data flow in D0.1. On the representative workload, match the D0.2 grid and block geometry in the Worked Example [MEASURED, job 1795757135]. Use a GPU launch trace or job-produced launch profile of the current delivery with setup and warm-up outside the observed invocation. Record the actual count and representative geometry in the probe or profile result. An extra launch or missing replica dimension falsifies the intended mechanism.
- [ ] **Timing reading** — Record the frozen card's device-time geomean against the measured board baseline. M0 closure depends on the smoke, correctness and architecture findings. The driver applies the separate §0 stop threshold.
- **Ruling** — A numerical PASS with a mechanism miss leaves M0 open. Fix the mismatched launch or re-attribute the reading against the profile. Record each passing line once as `PASS: <line> [MEASURED, job N] <observation>`. Use DEFERRED only with measured reference reachability in the same envelope, measured local non-response with causal explanation, and a named later gate whose mechanism will falsify or close the line. Correctness and structural completion are rigid. Use N/A only to remove a line discovered at runtime to be structurally inapplicable. A line still unresolved at the final gate requires a measured closure or an INFEASIBLE ruling under §6.

## 4. Known dead ends

- None recorded. The diagnosis has no evaluated student iteration.

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Output correctness | The frozen SOL-ExecBench evaluator checks every workload and round against the eager reference, including shape, dtype and sanity checks. Card defaults in `eval/leaderboard.py` are `max_atol=1e-2`, `max_rtol=1e-2`, and matched ratio at least `0.99` under \(\lvert d\rvert\le\mathrm{atol}+\mathrm{rtol}\lvert\mathrm{ref}\rvert\). These are evaluator constants. |
| Launch footprint | Record the launch count and the representative grid/block in the M0 gate. A mismatch directs investigation to the fused entry or the batch dispatch. |
| Device performance | Time the complete frozen group with the existing CUPTI span protocol, including its pre-call L2 flush outside the timed span, and use the device geomean. The §0 threshold is the driver stop line. Official B200 determines the board score. |

## 6. Rules

- Follow the phase and dependency order. Sub-steps have flexible delivery granularity and build self-checks. The closing gate is a standalone row. Before green, build rows are NEUTRAL and local checks use GPU probes. After green, record the whole-eval reading per delivered tree and reuse that reading for an unchanged gate row. Preserve the frozen destination-passing signature throughout. The resource topology freezes at M0 closure.
- If one bundle FAILs twice in a row, unbundle before retrying. Keep a ledger of shared budgets and knobs, join bundled decision IDs with `+`, and record a reverted bundle under its composite ID. Mount any high-risk runtime mechanism individually with smoke coverage. Clear any placeholder ledger via `[RESTORED: D<x>.<y>]` before submitting the gate.
- Post-green, keep the measured performance watermark within noise and preserve correctness. Record GPU evidence as `[MEASURED, job N]` and analytic expectations as `[ESTIMATE]` with their derivation. Preserve the frozen card, evaluator and timing contract. Compile portable source for the detected device, cross-check SM100 and use official B200 validation for the final board result.
- **Source boundary** — Read the staged operator files, permitted licensed `prior/` material, and approved `hw_kb/` entries. Follow the run's source denylist in `loop.toml` and the harness's access hooks for protected reference sources, oracle material and teacher-only trees. Reject copied online code in the milestone, KB and probes, and reject implementation bodies in the milestone. Mark reused implementation code with its permitted provenance.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and a same-window reachability counter-proof before declaring infeasibility. The driver processes a meta diagnosis of `cause_class: INFEASIBLE` only with BLOCKED reachability and an optimistic floor greater than `1.20 × target` (template policy). Escalate an unresolved M0 contract to meta with the observed mechanism mismatch.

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

- **Frozen shape and epsilon** — `H=7168`, BF16 inputs/output and `epsilon=1e-6` per `eval/leaderboard/problem.json`.
- **Staged dispatch** — [ESTIMATE] Source-derived configuration from the staged `kernel.py`, byte-identical to `prior/submission.py`. The replicated path is used for `B ≤ 64`, the padded full-row path for `64 < B < 1024`, and the segmented full-row path for `B ≥ 1024`. Replica counts are 14 for `B=1`, 7 for `1 < B ≤ 7`, 4 for `7 < B ≤ 32`, and 2 for `32 < B ≤ 64`. Each replica owns `H/P` features. The padded reduction width is 8192, with 7168 valid features. The segmented row uses 7 segments of width 1024. The intended grids follow from one CTA per row and replica, with 32 threads per warp. Timings in the last column are frozen board measurements from the workload card.

| Workload | Batch | Regime | Grid | Warps per CTA | Features owned per CTA | Board `T_b` (ms) [MEASURED] |
|---|---:|---|---|---:|---:|---:|
| wl0 | 7 | Replicated | (7, 7, 1) | 16 | 1024 | 0.01312 |
| wl1 | 1 | Replicated | (1, 14, 1) | 16 | 512 | 0.013856 |
| wl2 | 32 | Replicated | (32, 4, 1) | 16 | 1792 | 0.0119355 |
| wl3 | 18 | Replicated | (18, 4, 1) | 16 | 1792 | 0.011872 |
| wl4 | 539 | Padded full row | (539, 1, 1) | 8 | 7168 | 0.01312 |
| wl5 | 14521 | Segmented full row | (14521, 1, 1) | 4 | 7168 | 0.095616 |
| wl6 | 11949 | Segmented full row | (11949, 1, 1) | 4 | 7168 | 0.081008 |
| wl7 | 64 | Replicated | (64, 2, 1) | 16 | 3584 | 0.0118725 |

- **Representative launch** — [MEASURED, job 1795757135] `wl0` uses grid `(7, 7, 1)` and block `(512, 1, 1)` at the locked local clocks.
