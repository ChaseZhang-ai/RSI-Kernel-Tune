# FlashInfer-Bench operator 002 milestone

## 0. Problem statement and target

- SOL-ExecBench kernel 211 fuses residual addition and row-wise RMS normalization. Use the workload group and behavioral reference in the frozen card. Development and scoring use the shared B200 SM100 route and the B200 v1.1 protocol.
- [MEASURED, preserved board baseline] The card's group geometric mean of the scoring baselines `T_b` is **0.030277095360309616 ms**. The per-workload `T_b` and hardware floors `T_SOL` are fixed card inputs. Measure the candidate in the native `device` window, the cold-L2 per-call CUPTI kernel span. Apply the preserved task threshold to the full-card device geometric mean.

target_ms: 0.0024644960
target_window: device

- [MEASURED, December 5 B200 v1.1 snapshot] Public leader **108191** has SOL **0.907405** and published latency **0.006819 ms**. [MEASURED, official submission 106240] The archived seed has SOL **0.840895** and **14/14 correct and timed**. The lead and archive are score comparisons. The first run in this campaign is pending.

## 1. Problem contract (Math Spec)

`run(hidden_states, residual, weight, output)` is destination-passing. Hidden states, residual and output are BF16 matrices of logical shape `[B, H]`. Weight is a BF16 vector of length `H`, shared across rows. Read the current inputs on each call and write only the supplied output. Honor the caller's device and current stream, supported strides and alignment, and the seed's empty-batch behavior.

For row `i` and column `j`, form `x[i,j] = fp32(hidden_states[i,j]) + fp32(residual[i,j])`. Compute `s[i] = rsqrt(mean_j(x[i,j]^2) + epsilon)` and write `output[i,j] = bf16((x[i,j] * s[i]) * fp32(weight[j]))`. Use FP32 addition, normalization and scaling before the final cast. The card constants and workload shapes are in the Worked Example.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
| --- | --- | --- |
| M0 | D0.1 establishes the untouched control. D0.2 uses that control to probe the two historical failure cases and price one follow-up. | M0-gate |

## 3. Decision details

### M0 — Establish a full-card B200 control

#### D0.1 Run the untouched seed

- **Action** — Verify the baseline seed against submission 106240's digest in `prior/B200_EVIDENCE.json`. Smoke the card dispatches on B200 before the gate evaluation. Include a stride-aware call outside the card when needed to exercise that route. Then run the untouched seed through the full card and record per-workload correctness, timed coverage, device latency and SOL, plus the group device geometric mean and mean SOL. Confirm the control with a same-window repeat once green.
- **Purpose** — Establish a current correctness and timing control. Preserve the full-pass seed as the fallback for any later variant.
- **Trigger** — The first B200 GPU run is pending. Prior official results establish provenance and supply comparisons.
- **Cost** — Untimed warmup and synchronized smoke, followed by the native full-card evaluation and a repeat. Use the shared B200 route for comparable readings.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Use executed smoke and launch activity, the source digest and the full-card result.

[ESTIMATE, supplied seed source] Keep the fused topology. Each aligned CTA computes a full FP32 row statistic and owns a disjoint slice of the output. More CTAs per row trade duplicate input reads and reduction work for parallelism on smaller batches. The CTA retains its row values locally through scaling. Warp leaders write FP32 partials to CTA-local shared scratch and the CTA folds them after a local rendezvous. The stride-aware route uses one fused row reduction with affine stride indexing. Both routes write the destination directly without an inter-CTA workspace or intermediate tensor ABI. The Worked Example gives the seed launch footprints.

**Intermediate consumption-path ledger** — No MMA or quantized intermediate. The shared scratch carries only warp-reduction partials from their producers to the CTA-local fold.

- [SYNC: none] The rendezvous is local to the reduction, with no cross-role supply handoff.
- [GATHER: none] Input and output addresses are affine.
- [PHASE: none] The reduction has no same-role MMA consumer warpgroups.

#### D0.2 Probe the two archived failure cases and price one follow-up

- **Action** — After the first full-card run, probe the exact card workloads listed in the Worked Example with the untouched seed. Use a fresh process and a recorded input seed for each case. Record B200/toolchain and source identity, actual dispatch and launch geometry, device and stream, and shapes, strides and pointer alignment of both inputs, weight and output. Capture the first failure or last completed stage through import, compile or module load, dispatch or enqueue, stream synchronization and numerical check. Use the full-card result for timing status. If a probe implicates layout or pointer alignment, vary just that property on a separate valid fixture and record the actual dispatch again. Keep all probes and synchronization outside the benchmark window.
- **Purpose** — Establish whether the documented workload conditions cause a failure on today's control. Record archived failures as unreproduced on the seed when its probes pass. The archived failing stages remain unknown unless independently established.
- **Trigger** — Official trials 107844 and 107464 each reported a runtime error with empty detail. Use their IDs and the card entries to select diagnostics only.
- **Cost** — Two targeted workload probes plus a single-property follow-up only when indicated. Once 14/14 is green, use the price below to choose at most one first performance A/B for the next decision. A failed seed run takes priority over performance work.
- **Depends on:** ⇐ D0.1.
- **Verification** — [VERIFY: correctness] Attach the two stage logs and the matching card outcomes. Use the repeated full-card seed readings to record the performance priority or the reason to defer it.

**First performance direction.** If the large-row group has the greatest reproducible SOL headroom and the streaming CTA shows register pressure or spill traffic, price moving the weight load closer to the output multiply. The seed loads weights before reducing the row. Moving the load later can shorten their live range while preserving the same fused ownership, BF16 traffic and FP32 math. The cost is lost overlap with the reduction and a possible load-to-use stall. Compare one scheduling change against the seed, with identical launch geometry and cache policy. Check register use, spill traffic and latency on representative large cases outside the gate, then use the unchanged full card for paired A/B timing. The Worked Example prices the opportunity. If the seed lacks the predicted pressure or the measured savings do not repeat, retain it and report the workload group with the greatest measured headroom for the next decision.

### M0-gate

- [ ] **Prerequisite** [VERIFY: correctness] — A synchronized B200 whole-machine smoke certificate covers the seed's card dispatches, with an auxiliary stride-aware probe if needed. Every exercised path lowers, launches and completes before timed evaluation.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — [ESTIMATE, supplied seed topology] Executed launch activity outside the timed window shows exactly one device kernel per nonempty call on each exercised route and the expected CTA footprint in the Worked Example. A mismatched route, extra launch or synchronization failure keeps the gate open.
- [ ] **Correctness and coverage** [VERIFY: correctness] — [MEASURED, archived 106240 coverage requirement] The untouched control passes the frozen judge and produces valid device timing on **14/14** workloads. Attach the measured full-card result and the two diagnostic records. M0 uses timing to establish the control and price experiments.

Record PASS with the job or probe evidence. N/A applies only to an intrinsically inapplicable line identified at runtime. A missed mechanism line requires attribution even if the end-to-end result passes. DEFERRED requires measured reference reachability in the same envelope, measured non-response with a mechanism explanation, and a named receiving gate and falsifying lever. M0 has no receiving gate in this milestone. Correctness and structural completion are rigid.

## 4. Known dead ends

[MEASURED, official 107844 and 107464] Both archived trials had incomplete coverage. Their aggregate SOL and runtime-error statuses establish neither a failing instruction nor a shared cause. The archived collection result in `prior/baseline-b200.json` also has a missing timing case. There are no new runtime results for this lineage.

## 5. Global correctness / performance gate

- Use the frozen card judge for every workload, including its input rounds, tolerance and output sanity requirements. [ESTIMATE, card defaults] Require at least 99% of elements to satisfy `abs(output - ref) <= 0.01 + 0.01 * abs(ref)` where the workload supplies no override. Preserve shape, dtype, finite-value and zero-output checks.
- Keep the same full workload group, cold-L2 sampling and native device boundary. Evaluate the device geometric mean against `target_ms`. Use the card's mean of per-workload SOL values for the score comparison. Require every workload to be correct and timed before performance promotion. The coordinator handles official evaluation and promotion.

## 6. Rules

- Use build self-checks for the substeps and record build-only rounds as NEUTRAL where applicable. Submit `M0-gate` as its own row on the delivered tree. After green, record one reading per evaluated change, confirm gains beyond run-to-run noise and revert clear regressions. Record shared budgets and knobs for bundles, join their decision IDs with `+`, and rule on the bundle as a unit.
- Add high-risk runtime mechanisms one at a time with a synchronized smoke after each. Unbundle the same multi-decision change after two whole-machine failures. Freeze the public signature and fused resource topology on gate closure.
- Mark observed numbers `[MEASURED]` with the job, probe or official submission. Mark estimates `[ESTIMATE]` with their assumptions or derivation. Keep validation, profiling and diagnostic synchronization outside the benchmark window.
- Use the student card, own seed, public behavior contract, `prior/B200_EVIDENCE.json` and `prior/baseline-b200.json`. Preserve attribution. Reject copied referee or foreign kernel code and any benchmark-dependent special case. Dispatch by general input properties and supported SM100 runtime capabilities. Keep every call dependent on its actual inputs. Preserve the card's inputs, judge, timing and scoring.
- A verified reachability failure requires a metric-by-metric comparison in the same resource envelope and the native meta diagnosis `cause_class: INFEASIBLE` with its measured counter-proof. A local failure is a diagnostic result.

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

[ESTIMATE, frozen card constants and workload list] `H = 4096` and `epsilon = 1e-5`. The batches from `wl0` through `wl13` are `7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509, 15`.

[ESTIMATE, seed source] With contiguous tensors and all four pointers 32-byte aligned, the seed launches 4 CTAs per row through batch 16 inclusive, 2 through batch 170 inclusive, and 1 thereafter. CTA widths are 256, 256 and 128 threads, with vector widths of 16, 16 and 8 BF16 values and explicit partial scratch of 32, 32 and 16 bytes per CTA, respectively. The stride-aware route uses one CTA per row with four warps and the actual tensor strides.

| Probe order | Official archived observation | Exact workload | Seed expectation for aligned contiguous tensors |
| --- | --- | --- | --- |
| Latest incomplete | [MEASURED, 107844] SOL 0.732161, 13/14 timed, `RUNTIME_ERROR` | `wl3`, batch 170, `788c4d95-4e75-49c4-bf79-a00594161842` | [ESTIMATE, seed source] 340 CTAs, 256 threads each |
| Best incomplete | [MEASURED, 107464] SOL 0.739104, 13/14 timed, `RUNTIME_ERROR` | `wl0`, batch 7, `9f5150a0-744c-4699-a970-f15b0ea14a38` | [ESTIMATE, seed source] 28 CTAs, 256 threads each |

**Opportunity estimate.** [MEASURED, archival collection 106071 in `prior/baseline-b200.json`] The five large cases (`wl4, wl5, wl8, wl9, wl12`) took 33.472–53.096 µs and each scored about 0.746–0.758. These workload timings belong to the collection trial. The standalone 106240 record provides aggregate SOL and coverage. [ESTIMATE, sensitivity at those collection timings] Saving 5% on each of the five large cases would raise mean SOL by about 0.029 and lower the full-card device geometric mean by about 1.8% if the other nine timings held. The score estimate uses the per-workload formula `S = 1 / (1 + (T_k - T_SOL) / (T_b - T_SOL))`. The latency factor is `0.95^(5/14)`. Recompute the price with today's full-card seed timings before spending a performance round.
