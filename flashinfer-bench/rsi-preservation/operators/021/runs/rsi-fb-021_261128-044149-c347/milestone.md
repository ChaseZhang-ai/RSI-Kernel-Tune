# rsi-fb-021 milestone

## 0. Problem statement and target

target_ms: 0.0011047816
target_window: device

- **Operator** — Row-wise RMS normalization with a shared BF16 weight vector and a destination-passing output. The fixed workload set is in Worked Example.
- **Architecture timing reference** — [MEASURED, official B200 board] `arch_baseline.json` records the card's scoring baseline T_b at 0.007630718620647171 ms, the group geometric mean in the per-call CUPTI device window. This baseline supplies timing only. The card has no reference NCU signature.
- **Target basis** — [MEASURED, official B200 board] The configured threshold above equals the geometric mean of the card's per-workload T_SOL values to the configured precision. Read the threshold from the task configuration and use the card's unscoped device window. The definition's eager reference supplies the numerical golden output.
- **Official score** — [MEASURED, official B200 submissions 104768 and 106090] The public leader is 0.79982 SOL. The historical full-coverage best is 0.660685 SOL. Use official full-coverage B200 results for candidate ranking.
- **Hardware** — The target is B200 (SM100/SM100a). The local GB300 (SM103) is for correctness, compilation and launch diagnosis. Apply the B200 budgets in `prior/HARDWARE.md` to both targets. Use the smaller of `FK_TARGET_SMS` and the queried SM count when sizing persistent grids, split counts or per-SM scratch. Use the queried count when the override is absent.

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, weight, output)` writes the preallocated output. For row count `B` and hidden width `H`, hidden states and output have shape `(B, H)`, and weight has shape `(H,)`. All three tensors are BF16. Use the card's tensor construction and layout.
- **Math** — For each row, compute the mean of the squared activation values across its columns, add epsilon as specified in Worked Example, and take the reciprocal square root. Multiply each activation by that row's reciprocal RMS and its column's weight. The golden uses FP32 for the inputs, mean square, reciprocal RMS and both multiplies, followed by the BF16 output conversion.

## 2. Decision DAG + phase order

| Phase | Goal | Closing gate |
| --- | --- | --- |
| M0 | Establish the runnable row-normalization path and isolate the official workload failures against the full-coverage launch control. | M0-gate |

D0.1 is the root. Submit M0-gate after delivering D0.1 and obtaining the whole-machine smoke certificate.

## 3. Decision details

### M0 — Runnable architecture and workload coverage

#### D0.1 — Isolate and repair workload launch failures [VERIFY: correctness]

- **Action** — Reproduce the reported failures with the card's workload construction and synchronized launch checks, using the checked-in full-coverage seed as the control, then deliver the smallest SM100-compatible repair supported by the result.
- **Purpose** — Establish which combination of source, tensor properties and runtime phase causes the coverage loss. Keep the seed available as the control while testing the affected path.
- **Trigger condition** — Start with the runtime-error cases in Worked Example, led by the strongest incomplete submission and then the latest completed submission. For each case, run the exact failed artifact when available as an authorized prior and verify its source hash against `prior/B200_CAMPAIGN.json`. Compare it to the control on the same card inputs and destination allocation. Report an unavailable exact artifact or a failure that does not reproduce as unresolved. A repair or permanent fallback requires an isolated failing path or a demonstrated unsupported prerequisite. Derive any fallback predicate from the verified shape, stride, alignment, dtype or runtime property and test where it selects each path. An official failure label alone does not identify the prerequisite.
- **Cost** — The probe costs isolated launches, synchronization and compilation. A fallback adds dispatch and may change occupancy or memory traffic on the affected path. Account for compiled registers, shared memory, launch geometry and any scratch against the B200 limits. A repair hypothesis is falsified if the failing condition persists, the control also fails under the same conditions, or the candidate loses coverage elsewhere.
- **Depends on** — None.

**Architecture contract**

- Use the seed's direct, single-launch row-local reduction and output write. Keep each row's reduction and scale application in the same CTA, with FP32 accumulation and BF16 output. Preserve the seed's dispatch for unaffected inputs and validate any changed launch regime under the B200 bounds. Keep the destination-passing ABI and zero inter-CTA scratch.
- The row reduction holds activation fragments and FP32 row statistics through rescaling, followed by output conversion and write. Intermediate MMA consumption ledger and MMA exchange-buffer inventory are empty.
- [SYNC: none] Row-local cooperation has no cross-role supply handoff. [GATHER: none] Activation, weight and output addresses follow their tensor coordinates. [PHASE: none] Each row is independent.

**Launch isolation**

- Use a fresh process for each implementation and workload pair. Capture actual input and output shapes, strides, dtypes, pointer alignment, export/import and compiler target, and the selected grid and block configuration. Record the first failing phase across import, lowering, synchronized first launch and repeated calls with the card's shifted allocations. Use synchronization only in the diagnostic probe. If a local launch faults, use the student's runtime crash triage on the smallest reproducer.
- Cross-compile the exported path for SM100 where the job toolchain supports it and inspect the compiled resources. Record GB300 smoke and official B200 results separately. If the failure remains unresolved and the seed passes the smoke, deliver the verified seed as the runnable control and record which exact comparison is missing. Official B200 coverage for a changed artifact requires its own official evaluation.

#### M0 Gate

- [ ] **Prerequisite** — Obtain a whole-machine smoke probe PASS on the delivered tree. Every kernel path selected by the card's full workload set must lower and complete a synchronized launch with its actual workload tensors and preallocated output. This probe certifies launch completion.
- [ ] **Mechanism-verification line** — Require zero runtime errors and synchronized completion for the priority workloads on the delivered path, matching the full-coverage control [MEASURED, official B200 submission 106241]. Attach the per-workload probe verdicts and selected launch path. Confirm the launch footprint and B200 resource bounds from compiled metadata when available. A launch failure falsifies coverage even if the timing of other workloads passes.
- [ ] **Correctness [VERIFY: correctness]** — Pass the card's unscoped SOL-ExecBench correctness run against the definition reference for every workload, including §5's tensor checks.

## 4. Known dead ends

- The current run has no evaluated decisions. The official runtime-error cases in Worked Example supply repro inputs. Their grader details are empty.

## 5. Global correctness / performance gate

- **Correctness** — Use the card's output shape, dtype, finite-value and nonzero-output checks and its per-workload tolerance. [MEASURED, card defaults in `eval/leaderboard.py`] The elementwise bound is `1e-2 + 1e-2 × abs(reference)` with a required matched fraction of at least 0.99 and any workload overrides applied by the card.
- **Timing** — Use the unscoped workload group, the card's cold-L2 per-call CUPTI span, and its workload geometric mean. Apply the timing threshold in §0 to that window. The M0 closing gate is the smoke, mechanism and correctness checklist in §3.
- **Official evaluation** — Require full workload coverage before ranking by B200 SOL. Compare the resulting score with the B200 reference points in §0. Local timings are diagnostic.

## 6. Rules

- Deliver any number of dependency-ready decisions per commit and submit the closing gate as its own row. Record one reading per evaluated commit with its source. Build-phase delivery rows are NEUTRAL and the gate supplies the full evaluation. Mount each new high-risk runtime mechanism separately and smoke-test it. If the same bundle fails twice, unbundle before retrying it. Record a bundle's shared resources and knobs under its composite decision ID. Attribute its verdict to the complete bundle.
- Freeze the interface and resource topology at M0 acceptance. Record [MEASURED] readings with their job, source or submission and use [ESTIMATE] with a derivation for forecasts. Treat a demonstrated predicate fallback as part of the delivered contract.
- **Gate rulings** — Record a clean PASS in one line with [MEASURED] evidence. Use N/A to remove a structurally inapplicable line discovered at runtime. DEFERRED requires measured same-envelope reference reachability, measured local nonresponse with an explanation, and a named receiving gate and mechanism with a falsification criterion. The last gate resolves every deferred item. INFEASIBLE requires a metric-by-metric comparison with the reference and the approved reachability counter-proof. Meta's INFEASIBLE diagnosis is the stop channel.
- **Source boundary** — Read the current workspace kernel, the card and harness, the designated knowledge base and authorized `prior/` inputs. Use the seeded artifact in place. Before reusing code from another artifact, verify its redistribution license. Keep sealed scoring reference implementations, protected source paths and other branches outside the read set. Use public material to understand mechanisms and certify those mechanisms under the GPU KB rules. Reject copied online code, protected implementation bodies and harness edits.

### Tightness rules for performance metric lines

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

[MEASURED, fixed card definition and workload records in `eval/leaderboard/problem.json`] The common hidden width is 128 and epsilon is 1e-6. The full batch set in card order is:

| Workload | Rows | Workload | Rows |
| --- | ---: | --- | ---: |
| wl0 | 192 | wl7 | 316 |
| wl1 | 24 | wl8 | 520128 |
| wl2 | 32 | wl9 | 65016 |
| wl3 | 4 | wl10 | 396256 |
| wl4 | 1088 | wl11 | 49532 |
| wl5 | 136 | wl12 | 2048 |
| wl6 | 2528 | wl13 | 256 |

[MEASURED, official B200 results in `prior/B200_CAMPAIGN.json` and the live feedback] D0.1 runs the priority comparisons in this order. Individual workloads can be isolated with the card's `FK_LB_WORKLOAD_SCOPE` selector.

| Order | Case | UUID | Official runtime-error evidence |
| --- | --- | --- | --- |
| 1 | wl6, 2528 rows | `1e5d6f59-edbc-4d45-8edf-5599001cc270` | 107784 scored 0.584153 SOL with 13/14 timed, the strongest incomplete trial. |
| 2 | wl12, 2048 rows | `1a7fa8e1-ba96-443e-b697-6f2436a130d6` | 107871 scored 0.555174 SOL with 12/14 timed, the latest completed trial. |
| 3 | wl13, 256 rows | `d48fe9d2-1e43-418c-835c-0948ee76535b` | The error occurred in both 107871 and 107837. The latter scored 0.551227 SOL with 12/14 timed. |

[MEASURED, official B200 submission 106241] The checked-in `kernel.py` and `prior/submission.py` match its recorded source hash. This control scored 0.64291 SOL with 14/14 timed.
