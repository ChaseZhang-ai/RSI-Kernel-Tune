# RMSNorm milestone

## 0. Problem statement and target

| Item | Contract |
|---|---|
| Operator | Row-wise RMSNorm with a channel-wise weight shared across rows. The frozen workload group is listed in the Worked Example. |
| Reference and judging | `eval/leaderboard/problem.json` supplies the eager FP32-compute golden reference. `eval/bench.py` and `eval/leaderboard.py` run the card's correctness and timing protocol via `gpu_entry.sh`. `eval/ncu_run.py` profiles the delivered implementation. |
| Timing anchor | [MEASURED] `arch_baseline.json` archives the B200 board scoring baseline `T_b` as a full-group device-window geomean. The archive supplies timing only. The eager golden reference is used for correctness. |
| Target | Match the archived device-window baseline at the run's default equivalence ratio. Use full-coverage official B200 SOL to rank candidates against the campaign seed and public leader. |
| Hardware | Target B200 (SM100/SM100a), with GB300 (SM103) for local correctness, compatibility and diagnostics. Use the B200 ceilings in `prior/HARDWARE.md`, account for concurrent CTAs and clamp `FK_TARGET_SMS` to the queried device SM count when set. Use the queried count when the override is absent. |

target_ms: 0.014883222483670928
target_window: device

## 1. Problem contract (Math Spec)

| Name | Shape | Storage | Role |
|---|---|---|---|
| `hidden_states` | `[B, H]` | BF16 | Row and channel axes |
| `weight` | `[H]` | BF16 | Channel weights broadcast across rows |
| `output` | `[B, H]` | BF16 | Destination written by `run(hidden_states, weight, output)` |

For each row, the inverse RMS is the reciprocal square root of the mean of the squared FP32 input values plus the card's fixed epsilon. The FP32 output value at each channel is the input times that row's inverse RMS times the channel weight. Convert the result to BF16 for the destination. Use the tensor strides for addressing.

## 2. Decision DAG + phase order

| Phase | DAG | Delivery |
|---|---|---|
| M0 | `D0.1 → M0-gate` | Runnable fused topology, stride-aware destination-passing ABI and resource conformance. Freeze the ABI and topology at closure. |

## 3. Decision details

### D0.1 Fused row RMSNorm topology

- **Action** — Use one fused Triton launch per nonempty call with a CTA-local full-row FP32 statistic and direct BF16 output ownership. [VERIFY: ncu-direct] [VERIFY: correctness]
- **Purpose** — Keep the statistic and normalization in the same launch and eliminate global intermediates. This lets streaming rows proceed independently and lets a sparse grid add output owners without an inter-CTA reduction.
- **Trigger condition** — Apply on every official workload. Use disjoint output slices only in the sparse-row regime when the selected partition count adds CTAs within the effective SM budget. Each slice owner still reduces the full row. A whole-row owner handles the other regime. Use the same semantics for shifted pointers and supported strides.
- **Cost** — [ESTIMATE] With `P` owners per row, the CTA-level activation read and reduction work multiply by `P` relative to one owner, before cache effects. For each row, each owner reads only the weight slice for its destination slice. The multiwarp reduction needs CTA-local scalar scratch and a rendezvous. Activation values and reduction temporaries compete for register residency. Account for spills, allocation rounding and concurrent CTA resources on SM100. See the Worked Example for starting values and their evidence.
- **Depends on** — Root. Uses the ABI and arithmetic in §1 and the target envelope in §0.

[SYNC: none] CTA-local statistic exchange uses cooperative reduction within the same group of threads.
[GATHER: none] Tensor addresses are affine in row and channel with the given strides.
[PHASE: none] The same CTA owns the statistic and its epilogue through completion.

| Intermediate consumption-path ledger | Ownership, lifetime and path | Evidence and expected cost |
|---|---|---|
| Activation and weighted output | The owner CTA keeps its activation values live across the reduction through their use in the epilogue. FP32 output temporaries end at BF16 conversion. Direct destination stores consume the owned slice. | [ESTIMATE] Live input scales with row width per CTA. Weight values may be issued independently where register headroom permits. Confirm spills and the SM100 residency bound from compilation. |
| Warp partials across the CTA reduction | [SOURCE: smem] Participating warps publish FP32 scalar partials and the CTA reduction consumes them through compiler-managed shared stores and loads. The buffer lives through the local statistic exchange. | [ESTIMATE] One scalar contribution per warp before compiler layout and padding. [MEASURED, job 1795819764] The representative GB300 candidate has a small dynamic-shared allocation and zero static shared memory. This reading establishes allocation size for that launch. |
| Final row inverse RMS | CTA-local scalar consumed by the owner's output lanes. Every owner computes its own statistic from the full row. There is no inter-CTA handoff or global scratch. | [ESTIMATE] Replication adds reduction work per extra owner and removes a global handoff. The launch-count and output-dependence checks below test the contract. |

### M0 Gate (M0-gate)

- [ ] **Whole-machine smoke prerequisite.** Obtain a GPU smoke certificate on the delivery tree. Every dispatch regime must lower and complete a synchronized launch on every official workload before submitting this gate. Include the runtime-error cases identified in the Worked Example.
- [ ] **Correctness.** [VERIFY: correctness] The frozen board judge passes the entire workload group with the original input and destination checks. Cross-compile the exported specializations for SM100 and confirm the resource envelope.
- [ ] **Mechanism-verification line.** [VERIFY: ncu-direct] [ESTIMATE] Require one device kernel launch per nonempty call, derived from the fused topology. Check `total_launches / profiled_calls = 1` with `kernel_count = 1` in the isolated window. For a partitioned workload, the launched grid must have `B × P` CTAs with `B × P ≤ effective_sms`. The unpartitioned grid has `B` CTAs. Use a per-call CUPTI activity trace or a certified launch probe if the NCU summary is unavailable. A second launch, an unexpected grid, or a global intermediate falsifies the claimed delivery.
- [ ] **Full-row dependency.** [VERIFY: correctness] In the partitioned regime, perturb input outside an output owner's slice and compare that slice to the resulting golden output. Choose the perturbation so the expected change is visible at BF16 precision. Check complete destination coverage and that a different row is unchanged. Record the GPU probe verdict.
- [ ] **Resource conformance.** [VERIFY: ncu-direct] [ESTIMATE] Confirm that static plus dynamic shared memory accounts only for CTA-local scalar exchange and allocation padding, with zero local spill load and store sectors. For uncovered specializations, use SM100 compiler spill and resource metadata with the launch smoke. Extra staging, spill traffic or a budget violation falsifies the resource contract. Exact compiler allocation values are report evidence.

Record the full-group device geomean beside the archived `T_b` in the same window. The M0 gate closes on smoke, correctness and topology. The archive supplies no B200 structural band. A successful timing or correctness result with a failed mechanism check leaves M0 open for attribution.

| Gate ruling | Evidence and disposition |
|---|---|
| PASS | Record the passing reading and job or probe ID in one line. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate whose first test can falsify the contract. M0 is the last structural milestone here. Resolve discrepancies at M0, with a final PASS or substantiated INFEASIBLE ruling for any deferred line. |
| INFEASIBLE | Apply §6 using a metric-by-metric counter-proof and the driver's diagnosis channel. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. Missing B200 measurements leave the comparison unmeasured. |

## 4. Known dead ends

| Observation | Scope |
|---|---|
| [MEASURED] The B200 campaign shows runtime errors on both sparse and streaming workloads in incomplete trials. | The recorded verdicts identify coverage failures. The failing cases and submission IDs are in the Worked Example. Diagnose the workload and its prerequisites before attributing a cause to a dispatch regime. |

## 5. Global correctness / performance gate

- Use the per-workload tolerance and sanity rules implemented by `eval/leaderboard.py`, including its frozen defaults where the workload has no override. Every workload must pass correctness and produce valid timing activity for an official B200 comparison.
- The device reading is the geomean of single-call CUPTI kernel spans over the frozen workload group, with the card's cold-L2 protocol. Report it alongside archived `T_b` and use official B200 SOL for candidate promotion. Use local launch, resource and timing observations for diagnosis.
- On a runtime failure, replay the UUID's card shape and check actual strides, pointer alignment, specialization, target architecture and launch prerequisites. A coverage repair must apply to general input properties. On a resource miss, inspect the widest live ranges across reduction and epilogue, compiler spill metadata and the concurrent-CTA budget.

## 6. Rules

- Follow phase order and dependencies. Choose commit granularity within the phase. Build substeps get compilation and local probe self-checks. The closing gate is a separate ledger row and may reuse the same tree's KEEP reading through `[CLOSES: M0-gate]`.
- Mount high-risk runtime mechanisms individually and smoke after each mount. If the same multi-decision bundle fails whole-machine twice in a row, unbundle the retry and restore any temporarily downgraded mechanism under the POLICY §3 ledger before closure.
- Record one sourced reading per evaluated commit, except NEUTRAL build rounds. Mark observations [MEASURED] with provenance and calculations [ESTIMATE] with their basis. Revert clear independent regressions outside measurement noise. A declared companion group's performance account closes as a group. Log shared budgets, join bundled decision IDs with `+`, and attribute a failed bundle to the composite ID until an unbundled retry establishes member evidence.
- Use the card, this milestone, the workspace sources, the supplied prior inputs and the certified Triton hardware KB. Copy existing source only when its license permits it. Keep kernel bodies and hardware-interface how-tos outside this milestone. Oracle implementation bodies and outside solution code are out of scope. Public material can inform mechanisms in original wording with GPU certification per the KB rules. Reject deliveries that copy prohibited source or modify the frozen harness or judge.
- INFEASIBLE requires a metric-by-metric reference comparison and proof that the B200 envelope prevents the target. A reference meeting the metric in that envelope defeats this ruling. Stop only through meta's `cause_class: INFEASIBLE` when the driver confirms blocked reachability and a floor exceeding its required target margin.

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

- **Frozen card** (`eval/leaderboard/problem.json`). Hidden width `H = 4096`. Epsilon `1e-5`. The card's default judge uses absolute and relative tolerances of `1e-2` and a required matched ratio of `0.99` (`eval/leaderboard.py`). Each `B` below is a card axis and each timing column is [MEASURED] from the card's frozen B200 board data.

| Workload | B | T_b (ms) | T_SOL (ms) |
|---|---:|---:|---:|
| wl0 | 7 | 0.007584 | 0.0004 |
| wl1 | 1 | 0.0088 | 0.0004 |
| wl2 | 34 | 0.007552 | 0.0005 |
| wl3 | 170 | 0.007728 | 0.0008 |
| wl4 | 14418 | 0.057104 | 0.0312 |
| wl5 | 11832 | 0.048336 | 0.0257 |
| wl6 | 64 | 0.007552 | 0.0005 |
| wl7 | 16 | 0.007584 | 0.0004 |
| wl8 | 10827 | 0.044864 | 0.0235 |
| wl9 | 8804 | 0.037856 | 0.0192 |
| wl10 | 63 | 0.007552 | 0.0005 |
| wl11 | 79 | 0.007584 | 0.0006 |
| wl12 | 14509 | 0.057601 | 0.0314 |
| wl13 | 15 | 0.0075845 | 0.0004 |

- **Official B200 comparison.** [MEASURED] The best full seed is submission 106242 at 0.715703 SOL with 14/14 workloads timed, and the public leader is 0.90406 (`prior/B200_CAMPAIGN.json`, `prior/baseline-b200.json`). Submission 107711 for the current Triton starting configuration is pending in the live campaign feedback. Its launch footprint has local evidence and its B200 coverage and SOL comparison remain open.
- **Coverage replay.** [MEASURED] Submission 106673 failed wl7 (`a497c980-9e07-44cc-80c6-fc647ab29e84`) and wl8 (`d1337dc1-e869-4174-9dcc-0f68950d3fef`). Submission 107600 failed wl0 (`33bf737d-3b37-4e38-be80-ea39b4b46ae6`) and wl8. Submission 107435 failed wl5 (`cfddc087-69e0-4acb-a945-8cc6dff8afcf`). The status is `RUNTIME_ERROR` in each case.
- **Starting configuration.** [ESTIMATE] Use the current candidate's source settings (`9f29a57cabb5`) as build values pending official B200 evidence. Full-width tile throughout, one pipeline stage, 16 warps with up to 8 owners per row at `B ≤ 16`, up to 2 at `16 < B ≤ 64`, and one at `64 < B ≤ 256`. A split that would exceed the effective SM budget uses one owner. Above that range, use 4 warps and one owner per row. These settings do not set an acceptance band for warp count, shared memory or registers.
- **Representative local structure.** [MEASURED, job 1795819764] On GB300, wl0 had 8 launches across 8 profiled calls of a single kernel, a grid of `8 × 7 × 1`, 512 threads per CTA, 64 B dynamic shared memory and zero spill load/store sectors. [MEASURED, job 1795819665] The same delivery passed the full local board judge. The first profile covers wl0, so collect the launch signature for the other dispatch regimes when certifying M0.
- **B200 budget.** Hardware policy sets 148 target SMs, 48 KiB default and 227 KiB opt-in shared memory per CTA, 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps and 2,048 threads per SM, 32 resident CTAs per SM and 1,024 threads per CTA. The HBM budget is 180,000,000,000 bytes including the harness and runtime headroom. D0.1 uses neither clusters nor tensor memory. [ESTIMATE] The starting launch is limited by thread count to at most 4 resident CTAs per SM at 16 warps or 16 at 4 warps. Use the stricter bound after accounting for rounded registers and shared allocation. The largest workload has 237,715,456 B of BF16 activation and destination data before weight reads and cache effects (`2 × B × H × 2` bytes). Normalize all capacity models to B200.
