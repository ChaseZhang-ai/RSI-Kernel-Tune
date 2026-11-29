# rsi-fb-022 milestone

## 0. Problem statement and target

- **Operator and scope** — Destination-passing RMS normalization with learned per-column weights. The frozen SOL-ExecBench card in `eval/leaderboard/problem.json` defines the workload group in the Worked Example.
- **Correctness reference** — Eager definition in the frozen card, judged by `eval/leaderboard.py` through `gpu_entry.sh all`.
- **Timing reference** — [MEASURED] B200 board scoring baseline `T_b`, 0.005995933513232999 ms device-time geomean, archived in `arch_baseline.json` and backed by the per-workload card entries. This run uses it as its architecture timing reference. Its kernel signature is unavailable in the archive.
- **Target derivation** — `T_b` divided by the configured 1.2 throughput ratio [ESTIMATE, derivation from the measured reference and configured ratio]. The stop threshold below is the value recorded in `student/governor_ledger.jsonl`. The card times one call with cold L2 using `cupti_kernel_span`.

target_ms: 0.004996611261027499
target_window: device

- **Hardware** — GB300 SM103 for local development and B200 SM100/SM100a for official scoring [ESTIMATE, hardware specifications from the run context]. Compile portable source for the queried device at runtime. Check SM100 lowering for the delivered source as well as local SM103 execution. Local job 1795756186 verified 1500 MHz graphics and 3996 MHz memory [MEASURED].

## 1. Problem contract (Math Spec)

| Tensor | Shape and layout | Dtype |
|---|---|---|
| `hidden_states` | Batch by hidden width, contiguous row-major | BF16 |
| `weight` | Hidden width, contiguous and shared across rows | BF16 |
| `output` | Same shape and layout as `hidden_states`, supplied by the caller | BF16 |

- Let `B` be the batch size, `H` the fixed hidden width, `x` the input and `w` the weights. For each row `r`, let `m[r] = mean_c(x[r,c]²)` and `s[r] = rsqrt(m[r] + epsilon)`. The result is `output[r,c] = BF16((x[r,c] * s[r]) * w[c])`. Inputs and weights are widened for FP32 arithmetic, with BF16 rounding at the output. The card fixes epsilon as listed in the Worked Example.
- Entry point `run(hidden_states, weight, output)` writes the caller's output. Input tensors remain read-only. Under the starter's empty-batch convention the call has no output elements and returns without a launch.

## 2. Decision DAG + phase order

| Phase | Decisions | Prerequisites | Closing gate |
|---|---|---|---|
| M0 — Fused row reduction | D0.1 | Frozen card, timed-window contract, archived board baseline, and the in-tree starter as design evidence | M0-gate |

- Complete D0.1 and collect its smoke certificate before submitting the standalone M0-gate. The phase fixes row ownership, the destination-passing interface, and the single-kernel data flow.
- **Starter evidence** — [MEASURED, job 1795756186] The supplied starter's blocked route used one full-row block on the representative workload. The local profile establishes a launch footprint. The archived B200 starter results in `prior/baseline-b200.json` record runtime errors on the blocked route and successful timing on the larger workloads listed in the Worked Example. The starter is a starting point for the fused design. Its source provenance has an unknown license in `prior/SOURCES.json`.

## 3. Decision details

### D0.1 Portable fused full-row reduction

- **Action:** Deliver one portable Triton kernel per nonempty call with one CTA per row, a cooperative full-width FP32 reduction within that CTA, and a fused BF16 output store.
- **Purpose:** Give every row an independent owner and consume its inverse RMS and activations inside the same CTA to avoid a materialized intermediate and another launch.
- **Trigger condition:** The initial foundation is absent and the card supplies complete independent rows with a shared weight vector. Use the portable Triton reduction path for the entire card. The archived B200 starter record makes lowering and execution a prerequisite for every delivered workload.
- **Cost:** Full-row CTA ownership creates one block per row even for large batches and leaves few blocks at tiny batches. The cooperating warps exchange reduction partials through compiler-managed scratch as needed, and row-fragment residency can increase register pressure.
- **Depends on:** None. The frozen contract and reference artifacts in §2 are authoring inputs.

- **Topology and issue order** — Tile width is `H`. Use the cooperating warp count in the Worked Example. CTA ownership is by row and all warps in the CTA cooperate on that row. Load the contiguous row and weights from global memory. Retain the row fragment across the FP32 sum-of-squares and reciprocal square root, then consume it with the row scalar and the weight fragment at the output. The reduction live set consists of the row fragment and partial sums. The output live set consists of the row fragment, weight fragment, and normalization scalar. Each partial sum is dead once reduced and the scalar is dead after its row is stored. The application-owned shared-memory buffer inventory and inter-kernel intermediate ABI are empty. Compiler-managed within-CTA reduction scratch is permitted with a lifetime bounded by the reduction. The MMA consumption-path ledger is empty.
- **Rulings** — [SYNC: none] Single cooperative CTA role. [GATHER: none] Affine row and column addressing. [PHASE: none] Single row consumer. Supply and consumption have a direct reduction-to-output dependency.
- **Build self-check** — Lower the portable kernel on SM103 and cross-check SM100 lowering for the shipped source. A GPU probe calls the real destination-passing entry and synchronizes it for the card workloads. Capture launch geometry for the verification below.
- **Verification** — [VERIFY: ncu-direct] Observe the kernel launch count and grid/block geometry with a GPU launch trace. A measured launch probe can supply these fields when gate NCU collection is unavailable.

### M0 Gate

- [ ] **Entry prerequisite** — Hold a passing whole-machine smoke probe on the delivered tree. For each frozen workload, lower the actual shipped specialization, call `run` with the card tensors, and synchronize to completion. Record the workload-level launch outcomes and the job with `max_diff=n/a`. Record the SM100 compilation check separately from execution on B200.
- [ ] **Correctness** [VERIFY: correctness] — Submit `M0-gate` as a standalone row and obtain full-group PASS from the frozen evaluator. Match §1 and the card criteria in §5.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Observe exactly one compute kernel per nonempty call with no auxiliary launch, `grid_size.x = B`, and `block_size.x = warp_count × warp_size`. [ESTIMATE] The count and grid follow from single-kernel ownership of one complete row per CTA, with the representative footprint anchored to local starter job 1795756186. Verify on the real entry-point launches with a per-call trace or measured probe. A split reduction or extra output kernel fails the line even if the timing is good.
- [ ] **Performance health** — Record the full-group device reading and its timing basis when the gate runs. §5 defines the global stop threshold.

#### Gate rulings

| State | Evidence and disposition |
|---|---|
| PASS | Record one line with the observed metric and `[MEASURED, job …]` when the predicate passes. M0 closes with its smoke, correctness, and mechanism lines satisfied. |
| N/A | Remove a line only when runtime evidence proves structural inapplicability. Use the specified launch probe if the automatic profiler is unavailable. |
| DEFERRED | Requires measured reachability in the same resource envelope, measured non-response to the current phase's levers, and a named later gate whose planned mechanism can falsify the attribution. Correctness and structural completion stay mandatory. M0 has no receiving gate in this DAG. |
| INFEASIBLE | After measured attempts, provide a metric-by-metric comparison and a hardware-bound counterproof per §6. |

## 4. Known dead ends

- The student status ledger is empty. The archived starter runtime errors in §2 motivate the smoke checkpoint. There is no student failure trajectory to harvest.

## 5. Global correctness / performance gate

- **Correctness** — Keep the frozen card and evaluator. Require PASS for every workload and its seeded correctness cases, including output shape, dtype, sanity, and the required matched fraction under the card's absolute-plus-relative error rule. The card constants are in the Worked Example.
- **Performance** — Evaluate the complete group through the frozen card. Use the cold-L2, single-call device-time geomean with `device_window_basis = cupti_kernel_span` for comparison to §0. Record per-workload readings, hardware, clock verification, and timer source. Local GB300 readings are comparative evidence. Official B200 measurements establish the board result.
- **Health criteria** — Require a finite positive reading and complete workload coverage for the aggregate. M0 reports timing as a health reading with no absolute latency cutoff. The global stop condition requires correctness and the §0 timing threshold. Launch count and geometry remain independent acceptance items at the M0 gate.

## 6. Rules

- **Delivery** — Deliver sub-steps at any useful granularity and record cumulative dependencies and shared resource budgets for bundled changes. Before first green, record NEUTRAL build checkpoints and use local probes. Submit the gate row on its own. After green, record the measured judgment of every code delivery and revert clear regressions outside declared companion groups. A reverted bundle records a single composite decision id.
- **Build failures** — Smoke each newly mounted high-risk runtime mechanism individually. If the same multi-decision bundle fails whole-machine twice, unbundle before retrying. Record any temporary form in the placeholder ledger and clear it before closing the gate.
- **Freeze** — Freeze the entry signature and resource topology at M0 closure. Later measured optimization decisions can tune settings within the topology.
- **Evidence** — Label readings `[MEASURED]` with their job or archive and label analytic expectations `[ESTIMATE]` with their derivation. Keep local NCU observations and B200 scoring evidence attributed to their own hardware.
- **Source boundary** — Read the in-tree starter, `prior/`, the frozen `eval/` card, run evidence, and the supplied Triton hardware KB. Reference source paths and URLs denied by the harness, oracle code, and teacher-only trees are forbidden. Use public material only for mechanism descriptions and independently certify any mechanism promoted to the hardware KB with a GPU probe. Reject copied online code and any kernel body in milestone text. Reuse prior code only with a license that permits it. Preserve the frozen reference, evaluator, and timing window.
- **INFEASIBLE** — Give a measured metric-by-metric comparison, account for the same resource envelope, and route a proven lower bound through the meta diagnosis. The driver's stop criterion requires BLOCKED reachability with `floor_opt > target × 1.20` [ESTIMATE, policy criterion from A.6]. Until that counterproof holds, close lines with measured evidence under the gate rules.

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

- **Frozen card parameters** — `H = 512`, `epsilon = 1e-6` [ESTIMATE, exact card constants from the definition]. The SOL evaluator uses `max_atol = max_rtol = 1e-2` and `required_matched_ratio = 0.99` [ESTIMATE, frozen evaluator constants with no card overrides].
- **M0 launch parameters** — One full-width row per CTA with four cooperating warps, giving 128 threads per block [ESTIMATE, applying the starter's representative footprint to the M0 design]. At `wl0`, grid x is 7 and block x is 128 [MEASURED, job 1795756186, GB300 starter]. That job captured zero local load/store sectors and 8 bytes of dynamic shared reduction scratch per block [MEASURED, job 1795756186], for diagnosis when the student's lowering differs.
- **Batch sizes** [ESTIMATE, frozen card axes] and **B200 `T_b`** [MEASURED, frozen board entries in `eval/leaderboard/problem.json`]:

| Workload | Batch size | B200 `T_b` (ms) |
|---|---:|---:|
| wl0 | 7 | 0.003712 |
| wl1 | 1 | 0.0040635 |
| wl2 | 32 | 0.003696 |
| wl3 | 18 | 0.003680 |
| wl4 | 539 | 0.003920 |
| wl5 | 14521 | 0.025248 |
| wl6 | 11949 | 0.021248 |
| wl7 | 64 | 0.003872 |

- **Starter B200 collection** [MEASURED, `prior/baseline-b200.json`, collection child 106091] — `wl0`, `wl1`, `wl2`, `wl3`, and `wl7` record runtime errors in the blocked path. `wl4`, `wl5`, and `wl6` timed.
