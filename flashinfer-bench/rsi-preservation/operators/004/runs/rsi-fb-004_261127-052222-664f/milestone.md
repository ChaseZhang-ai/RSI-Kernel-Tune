# rsi-fb-004 milestone

## 0. Problem statement and target

Compute the FP16 router GEMM defined in the frozen card's `eval/leaderboard/problem.json`. The timed call takes both inputs and writes the preallocated destination. The complete workload table is in Worked Example.

target_ms: 0.0008351028
target_window: device

- [MEASURED] The SOL-ExecBench board scoring baseline `T_b` is 0.01047755330038524 ms on B200, the geometric mean of the frozen group in the `cupti_kernel_span` window (`arch_baseline.json`, archived board reading). The target is the configured absolute threshold in `task.toml` and `student/governor_ledger.jsonl`. [ESTIMATE] Its implied throughput ratio is 12.5464× the baseline, computed as baseline divided by target.
- The timing reference is the board's archived baseline. The correctness golden is the card's eager `torch.matmul(A, B.T)`. The board reference has no NCU signature in `arch_baseline.json`. `eval/bench.py` and `gpu_entry.sh all` run the frozen judge. `eval/ncu_run.py` is the advisory profiling entry point.
- [MEASURED] `prior/HARDWARE.md` records B200 grading at CC 10.0 (SM100/SM100a, 148 SMs) and GB300 development at CC 10.3 (SM103, 152 SMs on these devices), with locked graphics and memory clocks of 1500 MHz and 3996 MHz. The B200 profile lists 8 TB/s memory bandwidth. Use the queried capability and SM count for launches. [MEASURED] The development stack is PyTorch 2.10.0 with stock Triton 3.6.0. The B200 profile specifies PyTorch 2.9.0 with fbtriton 3.7.1. Use a stock SM100 cross-compile for compiler compatibility evidence and the official B200 run for grading and coverage.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type | Layout and contract |
| --- | --- | --- | --- |
| A | M × K | FP16 | Contiguous row-major activation matrix |
| B | N × K | FP16 | Contiguous row-major weight matrix, where each row is one output column's weights |
| C | M × N | FP16 | Contiguous row-major destination owned and supplied by the caller |

For every valid row `m` and output column `n`, `C[m,n]` is the inner product of `A[m,:]` and `B[n,:]`. The starter accumulates and merges in FP32 and converts the completed result to FP16 on writeback. The destination-passing entry point is `run(A, B, C)` and executes on the caller's stream. A final partial row tile must write exactly its valid rows.

## 2. Decision DAG + phase order

| Phase | Order | Goal |
| --- | --- | --- |
| M0 | D0.1 → {D0.2, D0.3, D0.4} → M0-gate | Deliver the starter's shape-routed GEMM topology in Triton and establish correctness and launch coverage. The three route decisions share the contract and own disjoint shape ranges. |

The checked-in `kernel.py` is byte-identical to the supplied `prior/submission.py`. It establishes the starting dispatch and resource assumptions. Its short and medium routes currently dispatch embedded CUDA. Implement those routes in Triton JIT for this run, using the starter's tile ownership and reduction scope as the blueprint. Preserve the staged Triton route's topology subject to the target compiler checks. Parameters transcribed from source are starting design inputs. Their executable consequences are [ESTIMATE] until checked by a GPU job.

## 3. Decision details

### D0.1 Destination ABI and route selection

- **Action** — Keep one destination-passing launch per nonempty call, select the route from the row extent, and compile the device specialization for the queried capability. [VERIFY: correctness]
- **Purpose** — Fix output ownership and give each shape regime a single kernel that completes the full reduction and writes its tile directly to the destination.
- **Trigger condition** — Every frozen workload, using the routing predicates in Worked Example.
- **Cost** — Host dispatch selects a compiled specialization. The device workspace inventory has no inter-kernel intermediates, global partials, separate zeroing, or epilogue launch.
- **Depends on** — None.

### D0.2 Short-row GEMV route

- **Action** — Assign each CTA one weight row and a small group of output rows, reusing the weight fragment across those rows and reducing the entire K extent within the CTA. [VERIFY: correctness]
- **Purpose** — Expose parallelism across output columns when the activation has few rows and avoid writing partial sums to global memory.
- **Trigger condition** — The short-row routing predicate in Worked Example.
- **Cost** — Threads hold FP32 partials through warp reduction. Cross-warp partials live in a CTA-local shared exchange through a single epilogue handoff. The writer and reader are the warp-reduction lanes and final summing lanes, using ordinary shared stores and loads. Invalid activation rows contribute zero and have no destination writes.
- **Depends on** — ⇐ D0.1

[SYNC: none] The reduction has a CTA rendezvous at the epilogue. It has no repeated producer-consumer handoff. [GATHER: none] Addresses are affine. [PHASE: none] Each warp contributes to the same local result.

### D0.3 Medium-row MMA route

- **Action** — Assign a CTA an output tile and partition its K reduction across warps, using warp-level FP16 MMA with FP32 accumulation and merging the partial tiles before writeback. [VERIFY: correctness]
- **Purpose** — Retain tensor-core compute while increasing parallelism within each output tile on grids with too few output tiles to keep the device busy.
- **Trigger condition** — The medium-row routing predicates in Worked Example.
- **Cost** — Keep bounded input fragments and warp-local accumulators live through the MMA loop. Release the input fragments before the epilogue. Warp owners publish FP32 partial tiles to a CTA-local shared exchange with ordinary stores. Epilogue owners load the partials and merge once. The working set is the current operand batch and one partial output tile per K owner, followed by the epilogue exchange. If the allocator spills, shrink the operand batch live range and release converted fragments before the merge before disputing the topology.
- **Depends on** — ⇐ D0.1

[SYNC: none] The shared exchange has a CTA rendezvous confined to the epilogue. [GATHER: none] Operands use affine row and K coordinates. [PHASE: none] The warps own independent K slices and have no alternating scalar phases.

### D0.4 Persistent staged MMA route

- **Action** — Use a persistent full-width output tile with separate operand supply, tensor-core compute, and store roles, an operand stage ring in shared memory, and alternating FP32 accumulator slots in tensor memory. [VERIFY: correctness]
- **Purpose** — Keep a full output tile local through the K reduction and let operand supply overlap MMA while the epilogue drains a completed tile.
- **Trigger condition** — The persistent routing predicate in Worked Example. Build the applicable Triton specialization on each target and verify the real shape and tails on-device. Resolve a target API difference within this topology using the installed Triton surface and a launch probe.
- **Cost** — Shared memory holds the A and B rings and synchronization state. Tensor memory holds the accumulator slots until the store role has loaded them. A role carries only its current coordinates and transient fragments, alongside the shared and tensor memory allocation in Worked Example. The store role releases the slot after the load and ends the FP32 fragment live range on conversion. If allocation fails or spills, shorten transient live ranges and inspect compiler-selected layouts before disputing the topology.
- **Depends on** — ⇐ D0.1

[SYNC: mbarrier-pipeline] The supply role publishes a filled operand slot for the consumer's current K tile. It waits for retirement of the previous use of that slot before refilling, including across output tiles. An MMA retires its own operand slot and the final MMA publishes the completed output slot. The store role waits for the current output completion and releases the slot after loading it. The compute role waits for the previous use of that output slot before reuse. The prologue starts with free slots and supplies the first operand stage before the first MMA. Later operand stages can fill during MMA and the previous output can drain while the next output uses the other slot. [GATHER: none] Both input streams have affine tile coordinates. [PHASE: none] There is one MMA consumer role.

| Shared buffer | Writer or publisher | Reader or waiter | Lifetime and observable failure |
| --- | --- | --- | --- |
| A and B operand rings, one stage per MMA K tile | Supply role, TMA bulk copy | MMA role, shared operand descriptors | Fill through retirement of the corresponding MMA. Reuse ahead of retirement can corrupt a tagged K slice after ring wrap. |
| Filled and retired operand state, completed and released output state | TMA completion, MMA completion, or store role, according to ownership | Role consuming the published slot | Each phase is local to the ring slot. A missing release can hang when a slot is reused. |

The intermediate consumption-path ledger is empty for MMA results used by a later MMA as operands. FP32 K partials in D0.3 are reduced by the epilogue, and D0.4 consumes its accumulator in the store epilogue. There is no inter-kernel handoff. The persistent grid is bounded by output tile count and queried SM count. Stage count is a starting value within the footprint of a consumer tile. Any later tuning requires a priced decision.

### M0 Gate

- [ ] **Entry prerequisite** — Obtain a whole-machine smoke certificate on the delivery tree. Invoke the real entry point at every frozen workload shape, synchronize after each call, and record `PROBE PASS max_diff=n/a` from the GPU job. Cover every dispatch specialization and the partial final row tiles. Smoke checks completed launches.
- [ ] **Correctness** [VERIFY: correctness] — The frozen judge passes the full workload group at its original tolerances. Use the local full-group result for first green, and the official B200 full-group result for grading and coverage.
- [ ] **Mechanism-verification line, launch and output ownership** [VERIFY: ncu-direct] — [ESTIMATE] The one-owner work decomposition gives exactly one kernel activity per call and a grid matching the route's tile-count formula in Worked Example. Check the launch count and grid on the actual dispatch via GPU activities and launch metadata in a probe when NCU is unavailable. A second kernel activity or a grid different from the route formula falsifies the launch topology. Validate the boundary cases with unique per-row and per-column inputs to expose skipped tiles, incorrect K ownership, and partial-row writeback errors.
- [ ] **Mechanism-verification line, persistent handoff** [VERIFY: correctness] — Obtain a GPU probe verdict on the delivered staged route for operand-ring and accumulator-slot reuse. Use deterministic inputs with distinct K-slice and output-tile contributions and compare the resulting tiles to their expected values across both slot wraps. Verify the staged resource allocation from the launched module's compiler metadata, with generated instruction evidence kept in the report. A hang or a wrong contribution after wrap falsifies the handoff. [VERIFY: ncu-direct] Record `stall_barrier` for this route if a comparable reference profile becomes available. The board has no such profile, so the gate uses the slot-reuse probe for this run.

Submit `M0-gate` as its own row. The M0 gate uses the smoke, correctness, and mechanism evidence. Time the same complete group in the configured device window for the global target.

**Gate ruling** — Each line records one of these states.

- **PASS** — Record one line with the satisfied check and its [MEASURED, job] reading.
- **N/A** — Remove a line only if its structural inapplicability first surfaces at runtime. Record the reason.
- **DEFERRED** — Requires measured reference reachability at comparable resources, measured evidence that this phase's levers cannot move the metric, and a named later gate with a planned receiving mechanism and falsification check. With no comparable reference signature, a first-principles [ESTIMATE] and mandatory receiver falsification are required. M0 has no receiving phase in this graph. Correctness and structural completion are rigid.
- **INFEASIBLE** — Supply the metric-by-metric comparison and diagnostic evidence required by §6. All applicable lines require a final ruling.

## 4. Known dead ends

No student delivery or hardware dead-end verdict was recorded before authoring M0. The earlier B200 prior archive reports a missing timing activity for the largest workload. Treat it as a coverage check for the persistent route and distinguish launch completion, numerical validity, and collection of timed activity.

## 5. Global correctness / performance gate

- **Correctness** — [ESTIMATE] Judge contract transcribed from `eval/leaderboard.py` and the frozen card: finite output, a matched fraction of at least 0.99 under `abs(C - golden) ≤ 0.01 + 0.01 × abs(golden)`, and the card's nonzero-output sanity check. Preserve the card's input, output, and harness contracts.
- **Performance** — Use the frozen card's geometric mean over the complete timed group under locked clocks and the `device` window from §0. Require valid device timing for every workload and a group mean at or below `target_ms` to meet the global target. The board archive supplies the baseline.
- **Health checks** — A row-dependent correctness failure points to operand orientation, K-slice ownership or tail masking. A persistent-only fault after a slot wraps points to ready/retired phase ownership. Missing timing with a passing smoke and numeric check points first to profiler activity and timer coverage. Where NCU is available, use its launch geometry, tensor activity, barrier stalls and spill sectors for diagnosis.

## 6. Rules

- Delivery granularity is free within the DAG. Build sub-steps compile and use a local GPU probe to check their contract. Before a first correctness PASS the driver records such sub-steps as NEUTRAL. Whole-machine acceptance belongs to the separate gate row. After green each delivery has one reading, with the same-tree KEEP reading reused for a report-only row or driver-filed close.
- Mount high-risk launch mechanisms one at a time with a smoke after each first mount. This applies to the staged copy, barrier handoff, and resource-role changes. If the same bundle FAILs whole-machine twice in a row, unbundle it and use a conservative form only as a failure response. Record `[PLACEHOLDER: D<x>.<y> → real form]` when landing it and `[RESTORED: D<x>.<y>]` when restoring the prescribed mechanism. Clear the ledger before submitting the gate.
- After green, revert clear independent regressions outside the run's noise tolerance. A bundle records its shared resources and knobs, joins its IDs with `+`, and gets one verdict. Attribute a failed bundle to the combination and retry only with a changed precondition or a smaller bundle.
- Freeze the destination ABI and M0 topology on acceptance. Tag observed readings [MEASURED] with source or job, and deductions [ESTIMATE] with their basis. The board's full-group device timing and the official target stay in the frozen window.
- The allowed read set includes this milestone, the current workspace and branch, the frozen card, `prior/` in this run, and the injected Triton SM100 hardware KB. Require compatible source provenance before copying any prior code. `prior/SOURCES.json` records an unknown license for the supplied prior, so use its architecture and parameters as evidence and write the student changes in the checked-in starter. Oracle source, sealed reference payloads and keys, and other agents' implementations or branches are outside the read set. Reject deliveries that copy prohibited implementation bodies, bypass the judge or timing boundaries, or change the frozen harness.
- INFEASIBLE requires a metric-by-metric comparison, demonstrated failure at the applicable resource envelope, and the driver's reachability counter-proof. [ESTIMATE] The policy stop condition is a defensible floor above `1.20 × target`. Only meta's `cause_class: INFEASIBLE` can stop the run.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled in the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

[MEASURED] Frozen card scope transcribed from `eval/leaderboard/problem.json`. All entries share `N=128` and `K=2048`. The group includes all 25 ordered workload rows below.

| Workloads | M in workload order |
| --- | --- |
| wl0–wl4 | 6, 1, 34, 17, 952 |
| wl5–wl9 | 16, 172, 16294, 12251, 64 |
| wl10–wl14 | 63, 2, 93, 4, 289 |
| wl15–wl19 | 5, 25, 8, 492, 14915 |
| wl20–wl24 | 32, 12853, 11006, 8828, 128 |

[ESTIMATE] Triton starting parameters are transcribed from the checked-in starter's source. Warp counts for short and medium routes describe its work partitions. Actual compiler thread and register allocation is recorded as evidence.

| Row predicate | Route | Output rows × columns per CTA | Starting work partition |
| --- | --- | --- | --- |
| M = 2 | D0.2 | 1 × 1 | 8 warp K owners |
| 1 ≤ M ≤ 8, M ≠ 2 | D0.2 | 2 × 1 | 8 warp K owners |
| 8 < M ≤ 64 | D0.3 | 8 × 8 | 16 warp K owners |
| 64 < M ≤ 128 | D0.3 | 16 × 8 | 16 warp K owners |
| 128 < M ≤ 512 | D0.3 | 16 × 16 | 16 warp K owners |
| 512 < M < 2048 | D0.3 | 16 × 32 | 8 warp K owners |
| 2048 ≤ M ≤ 9216 | D0.4 | 64 × 128 | K tile 128, 4 operand stages |
| M > 9216 | D0.4 | 128 × 128 | K tile 64, 6 operand stages |

- [ESTIMATE] D0.2 and D0.3 cover `ceildiv(M, B_M) × ceildiv(N, B_N)` CTAs. D0.3's starter uses an MMA atom of 16 × 8 × 16, with inactive rows masked when the logical output tile is shorter. D0.4 uses Blackwell MMA with full output-column coverage per tile and grid `min(ceildiv(M, B_M), queried_SM_count)`. The starting role allocation is one supply warp, one MMA warp, and four store warps, with two FP32 accumulator slots. A CTA takes subsequent tiles at grid stride.
- [ESTIMATE] Input ring payload is `stage_count × (B_M + N) × B_K × 2 bytes`, or 192 KiB before barriers, compiler padding, and allocation granularity for either staged configuration. The logical FP32 accumulator payload `2 × N × B_M × 4 bytes` is 64 KiB or 128 KiB respectively. At the largest shape there are 128 output row tiles. Use the probe-only `FK_TARGET_SMS` override to restrict the grid and force multiple output tiles per CTA, with enough reuse to wrap both accumulator slots. Keep the production grid on the queried device count.
- [MEASURED] `prior/baseline-b200.json` records missing timing activity on wl7 (M = 16294). The frozen shape exercises a partial final row tile. Preserve it in smoke and full-group scoring. The archived data are coverage evidence for the prior.
