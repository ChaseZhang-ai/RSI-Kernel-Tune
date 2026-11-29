# rsi-fb-011 milestone

## 0. Problem statement and target

- **Operator** — dense FP16 projection GEMM with row-major activations and weights. The frozen group is listed in the Worked Example and defined by `eval/leaderboard/problem.json`.
- **Correctness reference** — the card's eager `torch.matmul(A, B.T)`. The frozen entry point is `eval/bench.py`. The workload profiler entry point is `eval/ncu_run.py`.
- **Architecture timing reference** — SOL-ExecBench board `T_b` on B200, `0.07118616651002772 ms` device geomean [MEASURED, `arch_baseline.json`, CUPTI kernel span]. The timing reference supplies no per-kernel mechanism counters. The eager golden is used for correctness.
- **Hardware** — grading on B200 SM100/SM100a with 148 SMs [MEASURED, harness device profile]. Local development on GB300 SM103 with 152 SMs and locked graphics/memory clocks of 1500/3996 MHz [MEASURED, job 1795756245 and run configuration]. Nominal B200 dense FP16 peak is 2.5 PFLOP/s and HBM peak is 8 TB/s [ESTIMATE, harness roofline peak table]. Query capability, SM count and shared-memory limits on the launch device. JIT for that device and cross-check lowering for SM100.
- **Target derivation** — board device geomean divided by the configured equivalence ratio of 1.20 [MEASURED, baseline input to the conversion, target recorded in `student/governor_ledger.jsonl`]. Use the same full-card CUPTI kernel-span window for comparison.

target_ms: 0.059321805425023105
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout and ownership |
|---|---|---|---|
| `A` | `[M, K]` | FP16 | Contiguous row-major activation input |
| `B` | `[N, K]` | FP16 | Contiguous row-major weight input |
| `C` | `[M, N]` | FP16 | Contiguous row-major destination preallocated by the caller |

- **Definition** — for each output coordinate, `C[m,n] = sum_k A[m,k] × B[n,k]` with the result converted to FP16. `B` already stores one row per output feature.
- **Interface** — `run(A, B, C)` writes the entire destination and preserves both inputs. Padding outside a logical row tile must contribute zero to the reduction and must leave memory outside the logical destination untouched.

## 2. Decision DAG + phase order

| Phase | Construction order | Delivery and shared contract |
|---|---|---|
| M0 | D0.1 → D0.2 and D0.3. D0.3 → D0.4. All four precede M0-gate. | Establish the real DPS route first. Freeze row-regime ownership, FP32 reduction, output-stationary full-K tiles and the persistent buffer/handoff topology together at the gate. |

## 3. Decision details

### M0 — Architecture and first runnable delivery

#### D0.1 Freeze the DPS path and dispatch

- **Action:** Start from the workspace's checked-in `kernel.py` and establish its real `run(A, B, C)` dispatch from the frozen card, with one route and one output-owning GPU kernel per call. [VERIFY: correctness]
- **Purpose:** Put the actual benchmark entry point and caller-owned output on the construction path before checking individual kernel mechanisms.
- **Trigger condition:** First M0 construction step on a tree with no scored student evaluation.
- **Cost:** Separate JIT specializations for the row regimes. Each has a complete reduction and writes its own output tile with FP32 accumulation and an FP16 result. There is no cross-kernel partial-result tensor, scratch ABI, or precomputed weight transpose.
- **Depends on:** None. ⇒ D0.2, D0.3

Record the row-regime map and build self-check from real DPS calls with the card's inputs and destination allocation, verifying that each dispatch regime lowers and completes on the GPU. Retain the checked-in seed where it meets the contract.

#### D0.2 Fix nonpersistent output ownership for short-row regimes

- **Action:** Use independent output-feature tiles for the single-row reduction and the two short-row GEMM routes in the Worked Example. [VERIFY: ncu-direct]
- **Purpose:** Assign output-feature parallelism when the row dimension supplies little parallel work.
- **Trigger condition:** The row extent selects one of the nonpersistent routes.
- **Cost:** The single-row route performs a complete FP32 vector reduction per owned feature. The short-row GEMMs reuse the weight slice across a row tile and carry an FP32 accumulator through K. The descriptor-fed route uses weight-first orientation internally and maps it back to the destination's row-major coordinates. Predication or descriptor bounds handle row tails. Compiler-managed GEMM operand staging has no user-managed cross-role handoff on these routes.
- **Depends on:** ⇐ D0.1

[SYNC: none] [GATHER: none] [PHASE: none] for the nonpersistent routes. Operands are addressed by affine tile coordinates. Build self-check uses real short-row specializations, covering a partial row tile and the descriptor-fed route.

#### D0.3 Fix the persistent tile and operand pipeline

- **Action:** Use a device-bounded persistent grid with distinct operand supply, tensor-core issue and output ownership, keeping each full-K tile's FP32 accumulation in TMEM. [VERIFY: ncu-direct]
- **Purpose:** Overlap supplying upcoming K slices with tensor-core consumption while retaining tile-local accumulator ownership.
- **Trigger condition:** The row extent selects the persistent route in the Worked Example.
- **Cost:** Each CTA owns its input-stage ring and FP32 TMEM tile slots. Payload shared memory for the operand ring is `bytes(FP16) × stages × (tile_M + tile_N) × tile_K`, plus readiness and retirement state. TMEM payload is `bytes(FP32) × accumulator_slots × tile_M × tile_N` [ESTIMATE, source-layout accounting]. Compare the compiled allocation, including overhead and the output buffer, with queried device limits. One supply stage covers one consumer K slice.
- **Depends on:** ⇐ D0.1. ⇒ D0.4

[SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none] for the persistent route. One role issues MMA. The A/B feed is affine. Per-stage readiness and retirement gates separate producer and consumer. The architecture uses separate CTA-local readiness and retirement events for the TMEM output slots.

| Persistent storage | Path and owner | Lifetime and falsification |
|---|---|---|
| A and B shared operand stages [SOURCE: smem] | Supply writes by TMA bulk copy. Tensor-core issue reads both shared descriptors. [ESTIMATE, checked-in source, compiled access atoms to verify in probe] | A stage is live from transfer issue through retirement of the MMA that reads that generation. Early reuse or waiting on the wrong generation falsifies the handoff. |
| FP32 TMEM accumulator slots | Tensor-core issue owns the full-K accumulator. The epilogue takes the completed slot and drains it. [ESTIMATE, checked-in source] | The slots allow the current output tile's MMA chain to overlap draining its predecessor. Reuse before the previous occupant finishes draining falsifies ownership. |
| Ready and retire state [SOURCE: smem] | CTA-local barrier state for the operand stages and accumulator slots. [ESTIMATE, checked-in source] | Each event belongs to one slot generation. Check the first use, wraparound and final drain. |

- **Issue order and live set** — Prime the input ring subject to its capacity. For K slice `i`, the consumer waits for ready on `i` and supply may issue later slices while `i` is in flight. Before refill, supply waits for retirement of the previous occupant of that stage, including across output tiles. Operand fragments stay on the shared-descriptor path. The MMA issue role keeps live coordinates, stage/slot state and descriptors, with its accumulator payload in TMEM. The output role's live set is bounded by one drain slice plus addressing and store state.
- **Resource check** — Reduce duplicate address and conversion temporaries if the compiler spills. If the spill-free bound still misses, report which segment exceeded the live set before reviewing the topology.
- **MMA-to-MMA intermediate ledger** — none. K slices update the same output accumulator. No MMA result is consumed as an operand of another MMA.

#### D0.4 Complete the persistent output path

- **Action:** Drain one completed TMEM slot through a bounded FP16 shared output face into the caller's destination. [VERIFY: ncu-direct]
- **Purpose:** Let output drain overlap the next tile's accumulation and bound the store role's working set.
- **Trigger condition:** Operand-ring ownership and persistent tile coverage have passed their build self-check.
- **Cost:** One shared output face per CTA, `bytes(FP16) × tile_M × store_slice_N` payload [ESTIMATE, source-layout accounting]. Only one drain slice of data may be live in the store role. FP16 conversion ends the register lifetime of the corresponding FP32 slice.
- **Depends on:** ⇐ D0.3

| Persistent storage | Path and owner | Lifetime and falsification |
|---|---|---|
| FP16 output face [SOURCE: smem] | Store role writes the converted slice from registers and TMA reads it for global write-back. [ESTIMATE, checked-in source, compiled store atom to verify in probe] | The store role waits for completion of the current tile's MMA chain. Before reusing the face it waits for the prior store reading that face. It releases the TMEM slot after its last slice is read and drains outstanding stores before exit. Early face reuse or incomplete tail writes falsify the contract. |

### M0-gate — Mandatory Gate

- [ ] **GPU smoke prerequisite.** Before submitting the gate row, the delivery tree must have a recorded `PROBE PASS` from a whole-machine smoke invoking the real DPS entry across the frozen group. Warm up/lower every launched specialization at its actual shape, run it with the card layout, then synchronize to establish completion. Record the job and launch coverage. This smoke checks launch completion. Value comparisons belong to the next line.
- [ ] **Full-workload correctness and coverage.** [VERIFY: correctness] Run the frozen card unscoped with `eval/bench.py --mode all`. Require a passing per-workload correctness verdict and a finite positive device timing record for every listed workload, including the earlier missing-activity case in the Worked Example. Audit separate runtime/accuracy/timing outcomes where a row fails.
- [ ] **Architecture conformance.** [VERIFY: ncu-direct] Use a GPU launch trace or workload profile to verify one output-owning kernel per DPS call, the single-row and short-row feature-tile grids, and the persistent grid bound in the Worked Example. Check route selection and actual launches throughout the smoke. On warmed GEMM-route representatives, use compiled resource metadata or NCU for the allocated shared memory against the launch device's limit. Verify the persistent operand and write-back paths and slot-generation contract with the compiled footprint and a GPU probe that exercises reuse and final drain.
- [ ] **Mechanism-verification line.** [VERIFY: ncu-direct] On a real input for each tensor-core route, require positive `tensor_pct` [ESTIMATE, issued MMA has nonzero tensor-pipe activity] and a lowered tensor MMA in the compiled GPU artifact. On the persistent representative require zero local spill load/store sectors [ESTIMATE, accumulator payload is resident in TMEM and the bounded drain slice fits its register budget]. The GB300 startup profile corroborates this footprint [MEASURED, job 1795756245].
- [ ] **Sync mechanism-verification line.** [VERIFY: ncu-direct] Record `stall_barrier` on the persistent representative for handoff attribution. The board reference contains no measured stall band. Close sync conformance with the observed GPU probe verdict for operand ready/retire generation reuse and cross-tile accumulator release; a consumer waiting for the wrong tile or a producer reusing an unretired slot fails the check.

**Gate ruling** — For a clean PASS, record one line with the mechanism, observation and `[MEASURED, job …]`. A missing mechanism reading leaves its applicable line open even when correctness passes. DEFERRED requires all three: evidence that the reference meets the metric in the same resource envelope, measured local non-response with an explanation, and a named receiving decision and gate with a falsification check. The receiving gate settles the line, and any deferred line gets a final ruling by the last gate. Correctness and topology completion are binary. INFEASIBLE requires the §6 comparison and meta verdict. Use N/A only to remove a line found structurally inapplicable at runtime. Submit `M0-gate` as its own row. M0 has no absolute latency threshold.

**Advisory profile** — Compare the persistent representative with the local seed on the same workload and locked GB300 when diagnosing a footprint miss. The Worked Example records the available profile and its scope. For the gate, use the frozen board timing reference together with the analytic and probe checks above.

## 4. Known dead ends

| Evidence | Ruling |
|---|---|
| Iteration 0 recorded EXHAUSTED because the milestone was absent (`run.log`). | No student correctness or performance evaluation ran. There are no measured student dead ends. |
| The supplied B200 starter report has a missing timing activity row (`prior/baseline-b200.json`). | Require the row in the full-card gate. The report supplies no isolated cause. |

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench judge for every workload and its built-in rounds. The default bound is `abs(error) ≤ 0.01 + 0.01 × abs(reference)` for a matched element and the required matched fraction is `0.99` [ESTIMATE, acceptance constants from `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py`, with card overrides applied by the judge]. Retain the judge's shape, dtype, finite-value and nonzero-output checks.
- **Performance** — Aggregate complete workload device times by geometric mean and compare with §0 in the same CUPTI device window. Record local readings under the locked clocks. Official scoring and complete workload coverage are established on B200 with the frozen card.
- **Diagnosis** — On a correctness miss, check row tails, weight orientation, full-K ownership and completion of all stores. On a persistent mechanism miss, inspect the compiled tensor path and spills, then check ready/retire and output-slot generations. When timing activity is missing after a successful launch, inspect the card's activity capture and per-workload timing record before assigning a kernel bottleneck.

## 6. Rules

- **Delivery** — Choose delivery granularity within the dependency order. Build-phase substeps are NEUTRAL and use compilation and local GPU self-checks. When the seed already meets a decision, record the probe evidence for that decision on the current tree. When adding launch-sensitive mechanisms, mount one at a time with a smoke for each. Once the lineage is green, measure each delivery once on the full card or reuse an eligible same-tree KEEP for a notes-only gate. Keep the signature and resource topology frozen at M0 closure.
- **Failure response** — If the same bundle FAILs twice in a row, unbundle it before retry. If a conservative form is needed after those failures, record `[PLACEHOLDER: <decision> → <real form>]` in its first change sentence. Record `[RESTORED: <decision>]` after reinstating the required form. Clear the placeholder ledger before the gate.
- **Bundle ledger** — Join bundled decision IDs with `+` and record shared resource budgets and knobs. Attribute a revert to the composite bundle. Retry members separately or with changed prerequisites.
- **Evidence** — Mark hardware readings `[MEASURED, job …]` where a job exists and derived expectations `[ESTIMATE]` with their basis. Keep performance anchored to §0.
- **Source boundary** — Use the current workspace branch, checked-in seed, read-only card and evaluator files, this milestone, permitted DSL sources and the Triton hardware KB. Inspect authorized prior artifacts and their declared licenses. Reuse source from a prior only with permission from its license. External public material can inform mechanisms under the runtime rules. Copying online implementation code into the milestone, KB or probes, reading forbidden reference source or other branches, and changing the frozen evaluation harness void the delivery under the run's source and harness checks.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and the hardware reachability counter-proof before proposing this ruling. Meta owns the stop verdict under the driver reachability check.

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

**Frozen shape table [MEASURED, card definition and workload manifest]** — `N = 28,672`, `K = 4,096`, FP16, 43 workloads. Rows with a formula enumerate the indicated workload IDs in order.

| Workload | Rows `M` |
|---|---|
| wl0–wl30 | 256 down to 16 in decrements of 8 |
| wl31–wl34 | 8, 4, 2, 1 |
| wl35–wl38 | 7, 35, 972, 70 |
| wl39–wl42 | 2053, 8192, 2379, 15 |

**Seed dispatch and starting values [ESTIMATE, source-transcribed candidate from checked-in `kernel.py`]**. Stage counts and compiler layout modes are initial values. They carry no independent M0 gate.

| Row extent | Route and tile | Launch and starting parameters |
|---|---|---|
| `M = 1` | Vector reduction, 4 features per CTA, full K | `ceil_div(N, 4)` CTAs, 4 warps |
| `1 < M ≤ 16` | Short-row GEMM, `16 × 64 × 128` M/N/K tile | `ceil_div(N, 64)` CTAs, 2 warps, 4 stages |
| `16 < M ≤ 64` | Descriptor-fed weight-first GEMM, `tile_M = next_power_of_two(M)`, `tile_N = 64` | `ceil_div(N, 64)` CTAs, 4 warps, `tile_K = 128` and 3 stages when `tile_M ≤ 32`, otherwise `tile_K = 64` and 4 stages |
| `M > 64` | Persistent tensor-core GEMM, `tile_M = 128`, `tile_K = 64`, two FP32 TMEM slots, FP16 output face | `min(device_SM_count, ceil_div(M, tile_M) × ceil_div(N, tile_N))` CTAs. Four default epilogue warps and one worker warp each for supply and MMA before compiler padding. |

| Persistent row extent | `tile_N` | Starting input stages | FP16 output face width | Starting row-tile group |
|---|---:|---:|---:|---:|
| `128 < M ≤ 256` | 128 | 6 | 64 | 8 |
| Other `M ≤ 1024` | 256 | 4 | 64 | 8 |
| `1024 < M < 4096` | 256 | 4 | 32 | 24 |
| `M ≥ 4096` | 256 | 4 | 32 | 16 |

- **Verification examples** — wl34 exercises the vector route, wl42 a partial small GEMM tile, wl25 the exceptional descriptor shape (`M = 56`), wl38 a persistent tail and wl40 multiple persistent tiles per CTA [MEASURED, card manifest and starter report for wl25]. Scope advisory NCU to wl0 for comparison with startup.
- **Local startup profile** — wl0 produced one kernel per call with 152 CTAs, 256 threads/CTA, 213,124 B dynamic shared memory, zero local spill sectors, 46.55–47.96% tensor activity, a 9.54–9.70 barrier-stall ratio and 55.904–56.960 µs kernel-active time [MEASURED, job 1795756245]. The profile covers one input set on the seed tree.
