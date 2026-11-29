# FP16 GEMM milestone

## 0. Problem statement and target

- Operation and workload group: the frozen SOL-ExecBench card in `eval/leaderboard/problem.json`. All group members are in scope.
- Equivalence judge: the frozen card's correctness and device-window aggregate. The device reading is the cold-L2, single-call CUPTI kernel span, aggregated by geometric mean.
- Reference: [MEASURED] the B200 board scoring baseline in `arch_baseline.json` is 0.016594995338012168 ms for the group. The configured threshold is that baseline divided by the run's equivalence ratio, as recorded in `student/governor_ledger.jsonl`.

target_ms: 0.013829162781676807
target_window: device

- Hardware: use the run's locked GB300 for local smoke and profile evidence and the official B200 (SM100) for grading. Query capability and SM count from the active device. Compile for the active target at runtime and cross-check SM100 compatibility before export. The development lock is specified in `gpu_entry.sh`.

## 1. Problem contract (Math Spec)

- Inputs are FP16 matrices `A[M,K]` and `B[N,K]`. The destination is the FP16 matrix `C[M,N]`.
- `C[i,j] = sum_k A[i,k] * B[j,k]`. The starter uses FP32 accumulation before its final FP16 conversion. The frozen judge defines the numerical acceptance contract.
- Interface: `run(A, B, C)` writes into the supplied destination. The timed window starts with all inputs and the destination already allocated.

## 2. Decision DAG + phase order

| Phase | Decision and closing gate | Prerequisites |
|---|---|---|
| M0 | D0.1 Qualify the supplied Triton starter → M0-gate | Frozen card and seeded `kernel.py` |

- Reference evidence: the board baseline has timing and no NCU signature. For the starter topology, use the local locked-GB300 smoke trace and representative NCU capture in the Worked Example. The board baseline supplies the target denominator.

## 3. Decision details

### D0.1 Qualify the supplied Triton starter

- **Action:** Deliver the seeded `kernel.py::run` on the frozen card by certifying its existing dispatch and resource topology with a whole-group launch smoke. Record D0.1 with the probe result if the starter conforms. If the smoke identifies a launch or contract failure, fix that specific issue in the seeded implementation and repeat the smoke.
- **Purpose:** Establish the first runnable foundation with the existing Triton dispatch, FP32 accumulation, and destination-passing ABI.
- **Trigger condition:** D0.1 is pending and the lineage has no accepted M0 evaluation.
- **Cost:** One synchronized call per frozen workload for smoke coverage and one representative NCU capture for launch and tensor-pipe checks. The persistent route reserves SMEM operand stages and TMEM accumulator slots, with an additional SMEM output face on its bulk-store branch.
- **Depends on:** None.
- **Verification:** [VERIFY: ncu-direct] Count launches and check the persistent launch geometry and tensor-pipe activity. The frozen judge verifies the destination and numerical result.

#### Architecture contract

| Route | Work partition and data flow |
|---|---|
| Single-row contiguous | Direct reduction over K for each output group, then FP16 destination store. |
| Thin contiguous | Tile-local K partials reduced in FP32 inside the same CTA. The CTA owns its final output tile. |
| Wider contiguous | Persistent CTA grid capped by the queried SM count and by the number of output tiles. A TMA producer streams affine operand tiles to SMEM, a tensor-core consumer retains FP32 partials in TMEM, and an epilogue writes the completed tile. Skinny output tiles use weight-first MMA orientation and a direct masked store. Large tiles use conventional orientation and a segmented bulk store. |
| Noncontiguous or ineligible alignment | Stride-aware tiled Triton GEMM. Empty output requires no device launch. |

- [SYNC: mbarrier-pipeline] The persistent route uses a streaming producer-to-MMA handoff and an MMA-to-epilogue accumulator handoff. The other routes use CTA-local computation.
- [GATHER: none] Operand and destination addresses are affine in indices and strides.
- [PHASE: none] The persistent CTA has one MMA consumer role and a separate epilogue role.
- **Intermediate consumption-path ledger:** No completed MMA intermediate becomes an operand of a subsequent MMA. K partials stay in their accumulator until the local reduction or epilogue. No cross-kernel intermediate or workspace is allocated.
- **SMEM inventory and access families** [INFERRED, seeded source]: input rings serve the global-to-MMA path via TMA writes and MMA descriptor reads. The bulk-store branch has a reusable FP16 output face written from the TMEM epilogue and read by TMA. Barrier state belongs to the operand and accumulator slot handoffs.
- **Issue order and live set** [INFERRED, seeded source]: each MMA K slice waits on the matching current slice while future slices can fill other slots. Reuse waits for consumption of the previous use of that slot. The producer can fill the available ring at the start without waiting on a preceding tile. The epilogue waits for completion of its output tile, with a later tile eligible to accumulate concurrently when a spare accumulator slot exists. The MMA partials reside in TMEM. The epilogue keeps at most the current direct output tile or bulk-store segment in its register working set, plus indexing state. Conversion ends the FP32 epilogue fragment's lifetime. If profiling identifies spills, shorten epilogue temporary lifetimes and check duplicate addressing state before reopening the topology.
- **Starting settings:** See the Worked Example for tiles and initial pipeline depths. The phase freezes the dispatch, slot ownership, and data flow. Changing a lever requires a later priced decision.

### M0 Gate

- [ ] **Whole-machine smoke certificate prerequisite.** On the delivered tree, request a probe that loads the frozen workload views, invokes the seeded destination-passing entry at their real shapes, and synchronizes each launch. Trace the expected dispatch families and exercise the stride-aware entry once with a legal strided destination. Emit `PROBE PASS max_diff=n/a` after all launch checks pass. Run this probe before submitting the separate `M0-gate` row.
- [ ] **Correctness** [VERIFY: correctness]. Require the frozen judge's PASS on every workload in the group, with the original ABI and tolerances.
- [ ] **Architecture conformance** [VERIFY: ncu-direct]. The full-group launch trace has one output-producing kernel per nonempty call and the expected family for each regime [MEASURED, starter smoke]. On the representative persistent workload, the grid follows `min(output_tile_count, device_sm_count)` and input-ring SMEM is present. Compare the local block, grid, and SMEM readings against the starter footprint in the Worked Example. Investigate wrong dispatch or an absent ring before closing.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. On the representative persistent workload under the same local lock, require `tensor_pct >= 0.80 * starter_tensor_pct` [ESTIMATE, relaxed lower bound from the measured starter trace]. This allows moderate cross-job variation and catches a substantial collapse in tensor activity. A correctness or timing pass with this line missed calls for attribution before closure.
- [VERIFY: ncu-direct] **Sync attribution (advisory).** Record `stall_barrier` on the same representative workload. Use the starter reading and its 1.25× advisory band [MEASURED and ESTIMATE in the Worked Example] to investigate a loss of overlap, beginning with operand-ready and accumulator-ready wait targets.

**Gate rulings.** Record a clean PASS on one line with the measured job result. DEFERRED requires a measured reference meeting the line in the same resource envelope, measured nonresponse to local levers with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Correctness and structural completion cannot be deferred. N/A removes a structurally inapplicable line discovered at runtime. Use INFEASIBLE only under the Rules. Resolve all deferred lines at the last structural gate.

## 4. Known dead ends

- The driver stopped at iteration zero with the milestone absent. No student implementation attempt or performance dead end was evaluated.

## 5. Global correctness / performance gate

- Require the frozen SOL-ExecBench judge across the complete workload group. The card's numerical and integrity checks are authoritative.
- The driver compares the complete device-window geometric mean with the target in §0. Record the timing basis and per-workload readings. M0 closes on smoke, correctness, and architecture and mechanism evidence.
- Launch or dispatch mismatch → inspect the capability branch, output-tile geometry, and argument eligibility. Low `tensor_pct` with elevated `stall_barrier` → inspect ring handoff and wait order. High local spill traffic → inspect live ranges in the epilogue and address calculation.

## 6. Rules

- Deliver in phase and dependency order. Substeps in the build phase have compile and probe self-checks and are recorded as NEUTRAL. Submit a gate row separately from delivery decisions. After green, each changed tree receives one whole-machine evaluation. A notes-only row may reuse that tree's last KEEP reading.
- Mount newly introduced high-risk runtime mechanisms one at a time with a successful smoke after each mount. If the same bundle fails whole-machine twice in a row, unbundle before retry. Any temporary fallback after that trigger must be declared with the driver's placeholder tag and cleared with the corresponding restored tag before closing the gate.
- Preserve the frozen signature, topology and card. Apply the watermark ratchet beyond measurement noise. A multi-decision commit names every ID joined with `+`, records its shared resource budget, and is measured and reverted as a single bundle. Attribute a bundle failure to the composite ID.
- Label runtime evidence [MEASURED] with its reading or job and label derived expectations [ESTIMATE] with their basis. File-sourced settings cite their input. Use device-matched evidence for comparative claims, and official B200 runs for comparisons to public scores.
- L0 allowed paths include the seeded `WORKSPACE/kernel.py`, this milestone, read-only card infrastructure, the KB, and the installed DSL sources. Use only the current branch. Oracle sources, equivalent external implementations, and other branches are forbidden. Copying implementation bodies into the milestone, KB, or probes is forbidden. The driver and frozen card reject prohibited reads and disallowed implementations, including delegating the candidate computation to a library. The seed already in the tree is the authorized starting point.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. Meta may stop via `cause_class: INFEASIBLE` only when reachability is BLOCKED and the certified floor exceeds the configured bound. Send a missed line to diagnosis with its evidence when these conditions cannot be established.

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

- **Frozen group** [MEASURED, board archive]: the device reference aggregates 43 workloads. The frozen card specifies `N = K = 4096` and the listed `M` values span 1 through 8192. Use the listed group as-is.
- **Seed routing and parameters** [ESTIMATE, starting settings from the supplied `kernel.py`]: the contiguous fast paths require 16-byte alignment. `M = 0` exits before launch. Tile triples are ordered `(M, N, K)`.

| Preset | Seed shape predicate | Tile or output group | Starting settings |
|---|---|---|---|
| Direct reduction | `M = 1` | 4 output columns per CTA | Full K reduction |
| Thin GEMM | `1 < M <= 16` | `(16, 16, 128)` | 4 intra-CTA K partials |
| Weight-first persistent | `16 < M <= 128` | `(min(64, next_power_of_2(M)), 64, 256)` | 3 input stages, 1 accumulator slot, direct store |
| Weight-first persistent | `128 < M <= 256` | `(64, 128, 128)` | 4 input stages, 1 accumulator slot, direct store |
| Conventional persistent | `M > 256` | `(128, 256, 64)` | 4 input stages, 2 accumulator slots, 32-column bulk-store segments |
| Stride-aware GEMM | Any noncontiguous or ineligible-alignment argument | `(32, 64, 64)` | Explicit strides |

- **Launch checks** [MEASURED, local locked GB300 starter smoke]: 43 frozen calls each launched one kernel and synchronized. `wl34` used the direct reduction. `wl30`–`wl33`, `wl35`, and `wl42` used the thin GEMM. The other workloads used the persistent GEMM. An extra `wl0` call with a strided destination launched the stride-aware GEMM and synchronized. The launch probe returned `PROBE PASS max_diff=n/a`.
- **Representative footprint** [MEASURED, local locked GB300 NCU capture of `eval/ncu_run.py` on `wl0`]: at `M = 256`, `_matmul` used 128 CTAs, 256 threads per CTA, and 196844 bytes of dynamic SMEM. `tensor_pct` was 21.31% and `stall_barrier` was 8.08 in NCU ratio units. The expected grid is `min(ceildiv(256,64) × ceildiv(4096,128), queried SM count)` [ESTIMATE, tile-count formula]. The local tensor floor is 17.048% [ESTIMATE, 0.80 × 21.31%]. The sync attribution band tops out at 10.10 [ESTIMATE, 1.25 × 8.08].
- **Numerical check** [MEASURED, local locked GB300 frozen judge]: `bash gpu_entry.sh correctness` passed all 43 workloads on the seeded tree. The frozen card defaults to `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99` for this group [frozen judge settings]. Use the delivered tree's gate result for acceptance.
