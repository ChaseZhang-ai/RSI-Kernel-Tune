# FP16 GEMM milestone

## 0. Problem statement and target

Compute the destination-passing GEMM in `eval/leaderboard/problem.json` over the complete workload group in the Worked Example. The frozen `eval/bench.py` entry uses the definition's eager matmul for correctness and `window.toml` for the timed boundary.

target_ms: 0.016688183485214888
target_window: device

- [MEASURED] Architecture timing anchor: SOL-ExecBench board baseline T_b, geometric mean **0.020025820182257865 ms** on B200, from `arch_baseline.json` with basis `cupti_kernel_span`. The governor's target is T_b divided by the configured **1.20** equivalence ratio.
- The board supplies timing only. `loop.toml` supplies no in-job timed reference or NCU collection for this gate. The eager golden supplies values. The checked-in `kernel.py` and its identical `prior/submission.py` supply the starting architecture.
- [ESTIMATE] Hardware specification basis: official B200, SM100/SM100a, 148 SMs, 2,500 dense FP16 TFLOP/s and 8 TB/s nominal bandwidth. Local GB300 uses SM103 and 152 SMs with graphics locked at 1500 MHz and memory verified at 3996 MHz. Query capability and SM count at launch selection, compile portable source for the active device and cross-check SM100 lowering. Local fixed-clock readings are comparative evidence. Use B200 results for official comparisons.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type | Card layout |
| --- | --- | --- | --- |
| A | M × K | FP16 | Row-major, reduction dimension contiguous |
| B | N × K | FP16 | Row-major, reduction dimension contiguous |
| C | M × N | FP16 | Row-major, output-column dimension contiguous |

For each valid output coordinate, C[m,n] is the FP16 rounding of the sum over k of A[m,k] × B[n,k]. The DPS entry `run(A, B, C)` writes the result into the supplied C on the caller's CUDA stream. Input generation, allocation and reference comparison are outside the call.

## 2. Decision DAG + phase order

| Phase | Goal and order |
| --- | --- |
| M0 | Establish the checked-in single-launch architecture at the normal entry. D0.1 fixes the common call and reduction contract. D0.2 and D0.3 derive the direct and persistent routes from that contract. Once both routes have a whole-machine smoke certificate, submit M0-gate on its own. |

The architecture reference has an empty NCU signature. The launch checks in §3 use CUPTI activity and the seed's analytically derived launch footprint. Compare official device time to the board's archived T_b in the same window.

## 3. Decision details

### D0.1 Destination-passing construction

- **Action** — Start from the checked-in `kernel.py`, bind its existing `run(A, B, C)` to the frozen card, and establish complete full-K, FP32-accumulating ownership of output tiles with an FP16 final store.
- **Purpose** — Give every route the same interface, input layouts and numerical contract. Each output tile has a single owner, so the call uses one computational launch with no global workspace, split-K merge or materialized B transpose.
- **Trigger condition** — First M0 construction step for every card workload. Retain seed behavior that already satisfies the contract and repair any mismatch at the entry before route-specific work.
- **Cost** — Full reduction per owner and an accumulator live across that reduction. Intermediate consumption-path ledger: none. Every MMA consumes the original input operands, and its result feeds accumulation or the final store. Cross-kernel intermediate ledger: none.
- **Depends on** — Root | ⇒ D0.2 D0.3
- [VERIFY: correctness] Frozen-card correctness for the DPS output, including a partial final M tile.

### D0.2 Direct dispatch

- **Action** — Keep output-column reductions for the smallest row counts, pointer-fed tiled dot for the next range, and weight-first descriptor-fed tiled dot with grouped M rasterization for the remaining direct range.
- **Purpose** — Use enough independently launched work at low M while retaining a full reduction per output owner. The descriptor route maps the operand orientation back to the common C layout at the epilogue.
- **Trigger condition** — Apply the direct regimes in the Worked Example. Keep the stride-aware pointer route available when descriptor alignment/layout or target support is unavailable, using the corresponding shape parameters.
- **Cost** — The smallest route streams B through FP32 reductions. Tiled routes hold a tile accumulator and stage input operands at the compiler-selected layout. The descriptor tile depths are starting values. The single CTA team consumes its own affine input stream [SYNC: none] [GATHER: none] [PHASE: none].
- **Depends on** — ⇐ D0.1
- [VERIFY: ncu-direct] Direct launch count and CTA grid from GPU activity, with CUPTI as the collection path.

### D0.3 Persistent dispatch

- **Action** — Keep the large-M persistent Gluon route with an affine TMA operand ring, one tensor-core consumer partition, FP32 tensor-memory accumulator slots and a separate TMA epilogue.
- **Purpose** — Keep operand transfer ahead of tensor-core consumption and drain a completed tile while the consumer accumulates the next one. Use grouped M rasterization and cap the persistent grid at the queried device SM count.
- **Trigger condition** — Use the persistent regimes in the Worked Example on the compatible Blackwell path. Build for SM103 locally and check the corresponding SM100 specialization before delivery. Use D0.2's full-K pointer route where this feature path is unavailable.
- **Cost** — The operand stage and MMA consume the same K slice. The stage ring and output exchange occupy shared memory, while accumulator slots occupy tensor memory. Role-local registers hold addressing, synchronization state and the current converted output slice. The compiler selects register allocation. Use the Worked Example for the initial ring depth and output slice settings.
- **Depends on** — ⇐ D0.1 D0.2
- [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- [VERIFY: ncu-direct] Persistent grid and active-device selection from GPU activity, with CUPTI as the collection path.

Persistent resource topology [ESTIMATE], from the checked-in seed's source declarations:

| Buffer | Write and read paths | Lifetime and live-set bound |
| --- | --- | --- |
| A and B operand rings | TMA global-to-shared write, tensor-core shared-descriptor read | One A and one B tile per stage. Producer may fill later stages while MMA consumes a ready stage. Reuse waits for retirement of that stage's MMA read. |
| FP32 accumulator slots | Tensor-core writes in tensor memory, epilogue loads by output slice | One current tile per slot. MMA begins another tile in a free slot while the epilogue drains a completed slot. Release follows the final read of that slot. |
| FP16 output exchange | Layout-aware shared write, TMA shared-to-global read | One epilogue slice in shared memory. The previous store must release the exchange before the next overwrite. Conversion ends the FP32 slice's register live range. |

### M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Before submitting the gate row, submit a GPU layout probe through `PROBE_REQUEST` that calls the delivered `run` on the real card shapes, synchronizes the caller's stream, and demonstrates that every dispatched specialization lowers and completes. Record the job and `PROBE PASS max_diff=n/a`. Keep allocations and value comparisons outside the smoke's launch check. Smoke any newly mounted launch-risk mechanism individually.
- [ ] **Correctness** [VERIFY: correctness]. Submit the frozen whole-machine eval for the entire group. Every workload must pass the §5 judge, with the output written into C.
- [ ] **Mechanism-verification line — single-launch ownership and dispatch** [VERIFY: ncu-direct]. In an isolated, warmed GPU activity probe, record the CUDA compute launch count and grid for one call per real shape, with allocation and input setup outside capture. Require the [ESTIMATE] one-launch footprint and grid formulas in the Worked Example, derived from full-K output ownership in the checked-in seed and the board's one-call boundary. Extra launch activity or a grid mismatch falsifies the corresponding M0 routing contract. Use CUPTI kernel activity or the card's CUDA profiler collection path as the direct observable.
- [ ] **Mechanism-verification line — persistent handoff** [VERIFY: correctness]. On the multi-tile example in the Worked Example, require the GPU probe to see the persistent footprint, and use the compiled specialization's IR to check staged producer/consumer handoffs and accumulator-slot reuse. Require completion on that dispatch and passing full-output correctness at the gate through ring wrap and slot reuse. The seed topology supplies the expected structure [ESTIMATE]. The board archive has no `stall_barrier` reading, so the check uses the compiled path, GPU probe verdict and correctness evidence.
- [ ] **Gate closure.** Record each line's evidence and resolve any miss before closing. Submit `M0-gate` separately from construction. Record device time for the governor using §0's window; M0 closure is based on correctness and architecture evidence.

**Four-state ruling**

| State | Ruling |
| --- | --- |
| PASS | Record the observed result on one line with `[MEASURED, job N]`. |
| DEFERRED | For an eligible metric, require measured reference reachability in the same resource envelope, measured nonresponse to the local levers with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Re-establish all three conditions on every transfer. The final gate must PASS the line or return it to meta as INFEASIBLE. |
| INFEASIBLE | Use §6's reference comparison and reachability rule. |
| N/A | Remove the line only when runtime reveals structural inapplicability. |

If correctness passes and a mechanism check misses, trace the delivered launch and attribute the mismatch before closing the gate.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |
| — | Empty trajectory at authoring | — | — |

## 5. Global correctness / performance gate

| Signal | Health criterion |
| --- | --- |
| Output | All card workloads PASS the SOL-ExecBench judge. [ESTIMATE] Frozen judge settings from `eval/leaderboard.py`: at least 0.99 of elements per output meet absolute error ≤ 0.01 + 0.01 × abs(reference), with the card's finite-value checks. These are configured bounds. |
| Device time | Use the complete group's geometric mean of CUPTI device spans for the threshold in §0. Include every activity the card's timed contract includes and retain its reported timing basis. |
| Launch trace | Unexpected auxiliary work or grid size points to D0.1 ownership or the corresponding D0.2/D0.3 dispatch. |
| Persistent correctness | On a launch failure, inspect the latest mounted mechanism and stage or slot lifetime. On a numerical miss after ring reuse, inspect retirement before overwrite, accumulator reset and final store completion. |

## 6. Rules

- Construction substeps use compile and local probes. Pre-green delivery rows remain NEUTRAL. Delivery granularity is free within the DAG, and every bundle names its joined decision IDs and shared resource budgets. The gate is a separate row. After green, use one measured result per delivered tree and keep changes within the measured noise or better. Price and attribute any bundle revert to the combined row.
- Mount newly introduced TMA, barrier, write-back and register-allocation mechanisms one at a time, with a whole-machine smoke after each mount. If the same multi-decision bundle FAILs twice in a row, unbundle before retry. A temporary downgrade at that point uses the required `[PLACEHOLDER: D<x>.<y> → <real form>]` ledger and a `[RESTORED: D<x>.<y>]` row for restoration. Clear the ledger before submitting the gate.
- Freeze the signature and resource topology at M0. Any later lever tuning requires a planned decision and the relevant gate. Record measured values with their job and estimates with their derivation. Use the governor for the stop threshold.
- Allowed reading: the working tree's `kernel.py`, declared `prior/` inputs, frozen evaluator and card configuration, this milestone, the hardware KB, and local DSL sources. Forbidden reading: original reference implementations, upstream equivalents outside the declared prior, and other branches. Check provenance before reuse, retain the existing seed in place, and reject any delivery that copies online code or copies from a prior with unverified reuse rights.
- Before proposing INFEASIBLE, compare metric by metric with the reference and supply the reachability counter-proof required by the diagnosis protocol. Only meta's INFEASIBLE diagnosis can stop the loop.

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

[ESTIMATE] Fixed workload inputs declared by `eval/leaderboard/problem.json`: N = 5120, K = 2048, and the 25 values of M below, in card order. These are shape inputs.

| Workloads in order | M values in the same order |
| --- | --- |
| wl0–wl4 | 6, 1, 34, 17, 952 |
| wl5–wl9 | 16, 172, 16294, 12251, 64 |
| wl10–wl14 | 63, 2, 93, 4, 289 |
| wl15–wl19 | 5, 25, 8, 492, 14915 |
| wl20–wl24 | 32, 12853, 11006, 8828, 128 |

[ESTIMATE] The seed's dispatch parameters below are source settings. Stage counts are initial settings. TM, TN and TK are tile extents along M, N and K. The eligibility fallback in the last row takes precedence when it applies.

| Eligible M | Route | TM × TN × TK or column span | Warp allocation | Initial stages | Output slice |
| --- | --- | --- | --- | --- | --- |
| 1–2 | Column reduction | 4 output columns per CTA | 8 at M = 1, 4 at M = 2 | — | — |
| 3–8 | Pointer dot | 16 × 16 × 128 | 2 | 4 | — |
| 9–16 | Descriptor dot | 16 × 32 × 256 | 2 | 3 | — |
| 17–32 | Descriptor dot | 32 × 32 × 256 | 4 | 3 | — |
| 33–64 | Descriptor dot | 64 × 64 × 128 | 4 | 4 | — |
| 65–128 | Descriptor dot | 128 × 64 × 128 | 4 | 4 | — |
| 129–192 | Descriptor dot | 64 × 64 × 128 | 4 | 3 | — |
| 193–384 or 769–1024 | Persistent | 128 × 128 × 64 | 4 epilogue + 1 supply + 1 MMA | 5 | 64 columns |
| 385–768 | Persistent | 128 × 256 × 64 | 4 epilogue + 1 supply + 1 MMA | 4 | 128 columns |
| Above 1024 | Persistent | 128 × 256 × 64 | 4 epilogue + 1 supply + 1 MMA | 4 | 32 columns |
| Pointer eligibility fallback | Pointer dot | 32 × 128 × 64 | 4 | 3 | — |

- [ESTIMATE] Launch footprint derived from the selected route and the tile sizes above: one compute launch per call and `N / 4` CTAs for column reduction. The independent tiled routes have `ceil(M / TM) × (N / TN)` CTAs. The persistent route has the lesser of that tile count and the queried SM count. Grouped descriptor and persistent routes use M groups of 4. The persistent route has 2 accumulator slots. For wl23, the 1,380 output tiles exceed two tiles per CTA on either device, exercising both ring wrap and slot reuse.
- [ESTIMATE] Persistent operand storage is `stages × (TM + TN) × TK × 2` bytes and epilogue exchange is `TM × output_slice × 2` bytes, before layout padding and barrier storage. Compare this live-set accounting with compiler resource metadata on the active device.
