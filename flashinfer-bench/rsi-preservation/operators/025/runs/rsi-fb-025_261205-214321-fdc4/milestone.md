# RMS normalization milestone

## 0. Problem statement and target

- Operator: BF16 row-wise RMS normalization with a shared per-column weight and a destination-passing output. The fixed workload group is in Worked Example.
- Reference: the frozen SOL-ExecBench scoring baseline in `arch_baseline.json` is 0.0148832225 ms device geomean [MEASURED, board T_b]. The eager definition in `eval/leaderboard/problem.json` is the correctness golden. The card times the student through `eval/bench.py`; `eval/ncu_run.py` is its profiling entry.
- Hardware: NVIDIA B200, Triton targeting SM100 (`task.toml`, GPU job 1796479187). The inputs supply no peak throughput or bandwidth calibration, and the M0 gate uses launch geometry instead.
- Equivalence judge: the board's correctness verdict and the configured device-time geomean over the whole group. The task target matches the geomean of board `T_SOL`, about 0.1350× the measured `T_b` [ESTIMATE, ratio derived from the frozen baseline and configured target].

target_ms: 0.0020090193
target_window: device

Target source: `task.toml`.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
|---|---|---|---|
| `hidden_states` | `[B, H]` | BF16 | Rows indexed by batch, columns by hidden feature |
| `weight` | `[H]` | BF16 | Same feature order for every row |
| `output` | `[B, H]` | BF16 | Caller-allocated, same logical coordinates as input |

- Entry: module-level `run(hidden_states, weight, output)`, called positionally. Write the result in place and return nothing. The card evaluates `kernel.py` and expects a single-file Python submission.
- For row `b`, define `m[b] = sum_j(x[b,j]²) / H`. Then `output[b,j] = BF16((x[b,j] / sqrt(m[b] + ε)) × weight[j])`. The reference uses FP32 arithmetic up to the final BF16 conversion. See Worked Example for the fixed width and epsilon.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
|---|---|---|
| M0 | D0.1 → D0.2 → D0.3 → M0-gate | Runnable fused Triton entry with the seed's row ownership and launch regimes |

- Starting point: the supplied workspace `kernel.py` gives the architecture and launch values. `prior/SOURCES.json` records the matching prior file as a seed with unknown license. Use its architectural decisions as the starting point and independently author any submission body whose incorporation lacks license permission.
- Baseline evidence: `arch_baseline.json` has board device time and an empty NCU profile. The run has `ncu_available = false`. Job 1796479187 failed with a missing Python header before collecting counters. The launch footprint below is a source-derived expectation, to be verified with an observed GPU launch trace. The board baseline provides the time anchor.

## 3. Decision details

### M0 — Seed architecture and first runnable version

Keep the reduction, normalization and destination store in the same launch. The numeric contract precedes the ownership decision, and ownership determines the dispatch and local resource budget.

### D0.1 Destination-passing precision contract [VERIFY: correctness]

- Action — Establish the positional destination-passing entry and use FP32 for the row statistic and elementwise arithmetic, converting to BF16 for the final write.
- Purpose — Match the golden definition and write directly into the caller's tensor.
- Trigger condition — First runnable delivery for the supplied card.
- Cost — FP32 row values and a scalar statistic occupy registers through their consuming segments.
- Depends on — None. Rooted in the supplied seed and definition.

### D0.2 Fused row ownership [VERIFY: ncu-direct]

- Action — Keep the full reduction and output in one Triton launch [ESTIMATE, seed structure], with each CTA owning a disjoint contiguous output slice and computing its own complete row statistic.
- Purpose — Reuse a CTA-local statistic through its slice's output and expose additional CTAs for small batches without a global intermediate or cross-CTA reduction.
- Trigger condition — For every nonempty call, take the partition count from the launch regime and apply its effective-SM guard. The empty case returns without a launch per the seed.
- Cost — A partitioned row incurs one full-row reduction and input read per owning CTA [ESTIMATE, ownership accounting]. Weight reads and output stores are limited to the owner's slice; use the tensor strides.
- Depends on — ⇐ D0.1

### D0.3 Launch geometry and local resources [VERIFY: ncu-direct]

- Action — Use a full-width reduction tile and cooperative warps within each CTA, with the dispatch and initial launch values in Worked Example. [SYNC: none] [GATHER: none] [PHASE: none]
- Purpose — Preserve the seed's per-CTA work decomposition. Addresses are affine and the warps cooperate on a single row reduction per CTA.
- Trigger condition — For each nonempty workload, resolve its launch regime and effective partition count before dispatch.
- Cost — The reduction segment holds the row values and partial sums; the output segment holds those row values, the completed FP32 row scale and the owned weights until use. Intermediate consumption-path ledger: MMA-to-MMA intermediates none, explicit shared-memory buffers none. The compiler may use CTA-local reduction scratch. MMA layout and MMA overlap are inapplicable. Excess spill warrants checking duplicate live row temporaries and early weight lifetimes before escalating the resource contract to meta.
- Depends on — ⇐ D0.2

### M0-gate — Gate

- [ ] **Entry prerequisite — whole-machine smoke certificate.** Run the current entry through the GPU probe channel at every real workload shape, with destination tensors allocated before each call. Require successful lowering, launch and synchronization for every case. Record the linked probe verdict as `PROBE PASS max_diff=n/a` [MEASURED, probe job when run]. Perform numerical comparison in the separate gate row.
- [ ] **Correctness [VERIFY: correctness].** Submit `M0-gate` on its own and require the board correctness PASS on every workload against the eager golden. Use §5 for the judge and diagnosis checks.
- [ ] **Mechanism-verification line [VERIFY: ncu-direct].** Use a GPU probe with a CUPTI-backed launch trace as the substitute for NCU. In a warmed, synchronized call, isolate the operator's GPU activities from tensor setup and warmup. Check exactly one compute launch per nonempty call [ESTIMATE, derived from the seed's fused entry] and verify its grid dimensions and block thread count against Worked Example, using the SM cap effective in that probe. Cover all observed regimes, including both partitioned regimes and both unpartitioned warp counts on the named workloads. Keep the trace and job verdict. An extra launch falsifies fusion; a grid or block mismatch falsifies the ownership or launch mapping even when correctness and device time look good.

Gate line rulings:

| State | Record |
|---|---|
| PASS | One line with the criterion, value and `[MEASURED, job N]`. |
| DEFERRED | Requires measured ref compliance in the same resource envelope, measured local non-response with mechanism explanation, and a named later gate that can falsify the proposed fix. M0 owns these structural lines and has no receiving gate. The last gate must close every deferred line or give an INFEASIBLE ruling. |
| INFEASIBLE | Apply §6 and send the evidence to meta for its ruling. |
| N/A | Remove a line only when runtime reveals structural inapplicability. A missing trace or a missed applicable criterion calls for diagnosis. |

## 4. Known dead ends

- No measured kernel dead ends. At iteration 0 the student exhausted the decision list because the milestone was absent. The student ledger has no timings or correctness results.

## 5. Global correctness / performance gate

| Signal | Health criterion |
|---|---|
| Correctness | The frozen card uses its `sol_tolerance` defaults: absolute and relative tolerances of 0.01 and a matched fraction of at least 0.99 [ESTIMATE, acceptance values fixed by `eval/leaderboard.py`]. A match satisfies `abs(output - ref) ≤ atol + rtol × abs(ref)`. Shape, dtype, nonfinite values and degenerate outputs remain subject to the board's checks. |
| Output differences | Inspect full-width statistic and epsilon for row-wide error, weight stride for feature-indexed error, and ownership and output stride for unwritten or overlapping slices. |
| Launch footprint | A surplus kernel points to staging or an unfused epilogue. A grid or block mismatch points to the regime selection, SM guard or CTA mapping. |
| Device time | Record the board geomean in the device window against §0. M0 acceptance is smoke, correctness and architecture conformance. |

## 6. Rules

- Deliver individual decisions or a dependency-ordered bundle. A bundle joins its decision IDs with `+` and records shared launch, register and synchronization costs. The bundle receives one ruling. A revert records the composite ID, and narrower retries isolate the failure. Submit `M0-gate` as a separate row.
- Build commits use compilation and local GPU self-checks and are NEUTRAL until whole-machine correctness passes. Use one measured reading per rated commit and label observations `[MEASURED, job N]` and analytic expectations `[ESTIMATE]`. After green, revert clear regressions outside measurement noise. A declared companion group's intermediate regressions settle at its milestone gate.
- Mount high-risk runtime mechanisms individually and smoke each mount. If the same bundle FAILs whole-machine twice in a row, unbundle before retry. Any temporary conservative replacement used under that trigger must be ledgered with `[PLACEHOLDER: D<x>.<y> → <real form>]` and cleared with `[RESTORED: D<x>.<y>]` before gate acceptance.
- Freeze the positional entry and resource topology at M0 acceptance. Scope work to the decision DAG.
- Read the workspace entry, permitted read-only harness and card files, milestone and hardware KB. Oracle and equivalent implementation sources on other branches or outside the authorized workspace are excluded. Use only license-permitted incorporation. Public code must not be copied into a milestone, KB entry or probe. Write independent code within the L0 boundary. The driver voids policy violations.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A metric the reference meets in the same envelope is insufficient. Only meta's `cause_class: INFEASIBLE` stops the loop, with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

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

- `H = 4096` and `ε = 1e-5` [ESTIMATE, fixed inputs to accounting from the benchmark definition]. Tile width equals `H`. The initial launch uses one stage [ESTIMATE, seed configuration].
- Launch geometry [ESTIMATE, seed configuration and CTA ownership]. For a partitioned regime, use the listed partition count `P` only while `B × P` is at most the effective SM count (physical SM count capped by `FK_TARGET_SMS` when set). Otherwise set `P = 1`, retaining the regime's warp count. Launch grid `(P,B)` when `P > 1` and `(B,)` when `P = 1`. Each output slice has width `H/P`.

| Batch `B` | Nominal `P` | Warps per CTA | Block threads |
|---|---:|---:|---:|
| `B ≤ 16` | 8 | 16 | 512 |
| `16 < B ≤ 64` | 2 | 16 | 512 |
| `64 < B ≤ 256` | 1 | 16 | 512 |
| `B > 256` | 1 | 4 | 128 |

- Mechanism probe coverage [ESTIMATE, from the launch rules and card]: use `wl1` for the first partitioned regime, `wl2` for the second, `wl3` for the unpartitioned smaller-row-count launch and `wl12` for the large batch launch. Evaluate the SM guard with the actual probe cap. For example, if the cap is at least 68, these grids are `(8,1)`, `(2,34)`, `(170,)` and `(14509,)` respectively. Include the remaining workloads in smoke and correctness.

| Workload | Batch [ESTIMATE, fixed card input] | Board T_b (ms) [MEASURED] | Board T_SOL (ms) [MEASURED, published board value] |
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
| wl13 | 15 | 0.0075844999999999 | 0.0004 |
