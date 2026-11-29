# rsi-fb-011 milestone

## 0. Problem statement and target

- **Operator** — Dense FP16 projection GEMM with transposed weights. The frozen workload group varies the activation row count and holds the output width and reduction length fixed. See Worked Example for the complete card.
- **Correctness reference** — The eager PyTorch definition in `eval/leaderboard/problem.json`. The frozen `gpu_entry.sh` and `eval/leaderboard.py` run the board judge. The profiling entry is `eval/ncu_run.py`.
- **Performance reference** — [MEASURED] The B200 board's SOL-ExecBench `T_b` device-time geomean is **0.07118616651002772 ms** in `arch_baseline.json`. The device window uses a cold-L2, single-call CUPTI activity span. The board reference carries no NCU signature, and this run's NCU collection is disabled in `loop.toml`. Use the CUPTI and lowered-kernel probe checks in M0.
- **Hardware** — [ESTIMATE] Spec envelope from `target/B200.json`, the repository roofline peaks, and `prior/HARDWARE.md`. Grading uses B200 SM100a with 148 SMs, nominal 2.5 PFLOP/s dense FP16 and 8 TB/s HBM. Development uses GB300 SM103a with 152 SMs. The card locks graphics at 1500 MHz and verifies memory at 3996 MHz. Query the active device for launch sizing and compile source for that device at runtime.
- **Toolchains** — [MEASURED] The development stack recorded in `prior/HARDWARE.md` uses PyTorch 2.10.0 and stock Triton 3.6.0. [ESTIMATE] The pinned grading profile specifies PyTorch 2.9.0 and fbtriton 3.7.1. Stock Triton SM100 compilation is a separate compatibility reading. Graded validation uses the pinned B200 profile.
- **Stop threshold** — [ESTIMATE] The run governor's configured equivalence threshold is the measured board reference divided by the configured throughput ratio of approximately 1.8, in the same device window. The full group geomean governs the stop decision.

target_ms: 0.0395617509
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Storage | Role |
| --- | --- | --- | --- |
| `A` | `[M, K]` | Row-major FP16 | Activations |
| `B` | `[N, K]` | Row-major FP16 | Weights |
| `C` | `[M, N]` | Row-major FP16 | Caller-allocated output |

- The destination-passing interface is `kernel.py: run(A, B, C)`.
- For every valid output coordinate, `C[m,n] = sum_k A[m,k] × B[n,k]`, rounded to the output dtype. The sum covers the entire reduction dimension.
- The harness checks the values written to `C` against the definition reference over the complete frozen group.

## 2. Decision DAG + phase order

| Phase | Goal | Construction order | Closing row |
| --- | --- | --- | --- |
| M0 | Establish the seeded architecture as a runnable, card-valid Triton foundation | D0.1 → D0.2 → whole-machine smoke and mechanism probe | `M0-gate` |

The runnable dispatch establishes the ABI and per-output ownership that the launch topology must preserve. The smoke and mechanism evidence apply to the resulting delivery tree.

## 3. Decision details

### D0.1 Establish the runnable card entry

- **Action** — Make the seeded `kernel.py` dispatcher the runnable destination-passing entry for every frozen workload, with one output owner per tile and FP32 reduction followed by FP16 writeback. [VERIFY: correctness]
- **Purpose** — Establish an authorized first delivery at iteration zero and a complete path from card inputs to the supplied output, including partial row tiles.
- **Trigger condition** — Start here on an empty ledger. Run the actual entry at the primary card workload as the build self-check and record the compile and synchronized launch result. Keep the seeded source in place when the entry works and record the demonstrated contract. Fix any entry or coverage failure here before proceeding.
- **Cost** — One launch per call [ESTIMATE, seeded dispatch], with output tiles carrying their reduction state through completion. No global partial-sum or copy-back allocation is needed.
- **Depends on** — None.

**Algorithm contract** — The dispatch chooses one of the seeded single-row reduction, direct tiled MMA, descriptor-fed weight-first MMA, or persistent tiled MMA routes. Each owns complete output tiles and consumes the full K reduction. The MMA routes maintain an output-stationary accumulator while the inputs stream through K. All routes write directly to `C`. Inter-kernel intermediate ABI and MMA-to-MMA intermediate consumption ledger are empty. [GATHER: none] Feed addresses depend on affine tile coordinates.

### D0.2 Qualify the seeded launch topology

- **Action** — Preserve each seeded tile-ownership and feed organization while qualifying every selected specialization on the development stack and cross-checking the target-compatible source. [VERIFY: ncu-direct]
- **Purpose** — Cover every dispatch route and tail shape with the frozen entry, including the descriptor route used by the archived workload with missing timing activity.
- **Trigger condition** — After D0.1, exercise the dispatch and tile variants in Worked Example. Where a specialization actually fails lowering or launch, isolate that failure in a build probe and repair the affected route. If a target feature or API is confirmed unavailable, qualify a compatible Triton route with the same output ownership, accumulation and DPS contract. Missing timing activity alone triggers a trace check.
- **Cost** — The persistent route carries staged operands in shared memory, FP32 accumulators in tensor memory and a shared writeback slice. The direct and descriptor-fed routes leave internal staging and register allocation to the compiler. Worked Example gives the seed parameters and analytic storage costs. A compatibility route may consume additional bandwidth or registers.
- **Depends on** — ⇐ D0.1.

**Resource topology** — [ESTIMATE] Decisions below are based on the seeded `kernel.py` and `prior/submission.py`. Confirm the compiled route and launch on the active target.

| Route | Ownership and dependency |
| --- | --- |
| Single-row reduction | A CTA owns an output column group and reduces it across K. Compiler-managed registers hold samples and reduction state. [SYNC: none] |
| Direct tiled MMA | A CTA owns an output tile. Its lanes load operand tiles through affine pointers and mask the row tail. [SYNC: none] |
| Descriptor-fed weight-first MMA | A CTA owns an output tile in weight-first orientation and maps the result to row-major output. Operand staging is compiler-managed. [SYNC: none] |
| Persistent tiled MMA | Size the grid by the lesser of the queried SM count and output tile count. Separate producer, MMA and store roles reuse operand stages and output accumulator slots across work tiles. [SYNC: mbarrier-pipeline] |

[PHASE: none] Each route has a single logical MMA consumer per tile or uses the single-row reduction.

| Persistent storage and consumer | Write family | Read family | Lifetime and cost |
| --- | --- | --- | --- |
| Activation and weight operand stages, consumed by MMA [SOURCE: smem] | TMA bulk | MMA shared-memory descriptors | A ready stage belongs to its current K tile until MMA releases it. Lookahead occupies the rest of the operand ring. |
| FP32 output accumulators, consumed by the epilogue | Tensor-core MMA | Tensor-memory load | A slot remains live from its first MMA through its last epilogue read. The free slot allows work on the next output tile to overlap the older tile's drain. |
| Converted output slice, consumed by bulk store [SOURCE: smem] | Cooperative shared-memory write | TMA bulk | The store role owns one slice at a time. Conversion ends the FP32 slice's live range in the epilogue. The shared slice is reusable after its store completes. |

The producer waits for a slot's previous use to retire before refilling it. The MMA consumer waits for the current K tile, then releases that stage after use. The store role waits for the current accumulator to complete. MMA can use another free slot while that accumulator drains and must wait for the prior store release before reusing the same slot. Non-accumulator values live within the input stage or the current epilogue slice. The resource prediction is falsified by a missing feed path, an additional global intermediate launch, or failure when the probe exercises stage and accumulator reuse.

### M0 Gate

- [ ] **Entry prerequisite** — Obtain a driver-recorded whole-machine smoke PASS on the delivery tree before submitting `M0-gate`. Use one `PROBE_REQUEST` script to invoke the frozen `run(A, B, C)` on every real card workload and synchronize after each launch. Record the covered workload IDs and `PROBE PASS max_diff=n/a` only after all launches complete.
- [ ] **Correctness** [VERIFY: correctness] — Full frozen board judge PASS for every workload, including all row tails, with the card's own reference and tolerance.
- [ ] **Launch mechanism-verification line** [VERIFY: ncu-direct] [ESTIMATE] — After JIT warmup, a CUPTI activity probe of the same entry on each frozen workload must record exactly one CUDA compute kernel per call, in the expected route for that shape. The count follows the single-launch DPS architecture in D0.1 and the seeded dispatch. Capture the workload ID and CUDA kernel activity name, including at the previously untimed shape. The scoring reference supplies timing only.
- [ ] **Sync mechanism-verification line** [VERIFY: correctness] [ESTIMATE] — With reference `stall_barrier` unavailable, require a GPU probe to show that the compiled persistent specialization retains independent stage-ready/release and accumulator-ready/release handoffs in its lowered Triton IR, and completes a real-shape launch that reuses both the stage ring and accumulator slots. This checks the handoff directly against the source-derived topology in D0.2. Record the compiled artifact and observed probe verdict.

Submit the closing gate as a separate row. Record the timed-window geomean against `arch_baseline.json` for the governor. M0 closure requires the checklist evidence and uses no absolute latency cutoff.

| Ruling | Required record |
| --- | --- |
| PASS | One line with the check, reading and [MEASURED, job] evidence. |
| N/A | Remove a line only if runtime evidence establishes structural inapplicability. |
| DEFERRED | For an eligible performance line, show measured same-envelope reference reachability, measured local non-response with attribution, and a named planned receiving gate with a falsification condition. Correctness and structural completion are required at M0. |
| INFEASIBLE | Document the metric-by-metric reference comparison and follow §6. Give every unresolved eligible line a final ruling at the last structural gate. |

## 4. Known dead ends

The student trajectory is empty at patch entry. [MEASURED] The seeded submission's archived B200 run in `prior/baseline-b200.json` reports missing timing activity for one workload. This is a coverage lead for the smoke and activity checks. The archive provides no root-cause ruling.

## 5. Global correctness / performance gate

| Signal | Source and response |
| --- | --- |
| Correctness | Apply `sol_tolerance` and the sanity checks in the frozen `eval/leaderboard.py` for every workload. Inspect the failing workload's diff for output addressing, the row tail, or reduction coverage. |
| Missing timing activity | Inspect the recorded CUDA activity for the specific frozen workload after a synchronized launch. Track launch completion and timing collection as separate observations. |
| Persistent launch failure | Use the build probe to localize the failing specialization. Check target compilation, descriptor/tail bounds or stage and accumulator reuse as indicated by the failure. |
| Performance | Compare the complete group geomean with the measured board reference in the declared window. Compare official B200 results with official scores. Use locked GB300 results for local comparisons. |

## 6. Rules

- Keep the card, timing window, evaluator, public signature and topology frozen. Student implementation edits belong in workspace `kernel.py`. Hardware interface guidance belongs in `KB_DIR`. Preserve a source route compatible with the graded target.
- Deliver decisions in dependency order. Build sub-steps compile and run a local contract probe and are recorded as NEUTRAL until whole-machine correctness first passes. Record one measurement per evaluated commit. After green, revert a clear independent regression beyond measurement noise. For a bundle, join the IDs with `+`, disclose shared budgets and knobs, and attribute the reading and any revert to the bundle.
- When newly mounting high-risk runtime mechanisms, mount one at a time and smoke after each. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it before retrying and use any temporary conservative form only as a failure response. Record `[PLACEHOLDER: D<x>.<y> → real form]` and `[RESTORED: D<x>.<y>]` as applicable. Clear the placeholder ledger before the closing gate.
- Mark actual readings [MEASURED] with the source or job and forecasts and analytic configurations [ESTIMATE] with their basis.
- Read the current workspace, the frozen harness, permitted `prior/` materials and the permitted hardware KB. Keep the seeded file in place. Reuse additional code only under a permitting license. `prior/SOURCES.json` records the bundled submission license as unknown. Public material may inform independently described mechanisms where the harness allows access. The milestone, KB and probes may not copy online code. Oracle source, hidden reference implementations and other branches are outside the read set. Copied optimized bodies or edits to the frozen judge invalidate the delivery.
- For INFEASIBLE, compare every implicated metric with the reference and give the reachability counter-proof. A reference result at the same resource envelope that meets the metric does not establish infeasibility. The loop stops on a driver-accepted meta `cause_class: INFEASIBLE` with BLOCKED reachability and floor above the governor's cutoff.

**Tightness rules** (template §B)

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

[ESTIMATE] Fixed configuration from the frozen card `eval/leaderboard/problem.json`. All 43 workloads have `N = 28672` and `K = 4096`.

| Workloads in card order | M values |
| --- | --- |
| `wl0–wl15` | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| `wl16–wl31` | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8 |
| `wl32–wl42` | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

[ESTIMATE] Initial configuration read from the seeded source. Tiles are listed in output M, N, K order. Stage depth, column slice size and M-group size are seed settings within the routes.

| Dispatch condition | Route and initial tile | Other seed settings |
| --- | --- | --- |
| `M = 1` | Single-row reduction, 4 output columns per CTA over full K | 4 warps |
| `1 < M ≤ 16` | Direct MMA, `16 × 64 × 128` | 2 warps, 4 stages |
| `16 < M ≤ 64` | Weight-first MMA, `next_power_of_2(M) × 64 × B_K` | 4 warps. `B_K = 128`, 3 stages through tile height 32. `B_K = 64`, 4 stages above it. |
| `128 < M ≤ 256` | Persistent, `128 × 128 × 64` | 6 stages, 64-column store slice, M-group 8 |
| Other `64 < M ≤ 1024` | Persistent, `128 × 256 × 64` | 4 stages, 64-column store slice, M-group 8 |
| `1024 < M < 4096` | Persistent, `128 × 256 × 64` | 4 stages, 32-column store slice, M-group 24 |
| `M ≥ 4096` | Persistent, `128 × 256 × 64` | 4 stages, 32-column store slice, M-group 16 |

- [ESTIMATE] The persistent launch requests 4 default warps with a one-warp producer and one-warp MMA worker, and uses 2 FP32 accumulator slots. For the wider tile, logical accumulator payload is `2 × 128 × 256 × 4 B = 256 KiB`. A 64-column writeback slice and 4 operand stages require `(4 × (128 + 256) × 64 + 128 × 64) × 2 B = 208 KiB` of shared payload before compiler and barrier overhead.
- [ESTIMATE] Use `wl0` for D0.1. In D0.2, `wl34` exercises the single-row route, `wl35` the direct MMA tail, `wl29` and `wl25` the two descriptor-fed tile settings, and `wl38` and `wl39` persistent row tails. `wl40` has enough persistent work per CTA to exercise repeated accumulator-slot reuse. [MEASURED] The archived B200 missing timing activity was `wl25` at `M = 56`.
