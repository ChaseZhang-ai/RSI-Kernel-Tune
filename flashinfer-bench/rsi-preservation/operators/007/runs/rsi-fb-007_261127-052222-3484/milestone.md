# rsi-fb-007 milestone

## 0. Problem statement and target

- **Operator** — Dense GEMM `C = A @ B.T` with destination-passing `run(A, B, C)`. The frozen workload group is listed in Worked Example. `eval/leaderboard/problem.json` defines the inputs, outputs, and eager PyTorch golden reference.
- **Scoring reference** — The B200 SOL-ExecBench `T_b` group geometric mean is 0.016594995338012168 ms [MEASURED, `arch_baseline.json`], using `cupti_kernel_span`. `gpu_entry.sh all` runs the frozen correctness and timing card. `gpu_entry.sh ncu` profiles the seeded architecture through `eval/ncu_run.py`.
- **Equivalence judge** — The ratio of the scoring reference geometric mean to the candidate geometric mean in the same device window and workload group. The configured stop threshold corresponds to approximately 2.75× the scoring reference throughput [ESTIMATE, derived from the measured baseline and the governor's configured target]. The target below is the exact configured value in `student/governor_ledger.jsonl`.
- **Hardware envelope** — The target profile specifies NVIDIA B200 SM100/SM100a with 148 SMs, 256 KiB TMEM per SM, and 8 TB/s rated HBM bandwidth. The development profile records GB300 SM103 with 152 SMs [MEASURED, `target/dev.json`]. Local NCU evidence was collected with clocks locked at 1500 MHz graphics and 3996 MHz memory [MEASURED, job 1795756952].
- **Compiler profiles** — Qualify locally with PyTorch 2.10.0 and stock Triton 3.6.0 and grade with PyTorch 2.9.0 and fbtriton 3.7.1, per `prior/HARDWARE.md`. Query the device capability and SM count at runtime. Cross-check source compilation for SM100 and validate launch, correctness, and workload coverage on the official B200 profile.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout and ownership |
| --- | --- | --- | --- |
| `A` | `(M, K)` | FP16 | Row-major on the card, reduction dimension last. Read-only. |
| `B` | `(N, K)` | FP16 | Row-major on the card, reduction dimension last. Read-only. |
| `C` | `(M, N)` | FP16 | Row-major on the card, preallocated by the caller. `run` writes the result in place. |

- For each valid output coordinate `(i, j)`, `C[i, j]` is the FP16 result of the dot product `sum over k of A[i, k] × B[j, k]`. The output's column index selects a row of `B`. Each output element covers the full reduction extent.
- The timed call receives the inputs and preallocated output specified by `window.toml`. The seeded entry point also handles strided or unaligned buffers and empty `M`.

## 2. Decision DAG + phase order

| Phase | Build order | Delivery |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Establish and verify the seeded single-launch architecture and freeze its entry point and topology. |

- **Architecture anchor** — The supplied `prior/submission.py` is the same source as the seeded `kernel.py`. The local NCU preflight supplies the launch footprint and handoff stall reading in Worked Example [MEASURED, job 1795756952]. Its counters apply to the representative GB300 case. The B200 scoring baseline in §0 supplies the timing denominator.

## 3. Decision details

### M0 — Runnable starter architecture

#### D0.1 Establish the seeded GEMM dispatch and resource topology

- **Action:** Use the existing `kernel.py` as the M0 implementation and verify its dispatch, resource paths, and launch on the frozen card. Record the verified starter under this decision, with the smoke job as evidence. Resolve a compilation or launch failure in the affected route before submitting the gate.
- **Purpose:** Establish the destination-passing entry point and independent output-tile ownership across the shape group. Each nonempty call selects one kernel [ESTIMATE, starter launch structure]. Each CTA finishes its assigned outputs with FP32 accumulation and FP16 destination stores [ESTIMATE, starter arithmetic]. Partial sums and output rearrangements stay within the CTA.
- **Trigger condition:** Start here when the student ledger has no closed M0. Retain the starter's dispatch precedence for layout and alignment eligibility, single-row reduction, thin-row tensor computation, and the persistent tensor route. Use the regime table in Worked Example.
- **Cost:** The thin-row route reduces its K partitions inside the CTA, which adds a local reduction. The persistent route uses shared operand storage proportional to supply depth and an on-chip accumulator slot per in-flight output tile. Direct output uses the accumulator's register load layout. Segmented output adds one shared staging face. See the inventory below for ownership and lifetimes.
- **Depends on:** None. This is the root. M0-gate follows this decision as a separate row.

**Algorithm and launch contract**

- Keep the existing small-shape and layout routes. The single-row route uses a CTA-local FP32 reduction over K. The thin-row route uses tensor-core partials with a CTA-local FP32 merge. The strided or unaligned route uses a stride-aware tiled dot. The empty-row case needs no GPU launch.
- The persistent route assigns disjoint output tiles to CTAs and caps the resident worker grid by the smaller of the tile count and the queried SM count. Distinct producer, MMA, and epilogue roles share rings within each CTA. Smaller persistent regimes use the weight-first accumulator orientation with direct stores. The largest regime uses the output orientation and segmented writeback. Tile, partition, and dispatch settings are in Worked Example.
- [GATHER: none] All operand addresses derive from tile coordinates and strides. [PHASE: none] Each persistent CTA has one MMA consumer role [ESTIMATE, starter role assignment]. [SYNC: mbarrier-pipeline] The persistent route has readiness and reuse handoffs per operand stage and per accumulator slot. The other routes have no dedicated cross-role supply pipeline.

**Resource topology and intermediate consumption-path ledger**

| Buffer or intermediate | Owner and lifetime | Write and read paths |
| --- | --- | --- |
| A and B shared operand rings | CTA producer fills a free slot and publishes it to the MMA role. The MMA completion returns that slot to the producer. | TMA global-to-shared writes with tiled shared layouts, then descriptor reads by `tcgen05` [SOURCE: smem]. Each stage supplies one K tile to the consumer. |
| Shared handoff state | CTA-local readiness and reuse state for each operand stage and accumulator slot, live across tile iterations. | Per-slot mbarrier arrival, completion, and wait. |
| FP32 TMEM accumulator slots | MMA role owns each tile through K and publishes the result. The epilogue releases the slot after extracting its last fragment. | TMEM accumulate followed by an epilogue fragment read to registers, conversion to FP16, and the selected output store. |
| FP16 shared output face | Segmented epilogue owns one reusable segment. The outstanding store completes before reuse. | Register-to-shared tiled store followed by a TMA shared-to-global read of the face. The direct epilogue writes `C` from registers. |

- **Issue order and live set** — The producer can fill future free stages while MMA consumes ready stages. Operand slots stay live until their MMA use completes. Available accumulator slots can allow the following tile's MMA to run during the preceding tile's epilogue. Keep live accumulator tiles in TMEM across K. The segmented epilogue holds one output segment in registers at a time [ESTIMATE, starter segment lifetime]. Conversion ends the FP32 fragment's register lifetime. The direct epilogue loads one complete tile [ESTIMATE, starter scope]. Each route has a single final store of every valid output element. Check the measured representative shared footprint in Worked Example and attribute any overflow to the relevant operand ring or epilogue face before changing the schedule.
- **Decision verification** — [VERIFY: correctness] Frozen output contract on the entire workload group. [VERIFY: ncu-direct] Representative launch footprint and synchronization check in M0-gate. The supply depth values in Worked Example are starting levers. Any tuning needs a later decision and its own measurement.

### M0-gate — Gate

- [ ] **Entry prerequisite** — Record a whole-machine smoke `PROBE PASS max_diff=n/a` on the delivered tree after every kernel route used by the frozen workloads has lowered and completed a real-shape launch, with device synchronization. Include a strided or unaligned invocation to cover the retained layout route. Record workload or route coverage in the probe log.
- [ ] **Correctness** [VERIFY: correctness] — Submit `M0-gate` as a separate row for the frozen card. Require the full workload group's PASS and integrity verdict under §5.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — On the representative input, use the card's explicit NCU job to compare the launch count and geometry with the starter signature in Worked Example. Expect parity in the number of launches per call, grid, and block size. Record shared allocation and spills with the same profile to diagnose a footprint mismatch.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On that same persistent launch, `stall_barrier` must be at or below the Worked Example limit relative to the starter anchor. Use the maximum per-launch value of `smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio` on the same locked GB300 profile. This allows the stated margin for variation and catches substantially increased waiting at the operand and accumulator handoffs. Submit the card's `ncu` task explicitly for this check.
- [ ] **Timing coverage** — Record a valid device reading for every frozen workload and the group geometric mean against §0. Missing timing activity is a coverage failure. M0 closes on correctness and architecture evidence, without an absolute latency cutoff.

| Ruling | Gate record |
| --- | --- |
| PASS | Record one line with the observable and `[MEASURED, job N]` evidence. |
| DEFERRED | A performance or mechanism line requires all three: a measured reference pass in the same resource envelope, measured local lever non-response with an explanation, and a named planned receiving gate with a falsification criterion. This DAG currently has no receiving gate. |
| INFEASIBLE | Apply §6 after a metric-by-metric comparison and a reachability counterproof. At the final structural gate, settle any deferred line as PASS or INFEASIBLE. A correctness or structural completion miss requires repair before closing. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. Recheck attribution before closing a gate with a missed mechanism line. |

## 4. Known dead ends

- No student trajectory entries exist. Iteration zero ended before evaluation because the milestone was absent.

## 5. Global correctness / performance gate

- **Correctness** — Use the frozen SOL-ExecBench judge in `eval/leaderboard.py`. The card's configured defaults require finite values and a matched fraction of at least `0.99` where `abs(C - ref) ≤ 0.01 + 0.01 × abs(ref)`. Apply the card's sanity and integrity checks, including fresh inputs. Verify output orientation, complete K reduction, row tails, and writes to the supplied destination.
- **Performance** — Use the geometric mean over the full frozen group in the device window in §0. Keep B200 score evidence, GB300 comparative measurements, and NCU kernel activity readings identified by their respective windows. Interpret missing timing records separately from compiler errors, launch errors, and numeric failures.

## 6. Rules

- **Delivery** — Choose the granularity of build work within the decision. Build steps compile and self-check by probe. The first whole-machine correctness and performance reading belongs to the separate `M0-gate` row. Freeze the entry signature and resource topology after acceptance. Subsequent accepted commits record one measured reading per distinct tree, reusing a qualifying reading of the same tree per the driver. Keep the post-green performance watermark outside declared companion-group steps, with the driver's noise tolerance.
- **Bundles and failure paths** — Record the decision IDs joined with `+` and the shared knobs and budgets when a delivery contains multiple decisions. A revert applies to that bundle. Mount any newly introduced launch-sensitive mechanism individually and smoke after each mount. If the same bundle FAILs twice in a row, unbundle it. A temporary form may isolate the fault after that trigger. Record the `[PLACEHOLDER: D0.1 → real form]` and `[RESTORED: D0.1]` tags when applicable and clear the placeholder ledger before the gate.
- **Evidence** — Mark measured values `[MEASURED, job N]` or with the measured artifact. Label derived expectations `[ESTIMATE]` and state the basis. Treat the card's dimensions, tolerances, and the governor's target as configured inputs. Record an unsolved mechanism miss with the four-state ruling in §3.
- **Source boundary** — Use the seeded `kernel.py`, task contract and frozen eval files, provided prior metadata, and the target Triton KB. Take code from a prior only when its license permits reuse. Keep external public material to mechanism research. Copy no online code into milestones, the KB, or probes. Keep oracle implementation bodies and unauthorized sources outside the deliverable. The harness rejects changes to the frozen evaluation files.
- **INFEASIBLE** — Compare the metrics with the reference and document the resource limit. A reference pass in the same envelope is evidence to keep investigating. Stopping requires a meta diagnosis of `INFEASIBLE`, `reachability: BLOCKED`, and a supported floor above `target × 1.20` per the driver rule.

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

**Frozen card scope** — `N = K = 4096`. The following 43 workloads are in the card's order, from `eval/leaderboard/problem.json`.

| Workload IDs | M values |
| --- | --- |
| `wl0`–`wl9` | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184 |
| `wl10`–`wl19` | 176, 168, 160, 152, 144, 136, 128, 120, 112, 104 |
| `wl20`–`wl29` | 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| `wl30`–`wl36` | 16, 8, 4, 2, 1, 7, 35 |
| `wl37`–`wl42` | 972, 70, 2053, 8192, 2379, 15 |

**D0.1 starting settings** [ESTIMATE, settings transcribed from the seeded source]. Dispatch is evaluated top to bottom. Tile axes below are logical output rows, output columns, and K.

| Condition | Route and tile | Starting schedule |
| --- | --- | --- |
| Any buffer is noncontiguous or its pointer lacks 16-byte alignment | Strided tiled GEMM, `(32, 64, 64)` | 4 warps, 3 compiler stages |
| `M = 1` | GEMV, 4 output columns per CTA over all K | 4 warps |
| `1 < M ≤ 16` | Thin GEMM, `(16, 16, 128)` | 4 K partitions in the CTA, 4 warps, 3 compiler stages |
| `16 < M ≤ 128` | Weight-first persistent GEMM, `(min(64, next power of two of M), 64, 256)` | 3 supply stages, 1 TMEM slot, direct store, M group size 1 |
| `128 < M ≤ 256` | Weight-first persistent GEMM, `(64, 128, 128)` | 4 supply stages, 1 TMEM slot, direct store, M group size 1 |
| `M > 256` | Output-oriented persistent GEMM, `(128, 256, 64)` | 4 supply stages, 2 TMEM slots, 32-column writeback segments, M group size 4 for `M > 1024` and 1 otherwise |

- Persistent partition starting settings are 4 warps for the default epilogue partition and 1 warp each for the producer and MMA partitions [ESTIMATE, starter source]. The compiler's launched block size is checked separately.
- **Representative anchor** — `wl0` at `M = 256`. Job 1795756952 recorded 8 `_matmul` launches for the card's 8 profiled calls, or 1 launch per call, with grid `(128, 1, 1)` and block `(256, 1, 1)`. Dynamic shared allocation was 196,844 bytes per block and reported local load and store sectors were both 0 [MEASURED, job 1795756952].
- **Representative resource bill** — The raw operand rings account for 196,608 shared bytes, derived from the FP16 operand tile areas times their supply depth. The logical FP32 accumulator payload is 32,768 bytes for the single TMEM slot. This route uses direct output stores [ESTIMATE, starter inventory arithmetic].
- **Representative handoff limit** — Maximum observed `stall_barrier` was 7.64 inst [MEASURED, job 1795756952]. M0 allows `stall_barrier ≤ 9.55 inst` [ESTIMATE, 1.25× the measured maximum per POLICY §9] on the same representative input and locked development profile.
