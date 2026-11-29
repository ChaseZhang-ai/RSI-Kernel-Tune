# FP16 destination-passing GEMM milestone

## 0. Problem statement and target

- Compute the frozen card’s FP16 matrix product with dynamic row count and caller-owned output. The workload group and launch parameters are in the Worked Example.
- [MEASURED, `arch_baseline.json`] The architecture reference for scoring is the SOL-ExecBench board’s `T_b`, a **0.026853391085167714 ms** B200 device geomean over the complete card group. The definition reference supplies the correctness outputs. The board timing archive supplies no matched NCU signature.
- [MEASURED reference, derived threshold] The task inherits the **1.2×** throughput ratio from `global_config/loop.toml`; divide the measured geomean by that ratio. The comparison uses the card’s `cupti_kernel_span` device basis and the same workload group on both sides.

target_ms: 0.02237782590430643
target_window: device

- Hardware scope from the run configuration: develop on the locked GB300 (SM103, 152 SMs, 1500 MHz graphics and 3996 MHz memory); build the portable source for the official B200 (SM100/SM100a, 148 SMs). Query device capability and SM count for launch decisions. Use full-group B200 results for comparisons to public scores.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Contract |
|---|---|---|---|
| `A` | `(M, K)` | FP16 | Input |
| `B` | `(N, K)` | FP16 | Input, with reduction dimension last |
| `C` | `(M, N)` | FP16 | Caller-allocated destination |

`run(A, B, C)` writes each logical output `C[m,n]` as the FP16 representation of `sum_k A[m,k] · B[n,k]`. Accumulate and combine partial sums in FP32. `M` is runtime-dependent; `N` and `K` are card constants. Use the caller’s current CUDA stream and preserve input values. An empty row dimension requires no stores or launch.

## 2. Decision DAG + phase order

- **M0 → M0-gate.** Freeze the ABI and the per-call launch contract, then check the narrow-row, general-stride and wider aligned routes of the supplied starting tree. Deliver a runnable whole operator. Use `D0.1 → {D0.2, D0.3, D0.4}` and `D0.4 → D0.5`; the separate gate follows all decisions.
- **Architecture evidence.** `prior/submission.py` and the supplied `kernel.py` are byte-identical at entry. The route structure and parameter starts below come from that supplied source. The board reference is available as timings only. [MEASURED, job 1795756187] The locked GB300 preflight profiles the seed on `wl0` and observes the narrow tensor-dot route with the launch footprint listed in the Worked Example. That job gives no wide-route or board-reference counter baseline.
- **Mechanism evidence for M0.** Capture the actual entry-point launches and compiler resource and lowering facts in GPU probes on the delivered tree. For the pipeline, probe the handoffs under ring reuse. The expected launch counts and footprints follow from tile ownership and the resource inventory below [ESTIMATE].

## 3. Decision details

### M0 — Freeze the architecture and deliver the runnable operator

#### D0.1 Destination ABI and output ownership

- **Action** — Preserve the destination-passing entry point and assign every output element to one CTA, with all reduction partials combined within that CTA before its sole FP16 write. [VERIFY: correctness]
- **Purpose** — Preserve the card contract with FP32 accumulation, a single final conversion and no cross-kernel workspace, initialization or merging kernel.
- **Trigger condition** — Every call with nonempty output. For the empty output, return immediately.
- **Cost** — The dependency on the full reduction stays inside the owner CTA. Narrow-row parallelism must come from output tiles or intra-CTA K partitioning.
- **Depends on** — Root decision.

#### D0.2 Narrow aligned rows

- **Action** — Use an output-column grid with warp reductions for the smallest aligned row counts and a tensor-dot tile with disjoint K partitions reduced inside the CTA for the remaining narrow-row regime. [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose** — Use independent output columns to expose parallelism when M cannot fill a broad GEMM grid. Reuse the weight fragment across the rows of a narrow tile.
- **Trigger condition** — The aligned operands fit a narrow-row regime in the Worked Example.
- **Cost** — The vector route keeps a full-K reduction per output column. The dot route holds FP32 partials for the K partitions and pays an intra-CTA reduction and masked row tail. Use the seeded operand orientation for each dot regime and store in logical `(M, N)` order.
- **Depends on** — ⇐ D0.1.

#### D0.3 General strides and portable lowering

- **Action** — Preserve the stride-aware tiled Triton dot route for descriptor-ineligible inputs and as the compatible route if a specialized facility is unavailable on the queried target. [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose** — Keep the same ABI and FP32 accumulator semantics for legal tensor strides and for both architecture targets. Use actual strides for all three tensors and mask the logical row tail.
- **Trigger condition** — A supplied tensor is noncontiguous or fails the descriptor alignment predicate, or target validation shows the specialized path cannot lower for that device.
- **Cost** — Explicit address calculation and a compiler-managed tiled dot pipeline. Record the device or compiler failure behind any architecture routing and verify that the specialized path still runs on targets that support it.
- **Depends on** — ⇐ D0.1.

#### D0.4 Wide aligned tile ownership and resource placement

- **Action** — Use descriptor-fed Blackwell tensor-core tiles, keeping the FP32 output tile in TMEM across the full K reduction. Use one CTA per logical tile or an SM-count-capped persistent grid according to the Worked Example. [VERIFY: correctness] [GATHER: none] [PHASE: none]
- **Purpose** — Decouple independent output tiles while bounding persistent workers by the current device. Keep the A/B operand views in shared-memory descriptor layouts with K contiguous in storage, treating the B view as transposed at the MMA interface.
- **Trigger condition** — Aligned contiguous operands above the narrow regime and a target that supports the descriptor and tensor-core path. Admit the target-specific accumulator load layout at runtime through the seeded Triton capability check.
- **Cost** — Shared-memory A/B rings carry the streamed operands; TMEM carries the live FP32 accumulators. Grouped traversal and epilogue slicing use the seed regimes. The write-back warp group holds only one epilogue slice in registers through conversion, releasing the FP32 slice after conversion. Check actual compiler resource usage against device limits and investigate any local-memory spill before freezing.
- **Depends on** — ⇐ D0.1.

#### D0.5 Async handoff and epilogue lifetime

- **Action** — Preserve independent producer, MMA, and write-back roles with per-slot ready/free handoffs for operands and accumulators and direct write-back to the destination. [VERIFY: correctness] [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]
- **Purpose** — Permit future operand stages to fill while the consumer drains the current tile and permit the epilogue to store a completed tile while MMA advances. Retire the final store before exit.
- **Trigger condition** — The descriptor-fed route in the wider aligned regime.
- **Cost** — One producer and one MMA issue warp alongside the write-back group. Ring slots and their barriers consume shared memory and TMEM according to the inventory. A slot’s reuse must be covered by the matching free event; phase errors can overwrite live values or hang. Starting stage counts and epilogue widths are in the Worked Example.
- **Depends on** — ⇐ D0.4.

**Intermediate consumption-path ledger and resource inventory**

- MMA output consumed again as a distinct MMA operand: **none**. The output tile is an in-place accumulation target and then an epilogue input. The split-K partials of the narrow route feed a CTA-local reduction. There is no inter-kernel intermediate ABI.
- Wider-route inventory [ESTIMATE, transcribed from the starting source and subject to GPU verification]:

| Live storage | Producer and consumer access families | Lifetime and cost |
|---|---|---|
| FP16 A and B shared rings | TMA bulk writes, MMA shared-descriptor reads | One matching A/B K segment per slot. Nominal bytes are `sizeof(FP16) × stages × (tile_M + tile_N) × tile_K`. Release only when that segment’s MMA no longer reads it. |
| FP32 TMEM tile ring | Tensor-core accumulator writes, TMEM reads at write-back | One full tile per accumulator slot. Output readiness refers to the completion of the entire current tile. Release the slot after its last slice is read. |
| FP16 shared epilogue slice | Register-to-shared stores, TMA bulk reads | One slice of `tile_M × epilogue_width` elements. Its outstanding TMA read must finish before overwrite. |
| Shared barrier state | Per-slot ready/free signals | An operand or accumulator wait addresses the current logical item; the corresponding reuse wait refers to the previous occupant of that slot. Initially free slots let the producer start filling ahead without waiting for prior work. |

### M0-gate — Architecture, correctness and mechanism

1. **Whole-machine smoke certificate.** Before submitting the gate row, obtain a passing GPU smoke on the delivery tree. Lower and complete launches at the real shapes for every dispatched variant, including the stride path in a targeted probe. Record the nonnumerical smoke as `PROBE PASS max_diff=n/a`.
2. **Whole-machine correctness** [VERIFY: correctness]. Run the unchanged card and require PASS for every official workload under §5. Check the stride route and non-divisible M tails in the applicable GPU correctness probes.
3. **Mechanism-verification line — launch decomposition** [VERIFY: correctness]. A GPU capture of the actual `run` calls must show exactly one compute launch per nonempty call and no auxiliary clear or reduction launch [ESTIMATE, one CTA owner combines all K contributions in D0.1]. Check the narrow and wide grids against the formulas in the Worked Example and check that every wide output tile is owned once. Use the compiler launch report for the actual footprint; the profiled seed on `wl0` is a local cross-check.
4. **Mechanism-verification line — handoff and resource topology** [VERIFY: correctness]. For the wide path, require a GPU probe of the delivered route with more logical tiles than resident CTAs and enough K segments to wrap the operand ring. The compiled launch must show descriptor bulk loads, tensor-core accumulation in TMEM, per-slot handoffs and descriptor write-back within one kernel, with zero missing or stale output tiles in a deterministic pattern check [ESTIMATE, D0.4–D0.5 ownership and reuse contract]. Retain the lowering report and GPU probe verdict. Capture `stall_barrier` for advisory attribution if a wide-route NCU reading is available. The board provides no matched stall baseline, so the ring-reuse probe supplies the acceptance evidence.

**Four-state ruling.** `PASS` records the measured job and the closed line. `N/A` removes a structurally inapplicable item discovered at runtime. `DEFERRED` requires measured same-envelope reference reachability, measured nonresponse to local levers with an explanation, and a named later gate with a falsifiable receiving mechanism. Correctness and structural completion are binary. M0 is the last scheduled gate and must resolve each applicable line with `PASS` or the §6 `INFEASIBLE` procedure. A whole-card correctness PASS with a missing mechanism result leaves M0 open. Record device timing against §0 separately from M0 architecture acceptance.

## 4. Known dead ends

| Finding | Evidence | Disposition |
|---|---|---|
| Iteration 0 exhausted before evaluation | `run.log` records the missing milestone and the empty student trajectory | This M0 supplies the missing phase order. There are no measured student optimization dead ends. |

## 5. Global correctness / performance gate

- Correctness uses the frozen SOL-ExecBench judge in `eval/leaderboard.py`. Every workload and judge round must pass with finite output, no all-zero result against a nonzero reference, and at least **0.99** of elements satisfying `abs(C − ref) ≤ 0.01 + 0.01 × abs(ref)` (configured card defaults). The gate uses the definition reference with the card’s own seeds and actual output dtype.
- Performance uses the complete card’s geometric mean device span in milliseconds and the §0 stop threshold. Record the full workload count, exact timing basis, device, clocks and job source. Use the same locked local GPU and window when pricing a later change against the supplied starting kernel. Use the full official B200 group for public-score comparisons.
- A wrong launch count or grid points to dispatch or workspace ownership. A missing wide lowering feature points to capability selection or resource placement. A wrong tile after ring wrap points to the slot phase, release point or epilogue tail. If available, use `stall_barrier` as an attribution signal alongside the handoff trace. Check local-memory reads and writes for evidence of spill and shorten the corresponding live range.

## 6. Rules

- Deliver dependencies in phase order, with free commit granularity inside M0 and a separate `M0-gate` row. During build, a sub-step is a compile and local GPU probe checkpoint recorded `NEUTRAL`. After green, each changed tree has one whole-machine eval. Keep the performance watermark outside measurement noise. For a bundled delivery, join the IDs with `+` and record shared resource budgets and knobs. A revert applies to the entire bundle. A gate accepted from `[CLOSES: M0-gate]` after green is still a separate row.
- Cover each newly mounted high-risk runtime mechanism with its own smoke before mounting the next. If the same bundle FAILs twice in a row, unbundle it and isolate the failing mechanism with a conservative substitute. Record the substitute with `[PLACEHOLDER: <decision id> → <intended form>]` and its restoration with `[RESTORED: <decision id>]`. Use single-mechanism retries for independent changes and a declared `part k of n` step package for gain-coupled restorations (at most four parts). Clear the placeholder ledger before submitting the gate.
- Read the frozen card, the supplied starting tree and `prior/`, and the permitted `hw_kb/triton/` entries. Respect the run’s `ref_source_paths` and `ref_source_urls` denylist and keep the harness and public entry-point contract frozen. No online code may be copied into the milestone, KB or a probe. Record sources and license permissions for any reuse. The local prior manifest lists the license as unknown and the delivered milestone uses its design decisions only. The harness rejects a delivery that changes its protected evaluator or contains disallowed copied code.
- Attach `[MEASURED]` with job or archive provenance to observations and `[ESTIMATE]` with the derivation to predictions. An `INFEASIBLE` ruling requires a metric-by-metric comparison with the reference and a reachability counter-proof. A metric reached by the reference in the same resource envelope provides no basis for infeasibility. Only meta’s `cause_class: INFEASIBLE` can stop the loop, and the driver requires `BLOCKED` with `floor_opt > target × 1.20`.

**Template §B — Tightness rules for performance metric lines**

Performance metric lines may appear in early milestones in a relaxed form as health checks, but **the comment must state what exactly is being caught and what is let through**; the tightened version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support** INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied across the board: **intermediate commits inside a companion group** (declared in the ledger) are expected to regress (let through, not refined; the performance account is settled at the group's end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within this step before freezing, rather than letting it through and freezing. **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough implementation" cannot be told apart from "the concept is useless at this shape", so no forced judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid / binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Card dimensions** (`eval/leaderboard/problem.json`): `N = 2048`, `K = 4096`. In card order the 29 M values are `6, 1, 34, 969, 16, 15, 15813, 11938, 64, 17, 952, 172, 16294, 12251, 63, 2, 93, 4, 289, 5, 25, 8, 492, 14915, 32, 12853, 11006, 8828, 128`. Use the real boundary shapes for smoke and the complete group for the gate.
- **Dispatch and launch parameters** [ESTIMATE, initial design values read from `prior/submission.py`]. Select the stride route first if any tensor is noncontiguous or lacks 16-byte pointer alignment. Apply the remaining rows to eligible aligned calls. The stage counts are starting values.

| Route | Tile `(M,N,K)` or output ownership | Warps | Operand stages / accumulator slots | Grid / epilogue |
|---|---|---|---|---|
| Stride route | `(32,64,64)` | 4 | 3 / compiler managed | One CTA per output tile, stride-aware store |
| `M = 1` | 4 columns, full K | 8 | — | `N/4` CTAs, FP32 K reduction |
| `M = 2` | 2 rows × 2 columns, full K | 4 | — | `N/2` CTAs, reuse B across the two rows |
| `3 ≤ M ≤ 16` | `(16,16,128)`, 8 K partitions | 4 | 3 / compiler managed | `N/16` CTAs, weights-first dot |
| `17 ≤ M ≤ 32` | `(32,16,128)`, 8 K partitions | 8 | 3 / compiler managed | `N/16` CTAs, activations-first dot |
| `33 ≤ M ≤ 192` | `(64,64,128)` | 4 write-back + 1 producer + 1 MMA | 5 / 1 | All logical CTAs, full-width epilogue |
| `193 ≤ M ≤ 512` | `(128,64,128)` | 4 + 1 + 1 | 4 / 2 | Persistent, full-width epilogue |
| `513 ≤ M ≤ 1024` | `(128,128,64)` | 4 + 1 + 1 | 6 / 2 | Persistent, full-width epilogue |
| `M > 1024` | `(128,256,64)` | 4 + 1 + 1 | 4 / 2 | Persistent, row groups of 8 tiles, epilogue width 32 |

- **Grid check** [ESTIMATE, from the table]: logical tiles are `ceil(M/tile_M) × (N/tile_N)`. Persistent grid size is `min(logical tiles, queried SM count)`. `wl12` has `1024` logical tiles, so its starting grids are `152` CTAs on GB300 and `148` on B200. Within a persistent launch, each CTA owns the logical tiles in its grid-stride sequence. The operand ring wraps within a single tile and throughout the multi-tile launch.
- **Observed seed cross-check** [MEASURED, job 1795756187]: `wl0` (`M = 6`) launched the narrow tensor-dot kernel with grid `(1,128,1)` and block `(128,1,1)` in the local NCU preflight. This is a GB300 seed footprint for one workload.
