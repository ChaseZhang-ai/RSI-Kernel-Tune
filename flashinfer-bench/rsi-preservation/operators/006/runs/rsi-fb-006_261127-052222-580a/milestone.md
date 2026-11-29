# rsi-fb-006 milestone

## 0. Problem statement and target

- Operator — dense FP16 GEMM against the transpose of a row-major weight matrix. The frozen workload group is listed in Worked Example.
- Correctness reference — the eager PyTorch definition in `eval/leaderboard/problem.json`, judged by `eval/leaderboard.py` through `eval/bench.py`.
- Scoring reference — SOL-ExecBench B200 `T_b`, geometric mean over the full frozen group. `arch_baseline.json` records **0.026853391085167714 ms** [MEASURED, frozen board timings] in the CUPTI device window. The eager golden serves the correctness judge. `window.toml` defines the matching input/output boundary.
- Hardware — [MEASURED, run hardware profile] development GB300 at CC 10.3 with 152 SMs and official B200 at CC 10.0 with 148 SMs. The lock is 1500 MHz graphics and 3996 MHz memory. [ESTIMATE, B200 peak specifications cited by the diagnosis and target profile] dense FP16 peak is 2.5 PFLOP/s and HBM bandwidth is 8 TB/s. Build portable Triton source for the queried device capability and SM count.
- Target basis — the exact stop threshold comes from `student/governor_ledger.jsonl`. [ESTIMATE, rounded from the frozen reference divided by the configured threshold] The equivalence ratio is approximately 3.19606 on the same device window.

target_ms: 0.0084020424
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and layout |
|---|---|---|
| A | M × K | FP16, row-major in the frozen card |
| B | N × K | FP16, row-major in the frozen card |
| C | M × N | FP16, row-major destination in the frozen card |

- Entry point — `run(A, B, C)`. The caller allocates C. The entry point writes the result into C and preserves both inputs.
- Math — `C[i,j] = sum over k of A[i,k] × B[j,k]`, rounded to the output type. The stored layout of B puts the reduction dimension along its columns.
- Portability — preserve the seed's stride-aware entry route for views with valid logical extents. Preserve the no-op on an empty M dimension.

## 2. Decision DAG + phase order

| Phase | Entry | Prerequisites | Closing row |
|---|---|---|---|
| M0 | D0.1 | Frozen card, seeded `kernel.py`, GPU probe runner and full-group evaluator | `M0-gate` after D0.1 |

M0 makes the existing destination-passing architecture runnable and measurable through the frozen card. The scoring reference has timing data and an empty NCU signature. `loop.toml` disables NCU collection for this run, so the gate uses a GPU launch trace and a numerical probe for architecture evidence. The shipped `gpu_entry.sh ncu` / `eval/ncu_run.py` path is available for advisory profiling where supported.

## 3. Decision details

### M0 — Runnable Triton foundation

#### D0.1 Qualify the seeded single-launch GEMM dispatch

- **Action** — Deliver the seeded extent- and layout-aware Triton dispatch through the frozen destination-passing entry point on the queried device. [VERIFY: correctness]
- **Purpose** — Establish a complete correctness and device-time reading for the whole workload group, with FP32 accumulation and a direct FP16 destination write on every route.
- **Trigger condition** — Select immediately when the delivery ledger has no D0.1 record. Smoke the checked-in `kernel.py` on the frozen inputs and record the route observed for each case. If smoke or cross-compilation exposes an API, layout, or launch failure, repair the affected route and re-smoke it before delivery. A confirmed unsupported target path requires a smoke-tested compatible route through the same entry point. A timing row missing in `prior/baseline-b200.json` identifies a case to exercise. Its cause must be reproduced before making a code change. Deliver D0.1 after the smoke and launch checks, then submit the closing row.
- **Cost** — Direct dispatch pays host-side branch selection. Local K partitions increase the CTA live set. The bulk path reserves shared operand slots and an output tile or slice, tensor-memory accumulators, and per-slot synchronization. Use compiler resource metadata to check the device envelope. Reduce avoidable address or conversion lifetimes before revisiting the topology.
- **Depends on** — None. Start from the frozen evaluation card and the seeded workspace entry point.

**Architecture contract**

| Route | Output ownership and precision | Supply, residency and handoff |
|---|---|---|
| Stride-aware | Each CTA owns an output tile and retains FP32 partial sums through the full reduction. | Compiler-managed tiled dot and affine addressing from tensor strides. |
| Very few rows | Each CTA owns an output-column group. FP32 scalar reduction finishes in the CTA. | Affine vector loads with cooperative reduction. |
| Few rows | Each CTA owns an output tile. K partials stay within the CTA and combine in FP32 ahead of the FP16 store. | Compiler-managed tensor-core dot and a CTA-local K reduction. |
| Bulk | Each CTA owns its assigned output tiles and uses FP32 tensor-memory accumulators. When a persistent launch is selected, the worker count is bounded by the queried SM count and the number of tiles. | Affine TMA operand supply, a staged shared operand ring, one MMA consumer role, and a separate write-back role with a shared output tile or slice. |

- Intermediate consumption-path ledger — none. No MMA result becomes an operand of another MMA. The partials and output handoffs stay CTA-local. No inter-kernel scratch ABI is introduced.
- [SYNC: mbarrier-pipeline] on the bulk route. Each supply stage feeds one K-tile consumption step. MMA waits for the ready slot for its current K tile, whose transfer the producer can issue ahead after acquiring a free slot. Slot reuse waits for that tile's MMA retirement. The epilogue waits for the complete accumulator of the output tile it is draining. Release the accumulator after its last read and the output staging slot after its store completes. Start with the seed's stage depths in Worked Example.
- [GATHER: none] because all inputs use affine addresses. [PHASE: none] because the bulk path has one same-role MMA consumer.
- [ESTIMATE, seed source and element-size accounting] In bulk, the supply role owns the A and B ring writes. The consumer reads both faces through MMA shared descriptors and owns the FP32 tensor-memory live set. While that tile's chain is in flight, later operand transfers can fill free slots and the store role can drain a completed tile where another accumulator slot exists. The store role holds at most one output tile or slice in registers for conversion and one same-size shared face for TMA write-back. The FP16 conversion ends the corresponding FP32 register view. Account for FP16 elements across the operand slots and output face, plus barrier storage and compiler padding. If compilation exceeds resource limits, first shorten address and conversion live ranges, then report which role or slot prevents the topology from fitting. These paths and lifetimes are transcribed from the seed and await GPU verification.

### M0 Gate

1. **Whole-machine smoke certificate** — Obtain an archived GPU `PROBE PASS max_diff=n/a` before submitting the gate row. Call the real `run` for each frozen workload shape and exercise the stride-aware route with a valid view at a card shape. Synchronize after each launch. Report the shape, device and compiler profile with failures, if any. Cross-check SM100 lowering or a genuine compatible route for the affected path. Record compilation and launch results separately.
2. **Correctness** [VERIFY: correctness] — the full frozen evaluator passes every workload under §5 and writes the preallocated C.
3. **Mechanism-verification line** [VERIFY: correctness] — a GPU activity probe of the warmed entry shows exactly one compute-kernel activity per nonempty call and zero separate scratch-reduction or copy activities, including a stride-aware call [ESTIMATE, count derived from one owning CTA per output tile and a CTA-local epilogue]. Isolate each call from setup, warmup and synchronization work in the trace. This checks that the whole reduction and write-back fit in the selected route.
4. **Bulk pipeline verification** [VERIFY: correctness] — with no measured reference `stall_barrier` band, use a GPU probe with distinct operand data across K tiles and across output tiles on a bulk workload that wraps the operand ring and reuses the accumulator in a persistent worker. The probe must synchronize and agree with the golden at the frozen tolerance on the affected output tiles [ESTIMATE, slot ownership and generation invariants above]. Record `stall_barrier` as advisory if a profile becomes available.
5. **Timing evidence** — record the full-group device-window reading and its basis with the job. Apply the timing coverage criteria in §5. The M0 acceptance criteria are smoke, correctness and the mechanism checks. The governor evaluates the §0 stop threshold.

**Four-state ruling**

- PASS — use one line per passing check, `PASS: <check> [MEASURED, job N] <reading>`. A missed mechanism line blocks closure even if the device-time reading meets the stop threshold.
- N/A — remove a line only if the job exposes a structural inapplicability that was unknown at authoring time.
- DEFERRED — requires a measured reference pass in the same resource envelope, measured nonresponse to the local levers with a mechanism explanation, and a named later receiving gate with a falsification check. Correctness and topology conformance are required at M0. M0 is currently the last gate and issues a final ruling for every applicable line.
- INFEASIBLE — give the metric-by-metric evidence in §6 after measured attempts establish the limit.

## 4. Known dead ends

No evaluated student decisions. The diagnosed iteration-zero stall occurred when this milestone was absent. Archived prior timing gaps are provenance for coverage checks.

## 5. Global correctness / performance gate

| Signal | Requirement and diagnosis |
|---|---|
| Numerical correctness | Use the frozen SOL-ExecBench judge for every workload. The card's configured element-match rule comes from `eval/leaderboard.py` and workload configuration. Accumulate in FP32 and check A/B indexing, destination strides, and tail coverage if the judge fails. |
| Timing validity | Report `performance.workloads`, full-group `device_median_ms`, and `device_window_basis`. Missing activity leaves timing coverage incomplete. Investigate capture and launch completion using the affected workload, separate from numerical correctness. Compare full-group device geometric means on the CUPTI window to the frozen `T_b` in §0. |
| Resource and pipeline diagnosis | Treat register count, shared-memory allocation, local spills, and stall shares as advisory. If wavefront or bank-conflict data is collected, excess conflicts point to the access layout or swizzle. Excess wavefronts with clean conflicts point to scalar access or repeated staging. A bulk launch hang points to the ready/free handoff and stage lifetime. |
| Official transfer | Use runtime capability and SM counts, and emit source that compiles at runtime. The local SM103 smoke and a stock Triton SM100 cross-compile qualify those paths only. The B200 profile's pinned fbtriton build and full frozen workload run establish official compatibility, coverage and score. |

## 6. Rules

- Delivery granularity — sub-steps can share a delivery. Build sub-steps use compile and local GPU probe checks. The closing gate is a separate ledger row. After green, the harness may reuse a reading for the same tree.
- Evidence — record a measurement with each evaluated delivery and give its source. Build-phase NEUTRAL rows carry compile/probe evidence, and the closing gate settles whole-machine correctness. Mark measurements with [MEASURED] plus their source and assumptions with [ESTIMATE] plus their basis.
- Regression and bundle ledger — revert a clear post-green regression beyond noise outside a declared companion group. For multi-decision deliveries, join IDs with `+`, record the shared resource budgets and knobs, and attribute a revert to the bundle. Retry after unbundling or after a recorded precondition changes.
- Build failures — smoke each newly introduced high-risk mechanism individually. If a bundle FAILs twice in a row, unbundle it before retrying. Mark any temporary downgrade with `[PLACEHOLDER: <decision> → <real form>]` and its replacement with `[RESTORED: <decision>]`. Resolve open placeholders before closing the gate.
- Freeze — preserve the M0 signature and topology. Tuning requires a named downstream decision. Stage counts in Worked Example are initial settings.
- Sources — read workspace `kernel.py`, `prior/`, the frozen card and evaluator, the active milestone, the allowed Triton KB and installed DSL sources. The alternate branches, reference/oracle source paths declared by the run and private teacher trees are forbidden. Follow the run's network policy. Code copying requires a documented compatible license. `prior/SOURCES.json` records the seed copy's license as unknown, so work from the existing `kernel.py`. Harness policy and diff checks reject prohibited reads or copying, kernel bodies in the milestone, and changes to the frozen card or judge.
- INFEASIBLE — compare each failed metric with the measured reference and identify the hardware constraint and evidence from tested alternatives. A reference pass within the same resource envelope rules out this disposition. Send the evidence to meta. The driver stops only on an accepted `cause_class: INFEASIBLE` diagnosis.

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

**Frozen shape table** — [MEASURED, frozen card dimensions in `eval/leaderboard/problem.json`] N = 2048 and K = 4096 throughout. Per-workload M follows.

| Workload | M | Workload | M | Workload | M |
|---|---:|---|---:|---|---:|
| wl0 | 6 | wl10 | 952 | wl20 | 25 |
| wl1 | 1 | wl11 | 172 | wl21 | 8 |
| wl2 | 34 | wl12 | 16294 | wl22 | 492 |
| wl3 | 969 | wl13 | 12251 | wl23 | 14915 |
| wl4 | 16 | wl14 | 63 | wl24 | 32 |
| wl5 | 15 | wl15 | 2 | wl25 | 12853 |
| wl6 | 15813 | wl16 | 93 | wl26 | 11006 |
| wl7 | 11938 | wl17 | 4 | wl27 | 8828 |
| wl8 | 64 | wl18 | 289 | wl28 | 128 |
| wl9 | 17 | wl19 | 5 | | |

**Seed launch choices** — [ESTIMATE, source-derived starting configuration in workspace `kernel.py`, pending GPU qualification]. TMA role configuration is four epilogue warps plus one supply warp and one MMA warp. Physical warp count and register allocation are compiler outputs.

| Seed dispatch | Tile or output columns | Initial staging / schedule |
|---|---|---|
| Strided or underaligned view | 32 × 64 × 64 | 4 warps, 3 stages |
| M = 1 | 4 output columns | 8 warps |
| M = 2 | 2 output columns | 4 warps |
| 3 ≤ M ≤ 16 | 16 × 16 × 128 | 8 CTA-local K partitions, 4 warps, 3 stages, weight-first MMA orientation |
| 17 ≤ M ≤ 32 | 32 × 16 × 128 | 8 CTA-local K partitions, 8 warps, 3 stages, activation-first MMA orientation |
| 33 ≤ M ≤ 192 | 64 × 64 × 128 | 5 operand stages, 1 accumulator slot, one CTA per tile |
| 193 ≤ M ≤ 512 | 128 × 64 × 128 | 4 operand stages, 2 accumulator slots, persistent |
| 513 ≤ M ≤ 1024 | 128 × 128 × 64 | 6 operand stages, 2 accumulator slots, persistent |
| M > 1024 | 128 × 256 × 64 | 4 operand stages, 2 accumulator slots, persistent, row group of 8 tiles and output slices of 32 columns |

- [ESTIMATE, seed resource arithmetic] The large route has 192 KiB of operand payload (four stages × 384 rows × 64 FP16 elements) and 8 KiB of shared output payload per CTA before barriers and padding. The two accumulator tiles total 256 KiB of logical FP32 payload. Check the compiler's actual tensor-memory layout and allocation on each target.
- [ESTIMATE, launch arithmetic] `wl12` has 1024 output tiles and 64 K steps per tile with the seed configuration. The persistent grid has multiple tiles per worker at either reported SM count, so this shape exercises both operand and accumulator slot reuse.
- [MEASURED, prior B200 archive] The standalone and collection reports timed 26/29 and 28/29 workloads respectively. Include standalone gaps `wl16`, `wl22`, `wl23` and the collection gap `wl2` in the smoke and full-card evidence.
- Compiler profiles recorded in `prior/HARDWARE.md` — [MEASURED, local stack probe] PyTorch 2.10.0 and stock Triton 3.6.0 locally. The pinned B200 profile specifies PyTorch 2.9.0 and fbtriton 3.7.1.
