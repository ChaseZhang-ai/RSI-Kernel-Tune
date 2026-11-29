# Ragged causal grouped-query attention prefill milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- `target_ms` is the configured stop threshold [ESTIMATE, `task/task.toml` and `student/governor_ledger.jsonl`]. Scope and reference values are in Worked Example.
- Judge the destination-passing entry against the frozen SOL-ExecBench card in `eval/leaderboard/problem.json`. The card supplies the input group, reference outputs, tolerances, and timed boundary. The device reading is the group geometric mean of cold-L2, single-call CUPTI kernel spans.
- Develop with portable Triton source on local GB300/SM103 and cross-check SM100. Official B200 evaluation uses the pinned target compiler profile. See `prior/HARDWARE.md` for the device, compiler and clock settings.

## 1. Problem contract (Math Spec)

- ABI — `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes the supplied BF16 `output` and FP32 `lse` destinations. Q, K and V are BF16. The int32 offset arrays give independent packed query and KV intervals for each request. The softmax scale is FP32.
- For a request with query length \(L_q\) and KV length \(L_k\), query position \(i\) can see in-request key positions \(j < i + 1 + L_k - L_q\). Query head \(h\) uses KV head \(\lfloor h/(H_q/H_{kv})\rfloor\).
- For visible keys, the logit is the query–key dot product multiplied by `sm_scale`. The output is the softmax-weighted sum of V, rounded to BF16. LSE is the natural log of the sum of the exponentials of the visible logits divided by \(\ln 2\). A request with no KV keeps zero output and negative-infinity LSE per the card definition.

## 2. Decision DAG + phase order

- M0 fixes the runnable, fused destination-passing foundation for the entire frozen group.
- Start at `D0.1` → `D0.2` → whole-machine smoke checkpoint → standalone `M0-gate`.

## 3. Decision details

### D0.1 Adopt the destination-passing algorithm contract

- Action: Start with the checked-in `kernel.py` seed and preserve its frozen `run` ABI, with each invocation writing both outputs through a single fused route selected by `D0.2`. Reuse the corresponding Apache-2.0 source in `prior/submission.py` when needed.
- Purpose: Cover all requests with one owner per output row and head, share K/V by head mapping, and keep the softmax state local to that owner.
- Trigger condition: First action on an empty trajectory. Verify the seed entry against §1, including independent segment boundaries, bottom-right causality and both destination writes.
- Cost: Tile-local working state for each output row and head. Cross-kernel intermediate ABI is absent. Use FP32 score accumulation, running softmax statistics and output accumulation, with BF16 operands for the matrix products and BF16 final output. The seed carries the scaled logits in base-two units through the epilogue.
- Depends on: none (M0 entry).
- [VERIFY: correctness] Frozen card verdict for both outputs across the full group.

### D0.2 Fix the portable CTA topology and dispatch

- Action: Use the seed's singleton, one-warp short, packed short and packed streamed Triton routes in the order given in Worked Example. Route the remaining workloads through the packed streamed route, including the large inputs. Use the normal `run` entry for every route.
- Purpose: Retain the seed's measured short-route decomposition and cover each ragged regime with the same portable architecture on SM103 and SM100.
- Trigger condition: `D0.1` has established the ABI. Use only the tensor shape metadata for host dispatch. Read segment bounds on device and restrict each CTA to a request and its assigned query head or KV head group.
- Cost: The singleton and one-warp short routes assign one query head per CTA, with one query row per CTA on the short route. The packed routes give a CTA the query-head group for one KV head, with Q and the output accumulator stationary while K/V are consumed in causal tile order. Use the seed's fully visible prefix and masked tail in the streamed route. Score, probability and output state are CTA-local. Compiler-managed dot operand staging and warp synchronization supply the tile-local exchange. There is no authored exchange buffer or register allocation.
- Depends on: ⇐ D0.1.
- [SYNC: none] The CTA computes its own tile with a uniform role. [GATHER: none] Ragged offsets supply each request's bounds and base addresses. Within a request the K/V feed is affine. [PHASE: none] There are no independently scheduled same-role consumer warpgroups.
- Intermediate consumption-path ledger [ESTIMATE, local seed source]. Packed short and streamed routes both have QK scores → normalized BF16 probabilities → PV, with query/head rows and key columns as the logical probability layout. The PV dot consumes that layout as its left operand. Physical fragment conversion and any shared staging belong to Triton lowering. There is no explicit RS commitment or user-managed shared buffer to endorse. The singleton and SIMT routes have no MMA-to-MMA intermediate.
- Issue and live-set budget [ESTIMATE, local seed source]. Keep the Q fragment and running FP32 row statistics and output accumulator through the stream. QK and score reduction precede the current tile's probability conversion and PV. Probability conversion ends the FP32 score tile's lifetime. The tile-local transients are one score/probability face and the operand tiles for those products, subject to compiler pipeline lookahead. There is no prescribed cross-role overlap. See Worked Example for the initial stage settings.
- [VERIFY: ncu-direct] Compare the representative route's CTA count and size with the preflight footprint in Worked Example. Use profiler launch metadata if automatic NCU collection is disabled.

### M0 Gate

- [ ] Smoke checkpoint. Before submitting `M0-gate`, obtain a passing whole-machine `PROBE_REQUEST` on the delivery tree. Exercise each enabled kernel through `run` at a real card shape for its route, synchronize after each launch, and record the covered cases. Launch-only success is `PROBE PASS max_diff=n/a`.
- [ ] [VERIFY: correctness] The standalone `M0-gate` row must report full-group card PASS for both outputs, including the frozen integrity checks. Record the device geomean and its ratio to the board baseline from the same card. M0 acceptance is based on correctness and architecture conformance.
- [ ] Mechanism-verification line [VERIFY: ncu-direct]. On the representative input, confirm the same single kernel launch, CTA size and CTA count as the local seed's short-route preflight in Worked Example [MEASURED, job 1795757073]. Allow zero difference in those counts. Read the launch trace in the gate job or in a same-tree GPU probe using CUDA kernel activity launch records when automatic NCU is disabled. The footprint checks that the one-warp row/head route was retained even if another route happens to pass the card. A miss falsifies the expected representative dispatch footprint. Check dispatch, grid and block dimensions before ruling.

Gate rulings

| State | Required record |
| --- | --- |
| PASS | One line per criterion with the measured result and job. M0 closes when its correctness and conformance lines pass and its smoke prerequisite is recorded. |
| DEFERRED | Requires measured reference reachability in the same resource envelope, measured non-response to local levers with a mechanism explanation, and a named later gate with a falsification test. M0 has no receiving gate. Correctness and structural completion are binding. |
| INFEASIBLE | Give a metric-by-metric reference comparison and the reachability counter-proof in §6. Any outstanding deferred line at the last structural gate must close or receive this ruling. |
| N/A | Remove a criterion only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- No evaluated student trajectory entries. The iteration-0 exit in `run.log` occurred before GPU evaluation.

## 5. Global correctness / performance gate

- Run the unmodified card on every workload. Both outputs must pass each workload's tolerances and integrity checks. The judge uses absolute tolerance `1e-2`, relative tolerance `1e-2`, and matched fraction at least `0.99` [MEASURED, frozen `eval/leaderboard.py` defaults]. It allows matched negative infinity where the workload permits it [MEASURED, frozen card].
- Require valid timing records across the group and report each workload and the device geomean. Compare that geomean with the measured board reference in Worked Example in the same window. A missing record calls for timing-path diagnosis. A board correctness failure calls for per-output comparison and a check of head mapping, causal bounds and write coverage.
- NCU guidance is advisory outside the measured short-route footprint. The architecture reference contains no NCU signature. The local seed preflight covers the representative input only.

## 6. Rules

- Delivery granularity is free inside M0 subject to the DAG. Keep the gate row separate from delivery rows. In the build phase, intermediate rows are NEUTRAL and use compile or local-probe self-checks. After first green, record one whole-machine reading per changed delivery and reuse the last valid reading for a same-tree notes-only row per the harness.
- Preserve the post-green latency watermark within measured noise. If a delivery combines decisions, join the IDs with `+` and record their shared resource and knob budget. Attribute the reading or revert to the bundle. An unchanged retry requires changed preconditions. Report only what the measurement can attribute.
- Mount any newly introduced launch-sensitive mechanism individually and smoke it. If the same bundle FAILs the whole-machine run twice [MEASURED by the failure ledger], unbundle it. The failure path may use a temporary conservative form with `[PLACEHOLDER: <decision> → <real form>]`. Log `[RESTORED: <decision>]` on restoration. Gate submission requires a cleared ledger.
- Use [MEASURED] with a named job or frozen source and [ESTIMATE] for unmeasured values or expectations. Freeze the ABI and topology at M0 closure. Initial compiler stage values are tunable only through a later declared decision.
- Read the workspace contract, frozen judge specification, licensed local prior, and permitted hardware KB. Follow the harness access rules for reference implementation, oracle, recon and teacher-only trees. Use public sources for mechanisms under the run rules. The milestone contains contracts and decisions. Kernel bodies stay in source, operator-agnostic interface how-tos in the KB, and online code is excluded from the milestone, KB and probes. The harness rejects access or delivery violations according to its role and integrity checks.
- To request an INFEASIBLE stop, compare each failed metric against the reference under the same resource envelope. A reference that meets the line in that envelope cannot establish infeasibility. The meta diagnosis is the stop channel and requires BLOCKED reachability with an optimistic floor above the policy threshold of `1.20 × target` [ESTIMATE, policy criterion].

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

- Frozen scope [MEASURED, `eval/leaderboard/problem.json`]. The card has 21 workloads, 32 query heads, 8 KV heads and head dimension 128. Four query heads share a KV head. The reference device geomean is `0.09606493986770405 ms` [MEASURED, `arch_baseline.json`, B200 board `T_b`, `cupti_kernel_span`]. The configured target is `0.0001624965 ms` [ESTIMATE, `task/task.toml`, device window].
- Seed dispatch and initial settings [ESTIMATE, `prior/submission.py` source settings, with streamed Triton used for the large-input regime]. Evaluate the routes in table order. Q and KV lengths in dispatch are packed totals. M counts packed query/head rows. N counts keys. Stage values are starting points.

| Route | Dispatch predicate | CTA geometry and starting settings | Real smoke workload |
| --- | --- | --- | --- |
| Singleton | One request and Q = KV = 1 | 32 CTAs, 1 warp per CTA | `wl1` |
| SIMT short | One request, Q ≤ 35, 0 < KV ≤ 8 | Q × 32 CTAs, 1 warp per CTA, key span rounded up to a power of two | `wl0` |
| Packed short | Q ≤ 128 and 0 < KV ≤ 128 | M = 16, N = max(16, next power of two of KV), 4 warps, 1 stage | `wl2` |
| Packed streamed | Remaining nonempty Q | M = 64, fully visible N = 64, masked N = 32, 4 warps, 2 stages | `wl16` and large ragged `wl4` |

- `wl0` has Q = KV = 7 and one request [MEASURED, frozen card]. Its seed call issues one SIMT short kernel with grid `(7, 32, 1)` (224 CTAs) and block `(32, 1, 1)` [MEASURED, job 1795757073, local SM103 preflight]. This is the source of the mechanism gate dimensions. The board reference supplies the timing baseline.
