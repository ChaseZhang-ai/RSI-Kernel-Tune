# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- Scope is the full workload group in `eval/leaderboard/problem.json`. The card measures the geometric mean of one-call CUPTI kernel spans and judges the destination tensors against its eager definition. The stop target is the configured value in the run's `task.toml`. M0 is an architecture and correctness gate.
- Official timing anchor [MEASURED, `arch_baseline.json`] is the B200 SOL-ExecBench baseline, 0.09606493986770405 ms for the same workload group. The archive contains timing. Use the local D0.1 hardware readings in Worked Example for topology conformance. Official full-group B200 SOL governs campaign comparisons.
- [MEASURED, `prior/B200_CAMPAIGN.json`] The public B200 leader is 0.95986 SOL. The campaign has no confirmed full-coverage B200 SOL.
- [ESTIMATE, limits from `prior/HARDWARE.md`] Target NVIDIA B200 SM100 and use GB300 SM103 for local hardware evidence. Bound local scheduling resources by the smaller of the queried SM count and `FK_TARGET_SMS` when set. Account for register, warp, thread, CTA, shared-memory and TMEM allocation granularity and all concurrent allocations. Apply the target ceilings in Worked Example.

## 1. Problem contract (Math Spec)

- The destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes token-major BF16 attention output and FP32 base-two log-sum-exp. Q, K and V are token-major BF16. The I32 offset vectors partition Q and KV into corresponding sequences. Each Q head maps to its contiguous KV head group.
- For query position i within a request with lengths Qn and Kn, visible keys satisfy 0 ≤ j < Kn and j < i + 1 + Kn − Qn. Scale the Q–K inner products by `sm_scale`. The attention output is the softmax-weighted sum of the visible V vectors. LSE is the base-two logarithm of the sum of the natural exponentials of the scaled scores.
- Use the card's empty-request and fully masked-row semantics. Empty KV leaves zero output and negative-infinity LSE. With nonempty KV and a fully masked query, the definition produces NaN output and negative-infinity LSE. The official workload judge applies its own nonfinite checks.

## 2. Decision DAG + phase order

- M0 → D0.1 → D0.2 → M0-gate. D0.1 delivers the runnable dispatch. D0.2 certifies that dispatch on matched hardware workloads as the final M0 decision.

## 3. Decision details

### M0 — Resource topology and first runnable version

#### D0.1 Deliver the fused destination-passing routes

- **Action** — Use the singleton and tiny direct routes, the packed short tensor route, and the packed streaming ragged route under the card ABI. A CTA owns both output writes for its assigned query/head rows.
- **Purpose** — Share KV within a Q-head group where packing amortizes the work, provide a direct path for minimal work, and keep streaming state local to its CTA.
- **Trigger condition** — Dispatch from the input sizes and request count. Use the offsets for contiguous span ownership and position-dependent masking inside the selected route. See Worked Example for the current dispatch regimes.
- **Cost** — Direct reduction spends lanes per query/head. Packing costs local operand layout exchange. Streaming additionally holds a Q tile, K/V supply buffers and online statistics across the causal prefix and boundary.
- **Depends on** — Card ABI and B200 resource envelope.
- **Verification** — [VERIFY: correctness] Both destinations and the causal ownership contract. [SYNC: none] [GATHER: none] [PHASE: none] The routes use CTA-local cooperation, contiguous KV spans after request lookup, and no inter-CTA producer/consumer handoff.

#### D0.2 Certify D0.1 topology by dispatch route

- **Action** — Use workload-scoped NCU and compiled resource evidence for every distinct card dispatch specialization, using the D0.1 checkpoint signatures in Worked Example.
- **Purpose** — Establish launch ownership, shared resource paths and execution-pipe activity before freezing M0. The default tiny-route profile and official timing leave the other routes unverified.
- **Trigger condition** — Before M0-gate, scope the existing card profiler to the matched workload for each signature. Match the workload, input generation, GPU class, clocks and profiler window to the evidence row. Include all prior B200 failures in the current tree's smoke coverage. Profile each unrepresented lowering before claiming its conformance.
- **Cost** — Scoped profiler replays and compiled metadata checks. Direct routes require negligible shared state. The tensor routes pay for local operand exchange and, on the streaming route, phased K/V supply and tensor-memory residency. Use the measured footprints for the B200 occupancy bill.
- **Depends on** — ⇐ D0.1.

| Route | Ownership, live ranges and paths | Evidence and falsification |
|---|---|---|
| Singleton and tiny SIMT | One CTA owns one query/head result. The singleton forwards V with a score-derived LSE. Tiny SIMT reduces the visible keys in FP32. Query and reduction state stay lane-local or warp-local. | [VERIFY: ncu-direct] Match the direct launch geometry and zero shared allocation and tensor activity. An unexpected launch or positive shared or tensor footprint falsifies the direct contract. |
| Packed short tensor | One CTA owns a packed query tile within a KV head group. It consumes a bounded causal K/V tile. Score and output accumulators use FP32. The score fragment yields to the BF16 probability fragment before the value MMA consumes it. The CTA owns operand and probability exchange scratch through its last consumer. | [VERIFY: ncu-direct] Match the geometry and resource row and require tensor activity. Record the compiled exchange write/read families for Q, V and probabilities with the metadata. A different exchange path or extra persistent face falsifies the resource ledger. |
| Packed streaming ragged | One CTA owns a packed query tile within one request and holds Q and FP32 online row/output state across the full-prefix and masked-boundary segments. Staged K/V stays live through its consuming MMA. Score readback follows score completion and BF16 publication ends the FP32 score fragment lifetime. Finish outstanding value work before recycling shared or tensor-memory storage and writing the final destinations. | [VERIFY: ncu-direct] Match each streaming regime's geometry, resource row and tensor activity. Verify the compiled Q/K/V feed, probability publication, completion dependencies and TMEM allocation. An early reuse, additional live face or out-of-envelope allocation fails the ledger. |

| CTA-owned storage or intermediate | Writer → reader and live range [MEASURED, D0.1 SM103 compiler IR and PTX] |
|---|---|
| Short Q and V layout faces | [SOURCE: smem] Vector shared stores → matrix loads. Q ends at the score MMA and V at the value MMA. K goes from the global load to the score MMA register fragment. |
| Short score-to-probability face | [SOURCE: smem] Matrix store → matrix load. The probability tile changes lane ownership between the FP32 score and the BF16 operand of the value MMA. It occupies the exchange through that operand's load. |
| Streaming resident Q and K/V staging | [SOURCE: smem] Q uses vector shared stores and persists across both segments. In the pipelined regime K/V uses asynchronous global-to-shared copies, and in the single-stage regime K/V uses loads followed by shared stores. TCGEN05 reads the operands through shared descriptors. Shared K/V and completion words live through the corresponding consumer. |
| Streaming score, probability and output faces | Score TMEM → register row update and BF16 conversion → probability TMEM → TCGEN05 value MMA. The output accumulator occupies TMEM across both segments. The score fragment dies at conversion and the probability slot is held through value completion. |

- [MEASURED, D0.1 SM103 compiler IR and PTX] In the pipelined streaming regime, start with the current K tile, then issue the current V supply and score MMA ahead of next K supply. Next K supply precedes the current score completion wait. In steady state, the next score and supply can run ahead of the value completion wait. Wait for value completion before reusing its probability slot. Drain the prefix before using the boundary staging. In the single-stage regime, wait for each score before conversion and each value update before reuse. Both regimes wait before draining into the epilogue.
- [ESTIMATE, checkpoint dataflow] The non-accumulator live set is one score-to-probability conversion with row statistics and current address/mask state. The pipelined regime also accounts for lookahead supply addresses and its shared stages. Record the actual aliasing and scratch paths in the probe; use the matched wavefront backstop for compiler layout scratch whose individual access family remains unresolved. A missing ownership or resource reading leaves that specialization open.
- If a compiled resource check disagrees, rerun the matched scope and identify the allocation or live range at fault. The safe bounds and the probe result govern acceptance. Any alternative lowering remains an [ESTIMATE] candidate for a later priced decision.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — On the gate tree, lower and synchronize each real card specialization, including the previously failed official workloads listed in Worked Example. Check SM100 target compilation and resource metadata for the supported launch signatures.
2. **Correctness** [VERIFY: correctness] — Pass the unscoped card's full-group correctness and integrity checks for both destinations.
3. **Architecture conformance** [VERIFY: ncu-direct] — For every Worked Example signature, require the recorded CTA block/grid, one operator kernel launch per call and zero spill sectors in both directions. Use the measured shared allocation as the route cap at the M0 starting configuration. Apply the B200 limits to the compiled register, shared-memory and TMEM footprint. Attach the scoped readings and compiled bounds to the gate record.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — Match zero tensor activity for the direct routes and positive tensor activity for each tensor route on its own scoped workload, as recorded in Worked Example. For shared layout scratch whose access family is unresolved, enforce a shared LSU wavefront ceiling of 1.5× the matched per-launch reading [ESTIMATE, template A.3.2 fallback], to catch excess exchange volume while allowing variation within the measured path. A missing or contradictory row leaves M0 open even when the full-group timing and correctness are green.

Submit M0-gate as a separate row with the unscoped device reading for the driver.

## 4. Known dead ends

| Attempt | Evidence and next discriminating observation |
|---|---|
| Previous official B200 submission | [MEASURED, `prior/B200_CAMPAIGN.json`, submission 107163] The grader timed 18 of 21 workloads and reported runtime errors with empty details for the other three. The local matched smoke and card judge test the affected routes. Coverage on B200 requires evaluation of the exact candidate source. |

## 5. Global correctness / performance gate

- Use the card's unscoped judge and the device window in §0. The card checks shape, dtype, nonfinite values and both destinations independently. Use its frozen tolerances in Worked Example.
- Diagnose a rise in shared bank conflicts through the swizzle or layout in the same access family. If wavefronts rise while bank conflicts stay clean, check scalarized exchange, repeated landing or redundant staging. If a tensor route loses tensor activity, check route selection, the operand path and the issue/completion dependencies on that workload.

## 6. Rules

- Deliver only declared decisions with a separate gate row. Before green, compile and probe each sub-step. Smoke-test each newly mounted high-risk runtime mechanism before mounting the next. If the same bundle fails twice in a row, unbundle, diagnose its members and record any temporary form in the placeholder ledger. Clear that ledger before closure.
- Measure after green and attribute evidence to its decision and tree. Label hardware readings [MEASURED] with provenance and derived expectations [ESTIMATE] with their basis. Freeze the signature and resource topology at M0 closure. Subsequent declared levers carry their own gate and resource accounting.
- PASS requires a measured evidence line. N/A removes a structurally inapplicable line. DEFERRED requires measured reachability in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate and falsification test. At the last structural gate, settle every deferral as PASS or INFEASIBLE. INFEASIBLE requires a metric-by-metric reachability argument. A reference that meets the line in the same resource envelope rules out INFEASIBLE. Correctness and structural completion are rigid.
- Use the card, licensed prior material and certified hardware KB entries. Keep original optimized source sealed. Keep implementation bodies and hardware-interface code out of milestone decisions and preserve the card's integrity checks.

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

- [MEASURED, card specification] The group is wl0–wl20 with 32 Q heads, 8 KV heads and head dimension 128. Each output must meet the card's 0.99 matched ratio and elementwise tolerance `0.01 + 0.01 × abs(reference)`, with its nonfinite rules.
- [MEASURED, D0.1 checkpoint launch parameters] Singleton is (batch, Q, KV) = (1, 1, 1). Tiny SIMT uses batch 1, at most 35 Q tokens and 1–8 KV tokens. The remaining short route uses at most 128 Q and 128 positive KV tokens, with 16 packed rows and 4 heads per KV group. The card's single-request 32- and 64-key padded tiles pack 2 query tokens and use 2 warps. The 128-key tile packs up to 4 query tokens and uses 4 warps. Starting stage count is 1. Streaming uses 64 packed rows and 4 warps, with 64/32 prefix/boundary key widths and 2 starting stages below mean KV length 256, and 128/64 widths with 1 starting stage at or above that mean.
- [ESTIMATE, B200 hardware limits] The target has 148 SMs. Per CTA, enforce 48 KiB default or 227 KiB opt-in shared memory, 1,024 threads, and 255 registers per thread. Per SM, enforce 228 KiB shared memory, 65,536 registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns. Respect allocator granularity and the portable limit of 8 CTAs per cluster. Apply the 180,000,000,000-byte HBM budget to the harness and native allocations together.
- [MEASURED, submission 107163 and card UUID mapping] The latest official failures are wl9 and wl10 on the short tensor route and wl19 on the streaming ragged route. Job 1795802837 reported zero local memcheck errors for those three workloads on the seed. Job 1795803559 reported full local group correctness for the D0.1 checkpoint.

- [MEASURED, job 1795804117 and 2026-11-27 18:32 UTC scoped replay] These launch signatures are from the D0.1 tree `76616af17c09b2d1912d3d21ab8e23e39cc98a41`, on GB300 GPU 0 at 1500/3996 MHz. Use `FK_LB_WORKLOAD_SCOPE` with the card's `eval/ncu_run.py` profiler window and request the shared LSU load and store wavefront counters for the exchange backstop. Each row shows one operator kernel for each of eight observed calls, with zero local load and store sectors. Wavefronts are the per-launch mean of the sum of loads and stores. Raw scoped NCU logs are in `/tmp/rsi-m0-routes.wzqbpX/` on the profile host.

| Workload | Route or specialization | (batch, Q, KV) | CTA threads / grid | Shared bytes / CTA | Tensor active % | Shared LSU wavefronts / launch | Provenance |
|---|---|---:|---|---:|---:|---:|---|
| wl0 | Tiny SIMT | (1, 7, 7) | 32 / 7 × 32 | 0 | 0 | — | [MEASURED, job 1795804117] |
| wl1 | Singleton | (1, 1, 1) | 32 / 32 × 1 | 0 | 0 | 0 | [MEASURED, scoped replay] |
| wl10 | Short, 32-key padded | (1, 18, 18) | 64 / 9 × 8 | 12,288 | 0.60 | 31,968 | [MEASURED, scoped replay] |
| wl9 | Short, 64-key padded | (1, 35, 35) | 64 / 18 × 8 | 20,480 | 2.18 | 104,256 | [MEASURED, scoped replay] |
| wl17 | Short, 128-key padded, single request | (1, 71, 71) | 128 / 18 × 8 | 36,864 | 4.23 | 208,512 | [MEASURED, scoped replay] |
| wl3 | Short, 128-key padded, batched | (2, 81, 81) | 128 / 21 × 8 | 36,864 | 3.95 | 243,264 | [MEASURED, scoped replay] |
| wl20 | Short, 128-key padded, batched | (5, 92, 92) | 128 / 26 × 8 | 36,864 | 4.75 | 289,600 | [MEASURED, scoped replay] |
| wl16 | Streaming, shorter mean KV | (15, 982, 982) | 128 / 600 × 1 | 81,952 | 7.94 | 241,308.75 | [MEASURED, scoped replay] |
| wl4 | Streaming, longer mean KV | (25, 13,557, 13,557) | 128 / 6,960 × 1 | 81,928 | 30.07 | 29,516,019.50 | [MEASURED, scoped replay] |
| wl5 | Streaming, longer mean KV | (36, 12,845, 12,845) | 128 / 6,688 × 1 | 81,928 | 29.89 | 28,930,988.00 | [MEASURED, scoped replay] |
| wl19 | Streaming, longer mean KV | (10, 12,571, 12,571) | 128 / 6,360 × 1 | 81,928 | 30.81 | 28,664,785.75 | [MEASURED, scoped replay] |

- [MEASURED, D0.1 SM103 metadata and SM100 compile-only replay] All eleven table cases compiled for SM100 with the same CTA geometry and shared sizes shown above. Direct and short specializations use zero TMEM columns. Both streaming regimes use 256 columns per CTA on SM100 and SM103. The SM100 compile-only log is `sm100.log` in the scoped evidence directory. [ESTIMATE, B200 limits and observed allocations] Streaming requires shared-memory opt-in. Two CTAs at the larger allocation use 163,904 shared bytes and 512 TMEM columns before allocation rounding. Confirm the effective residency against the gate tree's SM100 register and shared-memory allocation granularity.
