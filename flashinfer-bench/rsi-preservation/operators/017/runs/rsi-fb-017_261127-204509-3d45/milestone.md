# Ragged causal grouped-query attention milestone

## 0. Problem statement and target

target_ms: 0.0001624965
target_window: device

- The frozen workload group is in `eval/leaderboard/problem.json`. The reference for correctness is the card's eager definition. The unscoped card runner checks both destinations and times the full-group geometric mean of the CUPTI kernel span.
- [MEASURED, `arch_baseline.json`] The official timing reference is the B200 SOL-ExecBench scoring baseline, 0.09606493986770405 ms in that device window. The threshold above comes from the card's task configuration. The separate architecture reference is the locally green D0.1 checkpoint identified in Worked Example. Use it for matched topology predicates.
- Target NVIDIA B200 SM100. Use local GB300 SM103 for launch, correctness and profiler evidence. Apply the B200 resource envelope in `prior/HARDWARE.md` to both targets, with per-SM sizing capped by `FK_TARGET_SMS` when set.

## 1. Problem contract (Math Spec)

- The destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes token-major BF16 attention output and FP32 base-two log-sum-exp. Q, K and V are token-major BF16. The INT32 offset arrays delimit the corresponding request spans.
- With request lengths `Lq` and `Lkv`, query position `i` attends to keys `j` in that request satisfying `0 ≤ j < Lkv` and `j < i + 1 + Lkv - Lq`. Each query head uses the corresponding contiguous KV head group. The logits are Q–K inner products times `sm_scale`.
- Write the softmax-weighted V sum and the base-two log of the sum of the natural exponentials of the logits. Use the card definition and checker for empty and fully masked rows.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — seeded dispatch and topology | D0.1 → D0.2 | `M0-gate` |

D0.1 is the recorded KEEP checkpoint. D0.2 appends the topology certification to that checkpoint.

## 3. Decision details

### M0 — Seeded dispatch and topology

#### D0.1 Deliver the singleton CTA split [VERIFY: correctness]

- **Action** — Carry forward the locally green single-launch singleton dispatch, with separate CTA groups for the value copy and the FP32 LSE reduction.
- **Purpose** — Isolate the singleton output paths while preserving the destination-passing contract and the seed's other dispatch routes.
- **Trigger condition** — The singleton shape selects the affected branch in Worked Example.
- **Cost** — [MEASURED, scoped NCU in Worked Example] The split adds CTAs within the same launch. Both groups use warp-local state and write disjoint destinations.
- **Depends on** — Seed entry point and frozen workload definitions.

[SYNC: none] [GATHER: none] [PHASE: none] apply to the singleton. Both CTA groups have affine addressing and independent output ownership.

#### D0.2 Certify the D0.1 resource topology on matched workloads [VERIFY: ncu-direct]

- **Action** — Deliver a workload-scoped conformance record for the D0.1 launch, storage and issue topology against the identified architecture reference in Worked Example.
- **Purpose** — Freeze the observed footprint of each dispatch route at M0. A group-default profile can cover the tiny SIMT route while missing the changed singleton and every tensor specialization.
- **Trigger condition** — D0.1 has a full local correctness KEEP and its M0 audit lacks a matching topology reading for each dispatch route. Before the M0 gate, match the card workload identity, input generation, device class, locked clocks and profiler window for each reference row.
- **Cost** — [ESTIMATE] Scoped profile replays and a compiled resource audit. The direct routes use lane- and warp-local state. The short tensor route uses CTA-local exchange. Streaming additionally keeps Q resident, stages K/V and holds a CTA-owned TMEM allocation. Charge their compiled footprints against concurrent B200 residency.
- **Depends on** — ⇐ D0.1.

[SYNC: none] [GATHER: none] [PHASE: none] apply to these routes. Tensor cooperation is CTA-local without separate producer and consumer roles. Streaming completion waits order copies and MMA within that CTA. Request lookup selects contiguous Q/K/V spans, after which each operand tile uses affine addresses within its span. There is no staggered same-role consumer phase.

| Route | Ownership and resource paths [MEASURED, matched compiler artifacts in Worked Example] |
|---|---|
| Singleton | Within one launch, one CTA group writes the BF16 value copy and the other writes the FP32 score-derived LSE. Each CTA owns one head and one destination. The LSE branch uses a warp reduction. Neither branch has a shared or tensor-memory exchange. |
| Tiny SIMT | One CTA owns one query/head result, computes the visible-key reductions in FP32 and writes both destinations. Loads, masked weights and output reduction use lane registers and warp exchange. |
| Packed short tensor | One CTA owns a packed query tile within a KV head group. The score and value products use warp-level BF16 MMA with FP32 accumulation. Each CTA owns the shared operands and the score-to-weight exchange. The score and weight faces have query-row by key-column orientation. Conversion redistributes the MMA accumulator's key columns into the reduction dimension consumed by the value MMA. |
| Packed streaming ragged | One CTA owns a packed query tile within a request and KV head group. The Q face persists across both the fully visible prefix and the masked boundary. FP32 row maximum and denominator persist in registers. The FP32 output accumulator persists in TMEM across both segments. K and V staging, score readback and BF16 weight publication are CTA-local. |

| CTA-owned exchange | Write family → read family [MEASURED, matched SM103 cubins and compiler IR in Worked Example] | Lifetime and ownership |
|---|---|---|
| Short Q and V | Vector shared store → matrix load. Q reload is non-transposing and V reload is transposing. | [SOURCE: smem] Q lives through score operand reads. V is staged before score and stays available through the value reads. Short K is loaded into the score B fragments directly. |
| Short weights | Matrix shared store → non-transposing matrix load. | [SOURCE: smem] The converted BF16 tile uses the released Q storage through the last value A reload. |
| Short row statistics and output | Scalar shared store → scalar shared load for cross-warp statistics. Matrix shared store → vector shared load for packed output. | Row partials and broadcasts use reused exchange storage. Packed output occupies its exchange until the global-store layout consumes it. |
| Streaming Q and K/V | Vector shared store → shared-descriptor MMA for resident Q and single-stage K/V. In the pipelined regime, asynchronous global-to-shared K/V copy → shared-descriptor MMA. | [SOURCE: smem] Q persists across both segments. K/V slots live through their consuming MMA and are reused after completion. Completion words in shared memory live through their corresponding wait. |
| Streaming score, weights and output state | Tensor score MMA → TMEM readback. Packed BF16 TMEM store → value MMA operand read. Value MMA and FP32 rescale stores → TMEM reads for rescale and final output. | Score TMEM serves the current score readback. The BF16 weight slot remains valid until its value MMA completes. The output accumulator stays allocated across both segments. |

| Segment | Issue order and live state [MEASURED, matched compiler artifacts in Worked Example] |
|---|---|
| Direct reductions | The singleton's score branch holds Q/K fragments and the warp reduction state. Its value branch holds V and its output address. The tiny SIMT route retires the visible-key score fragments into row statistics and weights, then consumes V and writes the destinations. |
| Short staging and score | Stage Q and V, assemble K in the score operand layout and interleave later Q fragment reloads with score MMA issue. Keep unconsumed Q/K fragments, the FP32 score accumulator and tile address/mask state live. |
| Short softmax and weight publication | Scale and mask the score, compute row statistics and pack the BF16 value operand. The last statistics or conversion use ends the score-derived FP32 weight live range. Live state is the reducing score/weight tile, BF16 packs, row statistics and reduction temporaries. |
| Short value and drain | Interleave weight/V reloads with value MMA issue. Normalize completed output slices and retire their FP32 live ranges at BF16 pack. Live state is the remaining operand fragments, pending output accumulators and the row/address state for normalization and stores. |
| Streaming staged supply and score | The pipelined regime supplies current K, then issues current V supply and score MMA before next K supply. Next K supply precedes the current score-completion wait. In steady state the next score/supply can run ahead of the previous value-completion wait. The single-stage regime stages current K/V and waits for score before score readback. Live state is the resident Q and row state, current shared K/V and completion state, plus lookahead addresses and stages in the pipelined regime. |
| Streaming conversion, value and drain | Read scores after completion, reduce the row statistics and publish BF16 weights. The last conversion/reduction use ends the FP32 score fragment live range. Temporarily read and rescale the FP32 output accumulator and write it back before the value issue. In the pipelined regime, wait for the preceding value completion before overwriting its weight slot. In the single-stage regime, complete each value update before moving to the next tile. Drain the prefix before reusing staging for the boundary and finish value work before the final output and storage release. |

Use the caps in Worked Example for the non-accumulator register budget in each segment. On an excess, shorten address and predicate-related temporaries, then retire score and output conversion temporaries at their last use. Persistent excess or local spill traffic falsifies the budget. [ESTIMATE] Any replacement for the observed M0 topology is a future candidate whose reopen needs a measured price.

**Build self-check** — Attach a passing workload-scoped probe verdict on the gate tree, with the reference and candidate source identity, specialization, launch predicates and compiled exchange/issue evidence. Match individual scopes against Worked Example. Check SM100 compilation and record the residency limits. A missing scope, unobserved exchange, changed issue dependency or over-budget allocation prevents a conformance PASS.

#### M0-gate — Closing checklist

1. **Whole-machine smoke certificate** — Before submitting the gate, attach a passing launch probe covering every real dispatch and specialization in Worked Example, including the official error's exact case and same-shape peers.
2. **Correctness** [VERIFY: correctness] — Both destinations pass the original unscoped full-group checker and integrity checks.
3. **Architecture conformance** [VERIFY: ncu-direct] — For each matched workload, require the reference route, one operator kernel per call [MEASURED], the block/grid in Worked Example, total shared memory no greater than the matched reference allocation, and zero local load and store sectors [MEASURED]. The compiled SM100 resource record must satisfy the TMEM and B200 allocation bounds in Worked Example. Attach the D0.2 probe verdict.
4. **Mechanism-verification line** [VERIFY: ncu-direct] — Match the reference's zero tensor and shared LSU activity on direct routes. Require positive tensor activity on both tensor routes on each matching workload, as in Worked Example. Where a compiler exchange needs a wavefront backstop, require total shared LSU wavefronts per launch at or below [ESTIMATE] 1.5× that workload's measured reference. This allows lowering variation while catching extra traffic through the exchange. Missing or contradictory evidence leaves the line open.

File `M0-gate` as a separate row with the unscoped device reading. The M0 gate closes on correctness and conformance under these rulings.

| State | Ruling |
|---|---|
| PASS | Record the passing evidence once and close each applicable line. |
| N/A | Remove a line only when the evidence establishes structural inapplicability. |
| DEFERRED | Record measured reference reachability under the same envelope, measured local nonresponse with its mechanism explanation, and a named receiving gate with a falsification test. |
| INFEASIBLE | Record measured attempts and a metric-by-metric reachability argument for the meta diagnosis. At the final structural gate, resolve every deferral as PASS or INFEASIBLE. |

## 4. Known dead ends

- [MEASURED, submission 107469] The official seed returned an empty-detail runtime error for the singleton workload identified in Worked Example. Local launch and correctness of the D0.1 checkpoint leave official coverage for that source to the B200 grader.

## 5. Global correctness / performance gate

- Apply the frozen checker independently to both destinations with the effective tolerances in Worked Example. Preserve its inputs, full workload coverage, integrity checks and timing protocol.
- Compare the unscoped CUPTI device geomean with §0's matching-window timing baseline and configured threshold. Official B200 comparisons use full-group SOL. The local architecture profile supplies conformance evidence.
- If bank conflicts rise versus the matched scope, inspect layout or swizzle in the existing exchange family. If wavefront volume rises with clean conflicts, check scalarized exchange, repeated landing and redundant staging. Compare local sectors and the phase liveness record before interpreting register counts.

## 6. Rules

- Deliver declared decisions in DAG order with separate closing gate rows. During build, compile and probe each sub-step. Smoke-test each newly mounted high-risk runtime mechanism before mounting the next.
- If the same bundle fails twice in a row, unbundle it. Record any temporary conservative form with the placeholder tag and restore it under the ledger rules before gate closure.
- Record hardware readings as [MEASURED] with source and workload, and derived values as [ESTIMATE] with their basis. Freeze the signature and resource topology at M0 closure. A later declared lever carries its own resource and measurement account.
- Keep implementation bodies out of this milestone. Use the frozen card, licensed prior material and certified hardware KB evidence while preserving the integrity checks.
- A reference meeting a line within the same resource envelope rules out INFEASIBLE. Correctness and structural completion stay rigid.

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

- [MEASURED, frozen card and job 1795813690] The group has 21 workloads, 32 query heads, 8 KV heads and feature dimension 128. The card requires matched ratio 0.99 at `max_atol = 0.01` and `max_rtol = 0.01` for both destinations, with matching negative infinities permitted by the workload tolerance.
- [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 107469 is seed SHA-256 `9cf694d052b31bfbbf9e7834641f4273d2cdde669c605ac6ab31874925522995`. It timed 20/21 and reported partial SOL 0.850447. The failing case is `wl1`, UUID `f4c23a33-b16b-4ee8-bb86-440562adf047`. Its peers are `wl7` and `wl13`. Submission 107567 is pending and changes the separate seven-token cohort. The recorded B200 leader is 0.95986 SOL and there is no confirmed full-coverage campaign result.
- [MEASURED, jobs 1795813365 and 1795813690] Architecture reference is the locally green D0.1 checkpoint `4bc70b3251930ea5d09ee77589639fef63062d6f`, `kernel.py` SHA-256 `817c8657ea4e78fdc784601286d25f9263d4f2a022675b871fb44c4923ad5bc1`. The first job is the singleton launch probe preceding the delivery. The second job evaluated the checkpoint and passed all 21 cases. The table below profiles the exact checkpoint.
- [ESTIMATE, reference launch parameters] Singleton dispatch selects batch/Q/KV of 1/1/1 and divides the head grid across the two CTA groups. Tiny SIMT otherwise selects a single request with Q ≤ 35 and 0 < KV ≤ 8. Short tensor otherwise selects Q ≤ 128 and 0 < KV ≤ 128. It uses 16 MMA rows and 4 query heads per KV group. The 32- and 64-key specializations use 2 query tokens per CTA and 2 warps. The 128-key specializations use 4 query tokens and 4 warps. Direct and short routes start with 1 stage. Streaming uses 64 packed rows, 16 query tokens per CTA and 4 warps. Mean KV below 256 uses prefix/boundary widths 64/32 and starts with 2 stages. Mean KV at or above 256 uses widths 128/64 and starts with 1 stage.
- [MEASURED, workload-scoped NCU replay, 2026-11-27 21:13 UTC] The following runs used the unchanged card input generator with `FK_LB_WORKLOAD_SCOPE` and the card's `eval/ncu_run.py` window on GB300 GPU 0 at locked 1500/3996 MHz, with `FK_TARGET_SMS=148`. Raw CSVs and compiled artifacts are under `/tmp/rsi-topology.JUZbzi/` on the profile host. Each scope captured one operator kernel per call for eight calls. All rows had zero static shared bytes and zero local load/store sectors. Tensor activity is the mean NCU `tensor_pct` and LDS/STS wavefronts report their mean sum per launch. Rows with the same shape cover the same dispatch specialization.

| Scope | Dispatch specialization | (Batch, Q, KV) | CTA threads / grid | Dynamic shared bytes / CTA | TMEM columns / CTA | Tensor active % | Shared LSU wavefronts / launch |
|---|---|---:|---|---:|---:|---:|---:|
| `wl1` | Singleton | (1, 1, 1) | 32 / 32 × 2 | 0 | 0 | 0 | 0 |
| `wl7` | Singleton | (1, 1, 1) | 32 / 32 × 2 | 0 | 0 | 0 | 0 |
| `wl13` | Singleton | (1, 1, 1) | 32 / 32 × 2 | 0 | 0 | 0 | 0 |
| `wl0` | Tiny SIMT, covers wl12 | (1, 7, 7) | 32 / 7 × 32 | 0 | 0 | 0 | 0 |
| `wl6` | Tiny SIMT | (1, 7, 7) | 32 / 7 × 32 | 0 | 0 | 0 | 0 |
| `wl10` | Short 32-key, covers wl11 | (1, 18, 18) | 64 / 9 × 8 | 12,288 | 0 | 0.485 | 31,968 |
| `wl9` | Short 64-key, covers wl2/wl8/wl14/wl15 | (1, 35, 35) | 64 / 18 × 8 | 20,480 | 0 | 2.002 | 104,256 |
| `wl17` | Short 128-key, single request, covers wl18 | (1, 71, 71) | 128 / 18 × 8 | 36,864 | 0 | 3.812 | 208,512 |
| `wl3` | Short 128-key, batched | (2, 81, 81) | 128 / 21 × 8 | 36,864 | 0 | 3.52 | 243,264 |
| `wl20` | Short 128-key, batched | (5, 92, 92) | 128 / 26 × 8 | 36,864 | 0 | 4.14 | 289,600 |
| `wl16` | Streaming, pipelined | (15, 982, 982) | 128 / 600 | 81,952 | 256 | 7.294 | 240,838.625 |
| `wl4` | Streaming, single-stage | (25, 13,557, 13,557) | 128 / 6,960 | 81,928 | 256 | 28.81 | 29,167,666.375 |
| `wl5` | Streaming, single-stage | (36, 12,845, 12,845) | 128 / 6,688 | 81,928 | 256 | 28.699 | 28,597,801.5 |
| `wl19` | Streaming, single-stage | (10, 12,571, 12,571) | 128 / 6,360 | 81,928 | 256 | 29.497 | 28,384,825.5 |

- [MEASURED, compile-only `sm100.log` and `sm103.log`] The SM100 and SM103 builds agree on grid, warps, starting stages, shared bytes and TMEM columns for every distinct table specialization. The analyzed SM103 cubins match the profiled runtime-cache cubin hashes. SASS, PTX and compiler IR support the exchange and issue-order rows. The architecture evidence is local GB300 plus SM100 compilation. Official B200 launch and score for the exact reference source require the official grader.
- [MEASURED, SM103 `nvdisasm` live GPR count] For the short route, the columns below use the first and last score/value MMA as cuts. Each peak includes any accumulators live at the cut. [ESTIMATE] Use the measured total as a conservative upper bound on the corresponding segment's non-accumulator GPR subset, in 32-bit words per thread.

| Scope | Staging | Score issue | Softmax, exchange and initial value loads | Value issue | Drain |
|---|---:|---:|---:|---:|---:|
| `wl10` | 61 | 59 | 48 | 63 | 58 |
| `wl9` | 111 | 95 | 66 | 93 | 54 |
| `wl17` | 116 | 101 | 68 | 79 | 43 |
| `wl3` | 149 | 103 | 70 | 82 | 44 |
| `wl20` | 148 | 108 | 71 | 81 | 43 |

- [MEASURED, same compiled live-range audit] Total peaks were 10 words for the singleton and 48 for the tiny direct route. The pipelined streaming scope peaked at 178. Single-stage streaming scopes peaked at 172, 173 and 192 for `wl4`, `wl5` and `wl19`. [ESTIMATE] The corresponding total bounds each segment's non-accumulator subset conservatively, including address and any lookahead state. The segment ledger determines which fragments may coexist. These are live-set bounds and compiler allocation remains free within the B200 envelope.
- [ESTIMATE, `prior/HARDWARE.md` and matched allocation sizes] On B200 enforce 48 KiB default shared memory or 227 KiB with opt-in per CTA, 228 KiB per SM, 65,536 registers per SM, 255 per thread, 64 warps and 2,048 threads per SM, 32 CTAs per SM and 1,024 threads per CTA. Keep the 512-column TMEM cap and honor allocation granularity. Streaming opts in to shared allocation. At most two streaming CTAs fit the TMEM cap, with at most 163,904 shared bytes before rounding and 256 threads total. Check the strictest rounded occupancy limit against the compiled SM100 metadata. The routes use a tile-derived grid without persistent per-SM scratch. Apply the 148-SM scheduling cap locally and the 180,000,000,000-byte B200 HBM budget to harness and native allocations together.
