# RMSNorm milestone

## 0. Problem statement and target

- Operator — weighted row-wise RMS normalization with a fixed hidden width and destination-passing output. The official workload group is in Worked Example.
- Correctness reference — the eager definition in `eval/leaderboard/problem.json`, evaluated by `eval/bench.py`.
- Timing reference — [MEASURED] official B200 scoring baseline, geometric mean `T_b = 0.009170267872262413 ms` over the complete card (`arch_baseline.json`, `loop.toml.example`). The window is the per-call CUPTI device span with cold L2 and preallocated candidate output (`window.toml`).
- RSI stop target — [ESTIMATE] the card's geometric mean of `T_SOL`, equivalent to approximately `T_b / 7.55737`. Submit the M0 correctness and mechanism gate independently of the stop target.
- Official campaign — [MEASURED] the public B200 leader is `0.834024` SOL and the confirmed starting point is submission `106629`, `0.677491` SOL with all card workloads timed (`prior/B200_CAMPAIGN.json`).
- Hardware — [ESTIMATE] B200 resource model from the target profile and `prior/HARDWARE.md`: SM100/SM100a, 148 SMs, 8 TB/s advertised HBM bandwidth, and dense FP8/FP4 ceilings of 5/10 PFLOP/s. This contract uses ordinary FP32 arithmetic and no tensor operations. Use the locked local B300 runner for development evidence.

target_ms: 0.0012134203
target_window: device

## 1. Problem contract (Math Spec)

| Argument | Shape | Dtype and layout |
|---|---|---|
| `hidden_states` | `[B, H]` | BF16 matrix, respect row and column strides |
| `weight` | `[H]` | BF16 vector broadcast over rows, respect its stride |
| `output` | `[B, H]` | Preallocated BF16 matrix, respect row and column strides |

- Interface — `run(hidden_states, weight, output)` writes the result to the supplied destination.
- For each row \(b\), define \(m_b=\sum_{j=0}^{H-1} x_{bj}^2/H\). Compute \(y_{bj}=\operatorname{BF16}((x_{bj}/\sqrt{m_b+\varepsilon})w_j)\), with FP32 inputs to the arithmetic and BF16 conversion at output. The card's \(H\) and \(\varepsilon\) are in Worked Example.

## 2. Decision DAG + phase order

| Phase | Decisions in dependency order | Closing gate |
|---|---|---|
| M0 — dispatch and launch foundation | D0.1 (root) → D0.2 | M0-gate |

- Timing anchor — [MEASURED] the official B200 `T_b` baseline in §0 and Worked Example.
- Launch anchor — [MEASURED, job 1795802913] the seed's B300 NCU preflight recorded the sharded-row kernel's grid and block at the first card workload. Worked Example identifies the measured row. For the rest of the group, use the seed-derived launch expectations and a direct launch probe. The official timing baseline contains no per-kernel launch metrics.

## 3. Decision details

### D0.1 Seed workload dispatch and launch verification

- Action: Adopt the dispatch and launch contract already present in the confirmed B200 seed `kernel.py`, with the shipped regimes and starting parameters in Worked Example. `[VERIFY: ncu-direct]`
- Purpose: Establish the first runnable foundation with full workload coverage and make the previously failing specialization directly observable through the public entry point.
- Trigger condition: M0 has no accepted gate. Select the sharded-row regime by batch range for contiguous tensors. Select the row-streaming path above the sharded-row range when device capability, alignment, and contiguity permit it. Use the stride-aware row configuration for other supported layouts and finish empty input without a launch.
- Cost: The sharded path repeats the row statistic across CTAs in exchange for more concurrent blocks. Each block owns a disjoint output shard and computes its own FP32 row statistic. The streaming path owns complete rows, uses aligned vector access, and guards the final partial tile. Both paths write BF16 directly to the destination and use CTA-local reductions, with no global intermediate, tensor-memory allocation, or cross-CTA exchange.
- Depends on: None.

- Topology rulings — [SYNC: none] CTA-local reduction only, [GATHER: none] affine or stride-based loads, [PHASE: none] independent CTAs. The intermediate consumption-path ledger is empty because the contract uses no MMA. Shared memory, if allocated for reduction, is private CTA scratch owned by the reducing block and lives for the reduction.
- Delivery self-check — record the verified seed and the dispatch probe under D0.1. The matching seed can be delivered as-is. Keep compile and launch records tied to the exact source tested.

### D0.2 Seed issue order and segmented live-set budget

- Action: Record the accepted seed’s issue order, latency-hiding relations, and coexisting fragments by segment, using the per-specialization working-set readings in Worked Example as candidate bounds. `[VERIFY: correctness]`
- Purpose: Make the reduction and output schedule auditable and provide a register working-set baseline for later B200 decisions.
- Trigger condition: D0.1 has delivered the seed dispatch and the issue order and live ranges have yet to be recorded for the selected specializations.
- Cost: The sharded schedule carries its output activation through the CTA reduction while the weight load is in flight. The streaming schedule carries the row activation through reduction and carries the scaled activation into the late weight load. Packing retires each output pair’s final FP32 representation. CTA-private reduction scratch carries the row statistic between the two rendezvous and into the final reload.
- Depends on: ⇐ D0.1.

- [ESTIMATE] Candidate topology for a priced reopen. Preserve the same-row issue and consumption relations recorded in Worked Example and keep each segment’s non-accumulator working set at or below its seed reading for the same target and specialization. Diagnose an over-cap segment by shortening address and unpack temporary lifetimes, then checking that each pack ends the upstream FP32 pair’s live range. A cap miss or persistent spill after those checks falsifies the candidate. Record the offending segment and live fragments for meta review.
- Delivery self-check — record the seed and cubin hashes, target, segment boundaries, coexisting fragments, and working-set peaks from a probe of the delivered tree. Record issue order as static SASS evidence. Confirm the normal entry point completes and returns correct output at every card shape on the locked B300 runner and cross-compile the selected specializations for SM100a.

### M0-gate

1. **Whole-machine smoke certificate.** Use the normal `run` entry point at every real shape in Worked Example on B300. Synchronize after each invocation and record a passing probe for the exact gate tree. Report launch completion per workload, with `max_diff=n/a` for the launch-only smoke.
2. **Mechanism-verification line** [VERIFY: ncu-direct] — capture actual kernel name or family, kernel count, grid, and block for each workload with a direct CUDA launch trace in the smoke probe (CUPTI is the substitute when the gate's NCU hook is disabled). [ESTIMATE] Expect one launch per invocation and the exact grid and block listed in Worked Example, derived from the seed dispatch and anchored by the measured preflight footprint where available. In particular, confirm the single-row workload uses the sharded-row path. A missing, extra, or misrouted launch falsifies dispatch even if end-to-end timing looks healthy.
3. **SM100 single-row check** [VERIFY: correctness] — compile the exact specialization selected by the single-row dispatch for `sm_100a` offline using the gate tree's export source. Record the target, launch configuration and compile result beside that workload's synchronized B300 smoke and per-workload correctness result. Compare the official seed and failed submission evidence in §4. For a changed source, official runtime confirmation requires the coordinator's B200 per-workload verdict for that source.
4. **Correctness and timing** [VERIFY: correctness] — submit `M0-gate` as its own row using the unchanged card. Require the official card judge and integrity checks to pass locally and obtain one valid device-time reading for each workload in Worked Example. Record the device geomean relative to the measured B200 `T_b` in §0. M0 acceptance uses coverage, correctness, and the dispatch mechanism.
5. **Mechanism-verification line for the schedule evidence** [VERIFY: correctness] — attach the D0.2 probe verdict for the exact gate tree, with synchronized correct output for each official workload and a successful SM100a compile for each selected specialization. Include the SASS issue order and segment working-set readings in the probe report and flag any difference from the candidate bounds there.

| Ruling | Evidence required |
|---|---|
| PASS | The line meets its criterion. Record a single `[MEASURED, job N]` line per item. |
| DEFERRED | The reference meets the criterion in the same resource envelope, measured local levers fail to move it with a mechanism explanation, and a named later gate owns a falsifiable receiving decision. Correctness and structural completion remain binary. M0 is the last gate in this patch and must settle every applicable line. |
| INFEASIBLE | A metric-by-metric comparison and the reachability counter-proof in §6 establish that the criterion is unreachable. |
| N/A | Runtime evidence establishes structural inapplicability. Remove the inapplicable row. Workload coverage and correctness apply to the entire card. |

## 4. Known dead ends

| Evidence | Symptom and next check |
|---|---|
| [MEASURED] B200 submission `106672` (`prior/B200_CAMPAIGN.json`) | The single-row workload in Worked Example returned `RUNTIME_ERROR` with empty grader detail. The diagnosis records successful offline SM100 compilation and B300 correctness for that source. Cause remains unresolved. Anchor the dispatch check on the confirmed seed and require official per-workload runtime evidence for any changed source submitted to B200. |

## 5. Global correctness / performance gate

- Apply the card's finite-value, nondegenerate-output, numerical, and integrity checks to the full group. [ESTIMATE] The configured judge in `eval/leaderboard.py` requires a matched fraction of at least `0.99` under the elementwise error bound `0.01 + 0.01 × abs(reference)` for these workloads. The card's judge is authoritative.
- Preserve the inputs, output ABI, workload coverage, and timing protocol. Evaluate the complete device-time geomean against §0 in the unchanged window. Select campaign candidates using the B200 profile and official B200 evidence.
- [ESTIMATE] Enforce `prior/HARDWARE.md` before benchmarking. Limit this launch plan to the default 48 KiB shared memory per CTA and charge the full allocation against 228 KiB per SM. Limit registers to 255 per thread and 65,536 per SM, and cap residency by the tightest register, shared-memory, 64-warp, 2,048-thread, or 32-CTA limit. The CTA cap is 1,024 threads. The plan has zero TMEM and no cluster or persistent workspace. The HBM budget is 180,000,000,000 bytes including harness allocations. Apply `FK_TARGET_SMS` clamped to the queried device count wherever scheduling or workspace sizing depends on SM count.

## 6. Rules

- Deliver the root decision with a local build self-check during the build phase. Gate acceptance is a separate row. Measure delivery commits once after green or reuse the accepted reading for a ledger-only record of the same tree. Record the shared knobs and budgets when bundling, and keep the accepted timing watermark within noise.
- Smoke-test each newly introduced high-risk launch mechanism separately. If the same multi-decision bundle fails whole-machine twice, unbundle it before retrying and follow the triggered fallback and restoration ledger in POLICY §3.
- Attach `[MEASURED]` to observed readings with their source and `[ESTIMATE]` to contract expectations or derived numbers. Preserve the API and resource topology after M0.
- Use the workspace seed and licensed local prior material, card inputs and read-only harness, this milestone, and the applicable hardware KB. Public material is for research and mechanisms must be phrased independently. Reject any delivery that copies online code, uses hidden operator or other-branch source, discloses a kernel body in the milestone, or alters the evaluation harness.
- To stop for INFEASIBLE, give a metric-by-metric reference comparison and issue the meta diagnosis only when reachability is BLOCKED. [ESTIMATE, policy threshold] The counter-proof requires `floor_opt > 1.20 × target`.

**Tightness rules for performance metric lines (template §B)**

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

- [ESTIMATE, fixed card contract] `H = 2048`, `epsilon = 1e-6`. The single-row case `wl1` is the card case `b8b3dda7-8959-4a11-bd6a-59863bc6fffc`.
- [MEASURED] Confirmed B200 seed submission `106629` timed `7/7` workloads. The source hash of the supplied `kernel.py` is `f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53`, matching the campaign record.

| Dispatch regime | [ESTIMATE, parameters from the confirmed seed] |
|---|---|
| Contiguous, first matching upper batch limit | `6 → 4 shards, 8 warps`, `34 → 4 shards, 4 warps`, `79 → 2 shards, 4 warps`. Grid extents are batch and shard count. |
| Contiguous, batch above `79`, all three base pointers aligned to `32 B`, device capability major at least `10` | Stream `2 rows/CTA, 8 warps` with a ceiling-divided grid. Distinguish full tiles from the partial last tile. |
| Remaining nonempty cases | Stride-aware row configuration with `1 shard, 4 warps`. |
| Both launched kernel families | Starting stage count `1`. |

| Workload | Batch | Expected dispatch | Grid | Threads/CTA | B200 \(T_b\) (ms) | B200 \(T_{SOL}\) (ms) |
|---|---:|---|---|---:|---:|---:|
| wl0 | 6 | Sharded row | (6, 4, 1) | 256 | 0.005184 | 0.0004 |
| wl1 | 1 | Sharded row, SM100 compile check | (1, 4, 1) | 256 | 0.006272 | 0.0004 |
| wl2 | 34 | Sharded row | (34, 4, 1) | 128 | 0.0051045 | 0.0004 |
| wl3 | 79 | Sharded row | (79, 2, 1) | 128 | 0.005088 | 0.0005 |
| wl4 | 16254 | Row streaming, full tiles | (8127, 1, 1) | 256 | 0.0401125 | 0.0178 |
| wl5 | 12383 | Row streaming, partial tile | (6192, 1, 1) | 256 | 0.03184 | 0.0136 |
| wl6 | 64 | Sharded row | (64, 2, 1) | 128 | 0.0050565 | 0.0005 |

- [MEASURED] Workload inputs and board timing anchors come from `eval/leaderboard/problem.json` and `loop.toml.example`. The `wl0` grid and block also have [MEASURED, job 1795802913] seed NCU evidence. The remaining launch dimensions are [ESTIMATE] from the seed contract, conditional on the card tensors meeting the stated dispatch predicates.

**D0.2 seed schedule and live-range readings**

- [MEASURED] Static SASS from the seed hash above, using Triton `3.6.0` and CUDA `13.1.115` `ptxas` and `nvdisasm`. The locked B300 probe ran `sm_103a` at all card shapes with exact output for unit inputs and weights. The `sm_100a` readings are from offline builds of the same selected specializations. Job `1795803698` supplies the seed’s full-card B300 correctness reading.
- [MEASURED] The table describes instruction issue order and independent work visible between a producer and its consumer. Each load, shuffle, and shared-memory wait serves the current row or tile of the same CTA. Both rendezvous publish statistic data for that CTA. There is no cross-tile wait or prologue lookahead.

| Segment | Sharded-row issue order and coexisting fragments | Row-streaming issue order and coexisting fragments |
|---|---|---|
| Feed and accumulate, entry to first reduction shuffle | Issue the owned and other-shard activation loads before square accumulation. Address and scratch setup lie between activation issue and first use. The owned activation survives for output alongside transient other-shard activation, FP32 unpack pieces, addresses, and square partials. Other-shard activation dies after its contribution to the statistic. | Issue the activation vector before scratch setup and unpack. Unpack work and the independent packed FP32 square chains interleave before their partials merge. The activation pieces retained for output coexist with unpack temporaries, addresses, and the partial sums. |
| Reduce and form scale, first shuffle through reciprocal square root | Issue the weight load after the first shuffle and before the first CTA rendezvous. Remaining shuffle and shared-scratch reduction work sits between weight issue and first use. The owned activation, weight fragment once issued, and address temporaries coexist with the shuffle and shared-scratch partials. | Lane shuffles and then CTA-private scratch reduce the current row before reciprocal square root. Scratch-address work and address setup for later memory operations interleave with the reduction. The resident activation and addresses coexist with shuffle and shared-scratch partials through the final statistic reload. |
| Scale and weight, after reciprocal square root to first BF16 pack | Weight unpack and output address work can run before the first scale consumer. The scale, owned activation, loaded weight, FP32 output intermediates, and addresses coexist as scaling and weighting proceed. | Scale the activation before issuing the weight vector. The weight’s first unpack immediately consumes the load result. The scaled activation, weight vector and unpack pieces, FP32 output intermediates, and addresses coexist. |
| Pack and store, first BF16 pack through output store | Packed BF16 words can coexist with FP32 pairs awaiting pack and live store addresses. Each pack ends the final FP32 pair’s live range. The store consumes the completed shard fragment. | Packed BF16 words coexist with later unconverted output pairs and store addresses. Each pack retires its FP32 pair. The partial-tile path also carries row-bound state and suppresses the invalid row’s store. |

| Workloads | [MEASURED] `sm_100a` non-accumulator caps in segment order | [MEASURED] `sm_103a` non-accumulator caps in segment order |
|---|---|---|
| `wl0`, `wl1` | 14 / 9 / 9 / 5 | 14 / 9 / 9 / 5 |
| `wl2` | 17 / 12 / 12 / 8 | 16 / 12 / 13 / 7 |
| `wl3`, `wl6` | 17 / 19 / 19 / 12 | 17 / 19 / 19 / 12 |
| `wl4` | 22 / 25 / 29 / 25 | 22 / 25 / 29 / 25 |
| `wl5` | 24 / 26 / 30 / 21 | 24 / 26 / 30 / 21 |

- [MEASURED] Caps are peak live non-accumulator 32-bit general-purpose register words per lane at instruction entry. The `nvdisasm` live-range tally excludes the FP32 square and reduction partials through the reciprocal square root and counts the resulting scale in the output segment. Uniform registers and predicates are tracked separately by the disassembler. No local-memory load or store was present in the inspected card specializations on either target.
