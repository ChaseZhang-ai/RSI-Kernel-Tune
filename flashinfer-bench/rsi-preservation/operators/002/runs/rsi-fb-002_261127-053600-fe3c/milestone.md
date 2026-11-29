# rsi-fb-002 milestone

## 0. Problem statement and target

- **Operator** — Fused add and RMS normalization with a shared feature-weight vector. The frozen leaderboard workload table is in Worked Example.
- **Reference** — The SOL-ExecBench board scoring baseline `T_b` is [MEASURED] **0.030277095 ms** device geomean over the group. The eager FP32 definition judges correctness through `eval/bench.py` and `eval/leaderboard.py`. The card's `gpu_entry.sh ncu` task uses `eval/ncu_run.py`. [Baseline](arch_baseline.json) · [Card](eval/leaderboard/problem.json) · [Call boundaries](window.toml)
- **Timing** — Use the frozen single-call, cold-L2 CUPTI device window and the prescribed clock lock. Report the group device geomean and its ratio to the recorded `T_b`. Compare official SOL separately. [Workspace contract](README.md)
- **Hardware** — Grade on B200 (CC 10.0, SM100/SM100a, 148 SMs, 8 TB/s peak HBM). Develop on GB300 (CC 10.3, SM103, [MEASURED] 152 SMs). Use the B200 ceilings in §5 on both and derive the compilation target at runtime. [Hardware contract](prior/HARDWARE.md)
- **Target** — The run's configured threshold is [ESTIMATE] 8.14% of the recorded `T_b` by division. Rank by verified official B200 SOL over the full group. The bundled snapshot records [MEASURED] 0.840895 verified standalone SOL and a public lead of [MEASURED] 0.975342. Official evaluation is required to compare the new Triton delivery against either result. [Governor ledger](student/governor_ledger.jsonl) · [B200 snapshot](prior/baseline-b200.json)

target_ms: 0.002464496
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Contract |
|---|---|---|---|
| `hidden_states` | `[B, H]` | BF16 | Input features |
| `residual` | `[B, H]` | BF16 | Input addend |
| `weight` | `[H]` | BF16 | Feature weights broadcast across rows |
| `output` | `[B, H]` | BF16 | Preallocated destination, one value per row and feature |

- **Frozen interface** — `run(hidden_states, residual, weight, output)` writes the destination on the current CUDA stream. The axes are batch row and hidden feature. Interpret indexing according to each tensor's strides.
- **Definition** — For each row and feature, let `x[b,j] = fp32(hidden_states[b,j]) + fp32(residual[b,j])`. Compute `s[b] = sum_j(x[b,j]²) / H` across the full row and `output[b,j] = bf16((x[b,j] * rsqrt(s[b] + ε)) * fp32(weight[j]))`. The definition widens before adding, uses FP32 for the intermediate arithmetic and rounds the final result to BF16. The fixed epsilon is in Worked Example. [Card definition](eval/leaderboard/problem.json)

## 2. Decision DAG + phase order

| Phase | Construction order | Reference anchor |
|---|---|---|
| M0 | D0.1 → D0.2 → M0-gate | Board `T_b` anchors device timing. The bundled starting implementation anchors the launch topology, with a representative local footprint [MEASURED, job 1795757770]. |

## 3. Decision details

### M0 — Runnable Triton architecture

#### D0.1 Fuse the full-row statistic and output in a single launch

- **Action** — Deliver the frozen entry in Triton with one fused launch per nonempty call, using independent CTAs that compute a full-row FP32 RMS statistic and own disjoint output slices.
- **Purpose** — Keep the summed activation and statistic CTA-local and write directly to the destination. Extra CTAs per row expose parallelism for smaller batches. One CTA per row avoids replicated input reads and reduction work on streaming batches.
- **Trigger condition** — This is the root construction step and is eligible with an empty student ledger. Use the source-derived dispatch and starting CTA sizes in Worked Example. The partitioned form applies to the prior's contiguous, aligned path. A stride-aware whole-row path preserves the remaining layouts served by the bundled implementation.
- **Cost** — With `P` output slices per row, launch `B × P` CTAs. Each reads both full input rows and reduces them independently, so their logical input reads and reduction work grow by `P` [ESTIMATE]. Each output element has one writer, and its weight is needed only by that writer. The split helps only if extra CTA parallelism outweighs replication on the same timed workload.
- **Depends on** — None.
- **Topology contract** — Keep the FP32 summed activation resident through the CTA reduction and the scalar inverse RMS live through the slice store. Direct global input and output, with compiler-lowered intra-CTA scalar reduction scratch as the only shared-memory use. Warps cooperate on the same reduction. Cross-kernel handover, global workspace, TMEM, and the MMA intermediate consumption-path ledger are inapplicable. [Bundled prior](prior/submission.py)
- **Rulings** — [SYNC: none] for cross-role supply, [GATHER: none] for affine input addresses and [PHASE: none] for independently phased consumer groups.
- **Verification** — [VERIFY: ncu-direct] for kernel count, grid and block footprint, with the launch-probe substitute in the gate. [VERIFY: correctness] for the FP32 statistic and destination ABI. A footprint mismatch falsifies the dispatch contract. A full-card output mismatch falsifies the functional contract.

#### D0.2 Verify the fused issue order and segmented live-set budget

- **Action** — Complete the D0.1 topology evidence with a single GPU probe that verifies the same-row issue order and the per-segment non-accumulator live-set caps together.
- **Purpose** — Use the reduction window to cover the owned weight fetch while keeping the activation that feeds the output resident within the working-set budget.
- **Trigger condition** — D0.1 has a runnable tree and M0 is still open. The [ESTIMATE] candidate is to deliver the issue and lifetime contract below on that tree within D0.1's launch and correctness contracts. Use the compiled and launched signatures in Worked Example as the starting evidence.
- **Cost** — Issuing the weight fetch ahead of the epilogue adds a live weight fragment through the scalar exchange. The shared reduction scratch stays as in D0.1. Check allocated registers, shared memory and effective residency per specialization against §5 on the B200 budget.
- **Depends on** — ⇐ D0.1.

| Segment | Issue order and overlap to verify | Allowed non-accumulator live fragments |
|---|---|---|
| Feed and local statistic | Issue both activation input loads before warp reduction. Convert and combine the input fragments, then consume the summed activation in the local sum of squares. The owned weight fetch may start near the end of this segment. | Current raw and widening input fragments, FP32 summed activation, any issued owned weight fragment, and address and mask temporaries. Each input conversion and add retires its consumed upstream fragment. |
| Warp reduction | Issue the owned weight fetch before publishing the warp partials. Independent warp reduction work follows the fetch issue before the epilogue consumes the weight. | FP32 activation needed by the statistic or output, the in-flight or loaded owned weight, and shuffle, address and mask temporaries. Retire activation outside the output slice at its last statistic use. |
| Cross-warp reduction | Publish the current row's warp partials, combine them through CTA-local scratch, then make the current row's complete statistic available to the output lanes. The first synchronization waits for those warp partials and the broadcast synchronization waits for their combined result. The weight feeds the epilogue while the statistic proceeds independently. All dependencies are for the same row invocation. | Owned FP32 activation, owned weight, shared-exchange and shuffle temporaries, and address and mask temporaries. The exchange carries scalar statistics. |
| Output | Derive the inverse RMS from the completed statistic and consume it with the owned activation and weight before the BF16 destination store. | Inverse RMS, remaining owned activation and weight fragments, widening and output-pack temporaries, and store addresses and masks. Each BF16 pack ends the live range of its FP32 output value, and each store retires the packed fragment. |

- **Working-set cap** — Use the separate ceilings in Worked Example. Take each measured peak of all live per-thread 32-bit GPR words as a conservative cap for the non-accumulator subset, charging the statistic accumulators too. If a segment exceeds its cap or spills, first shorten address and mask lifetimes, then retire conversion sources and reduction-only fragments at their last use. A remaining overrun or spill falsifies the candidate and keeps the line open. Report the segment, live fragments and job evidence.
- **Verification** — Record a GPU probe verdict for the paired schedule and live-set checks, with compiled instruction order and liveness as report evidence. Check local spill load and store sectors [VERIFY: ncu-direct] where the card profiler exposes them. Use compiled spill metadata and the local-memory instruction report for the other specializations.

### M0 Gate

- [ ] **Entry smoke** — Obtain a passing whole-call GPU smoke on the delivered tree. Compile and call `run` with real card shapes for every dispatched variant and synchronize to confirm completion. Record the launch-only verdict with `PROBE PASS max_diff=n/a`. Submit the gate in its own record after D0.2.
- [ ] **Correctness** — [VERIFY: correctness] The unmodified card reports PASS for the complete workload group and any card-defined correctness-only checks. Use the card's own tolerance and sanity checks.
- [ ] **Mechanism-verification line** — [VERIFY: ncu-direct] Count one compute kernel per nonempty call and check the recorded launch has `B × P` CTAs and the corresponding block size in Worked Example [ESTIMATE, derived from the source dispatch]. Cover each card dispatch regime. Use the card's explicit NCU task where available or a GPU launch-activity probe if automatic NCU collection is disabled. Count activities inside an isolated, warmed `run` call and record actual grid and block dimensions. The prior's representative GB300 footprint is [MEASURED, job 1795757770] in Worked Example. Extra compute launches falsify the single-launch contract. A whole-row grid in a partitioned regime misses the prescribed parallelism. Attach the trace or probe job to the gate ruling.
- [ ] **Mechanism-verification line for D0.2** — Require a `PROBE PASS` on the delivered tree covering each Worked Example case. The probe must launch each specialization and check the compiled schedule for the owned weight issue followed by independent reduction work before the same-row statistic and weight feed the output. Check each segment against its own working-set cap. Require zero local spills [MEASURED, job 1795758433 for wl0], using the profiler or compiled spill and local-memory evidence described in D0.2. Attach the probe job and per-segment readings to the gate ruling.
- [ ] **Resource and timing readings** — Check compiled resource use against §5. Record the matched-window device geomean against [MEASURED] `T_b` from §0. M0 closure uses correctness, architecture conformance and the mechanism check. The configured device-time target governs the run.

**Four-state ruling**

| State | Rule |
|---|---|
| PASS | Record one line with the observed result and `[MEASURED, job N]` evidence. |
| DEFERRED | Eligible performance metrics require a measured reference within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving milestone and lever with a falsification condition. Re-establish all three at each handoff. Correctness and structural completion are required at their own gate. |
| INFEASIBLE | Apply §6 after a metric-by-metric reference comparison and a reachability counterproof. The last structural gate resolves every deferred line as PASS or INFEASIBLE. |
| N/A | Remove a gate line only if runtime exposes its structural inapplicability. |

A missed mechanism line keeps M0 open even when the timing reaches the run target. Attribute the timing to the measured launch path before ruling on closure.

## 4. Known dead ends

The diagnosis records an empty student trajectory. There are no measured dead ends to carry forward.

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Interface and numerical correctness | Keep the destination-passing signature, tensor dtypes, card tolerance and sanity checks defined in `eval/leaderboard.py` intact. Inspect the per-workload diff for indexing, full-row reduction coverage, FP32 addition and normalization, and final BF16 conversion. |
| Performance | Use `performance.workloads` and the group device geomean from the unmodified evaluator. Use matched call boundaries and the same cold-L2 clocked protocol. A local B300 timing is directional evidence. Verified official B200 SOL settles the leaderboard comparison. |
| Launch and resource health | Verify the launch footprint before closing M0. Report effective register and shared-memory use per CTA from compiler or profiler metadata when available and compute residency from the strictest resource ceiling. A resource overrun falsifies the candidate. When the footprint is correct, use matched local readings to distinguish underfill on small batches from input traffic and occupancy limits on streaming batches. |

**B200 hardware specifications** ([hardware contract](prior/HARDWARE.md))

- Shared memory is capped at 48 KiB static/default per CTA, 227 KiB per opt-in CTA and 228 KiB per SM, including padding, scratch and buffers.
- Register and launch ceilings are 65,536 registers per SM and 255 per thread, 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM, and 1,024 threads per CTA. Use the strictest effective residency bound with allocation granularity. The portable cluster ceiling is 8 CTAs. A larger cluster requires explicit SM100 support and opt-in, with 16 CTAs as the upper limit.
- TMEM is capped at 512 columns (256 KiB) per SM across simultaneous allocations. Keep total HBM below 180,000,000,000 bytes, including harness and native allocations and runtime headroom.
- For SM-sized scheduling or per-SM allocations, clamp `FK_TARGET_SMS` to the queried device count and use the queried count when the override is unset. Cross-check exported source for SM100.

## 6. Rules

- **Delivery** — Commit any dependency-ready slice or bundle. Build substeps compile and use local GPU self-checks. Gate rows stand alone and trigger or reuse a whole-card reading for the same tree. Freeze the signature and resource topology at M0 acceptance. Follow the decision DAG.
- **Build failure** — Obtain the whole-call smoke before the gate and smoke each new high-risk runtime mechanism separately. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it. Any temporary conservative form must be recorded with `[PLACEHOLDER: <decision id> → <real form>]`. Clear the ledger with `[RESTORED: <decision id>]` before gate submission.
- **Measurement** — Record one reading per evaluated commit and mark measurements with their job and estimates with their derivation. Build substeps recorded as NEUTRAL carry their GPU probe evidence. Revert clear post-green regressions outside a declared companion group. Treat differences within measured noise as equivalent.
- **Bundle ledger** — State the shared budgets and knobs, join decision IDs with `+`, and attribute the reading and any revert to the bundle. Retry individual members independently or change the failed precondition before retrying the same bundle.
- **Source boundary** — Read the card, bundled prior, permitted public material and certified `hw_kb/triton/sm100/` entries. Reuse bundled code only where its license permits and preserve attribution. The bundled source carries an Apache-2.0 SPDX header. Kernel bodies and hardware-interface snippets belong outside the milestone. Keep oracle sources and other candidate branches outside student probes. Reject copied online code in the milestone, KB or probes. Describe public mechanisms independently and certify hardware examples with a GPU probe. [Bundled source](prior/submission.py)
- **Infeasible exit** — After a metric-by-metric reference comparison, only meta's `cause_class: INFEASIBLE` can stop the run on this basis. The driver requires BLOCKED reachability and `floor_opt > target × 1.20` under the repository policy. A metric achieved by the reference with the same resources is insufficient evidence for this ruling.

### Tightness rules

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

**Fixed card values** — `H = 4096`, `ε = 1e-5`. The full timed group uses BF16 inputs and a BF16 destination. The dispatch geometry below groups the frozen card workloads. [Card](eval/leaderboard/problem.json)

| Workload | Batch rows | Board `T_b` (ms) [MEASURED] |
|---|---:|---:|
| wl0 | 7 | 0.0205600 |
| wl1 | 1 | 0.0180800 |
| wl2 | 34 | 0.0221765 |
| wl3 | 170 | 0.0228800 |
| wl4 | 14418 | 0.0654725 |
| wl5 | 11832 | 0.0555205 |
| wl6 | 64 | 0.0223035 |
| wl7 | 16 | 0.0220965 |
| wl8 | 10827 | 0.0515200 |
| wl9 | 8804 | 0.0428960 |
| wl10 | 63 | 0.0224325 |
| wl11 | 79 | 0.0224960 |
| wl12 | 14509 | 0.0656640 |
| wl13 | 15 | 0.0219845 |

**Triton launch contract [ESTIMATE]** — Port the starting prior's full-row reduction tile and dispatch geometry. Each CTA reduces all 4096 features, owns an output slice of width `H / P`, and uses the indicated cooperative warp count. The prior's fast path checks contiguous tensors and 32-byte alignment. The stride-aware path remains full-row. [Bundled prior](prior/submission.py)

| Regime | CTAs per row `P` | Grid CTAs | Threads per CTA (warps) | Representative gate case |
|---|---:|---:|---:|---|
| Aligned contiguous, `B ≤ 16` | 4 | `4B` | 256 (8) | wl0 gives 28 CTAs, consistent with [MEASURED, job 1795757770] 28 CTAs and 256 threads on the prior's local preflight |
| Aligned contiguous, `16 < B ≤ 170` | 2 | `2B` | 256 (8) | wl2 gives 68 CTAs |
| Aligned contiguous, `B > 170` | 1 | `B` | 128 (4) | wl12 gives 14509 CTAs |
| Stride-aware entry, noncontiguous or alignment check fails | 1 | `B` | 128 (4) | One CTA per row |

**D0.2 schedule and liveness anchor** — The GB300 cubins compiled and launched in smoke job 1795758260 show the owned weight issue before warp-partial publication, with further warp reduction instructions before cross-warp exchange and output use [MEASURED, job 1795758260, compiled instruction order]. The streaming case begins the weight issue just before the first warp shuffle and continues it during warp reduction. Measure live GPR words from entry to the first warp shuffle, from that shuffle to the first shared partial store, from that store through the final shared statistic read, and from the ensuing instruction through the final destination store. The table reports the resulting peaks [MEASURED, job 1795758260, compiled liveness]. Use them as conservative non-accumulator ceilings [ESTIMATE, all live per-thread GPR words charged].

| Smoke case | Feed | Warp reduction | Cross-warp reduction | Output |
|---|---:|---:|---:|---:|
| Aligned wl0, `P = 4` | 28 | 22 | 23 | 22 |
| Aligned wl2, `P = 2` | 28 | 22 | 22 | 22 |
| Aligned wl12, `P = 1` | 51 | 58 | 57 | 54 |
| Stride-aware, misaligned wl0 | 76 | 72 | 72 | 70 |
| Stride-aware, wl2 with feature stride 2 | 76 | 73 | 72 | 70 |
