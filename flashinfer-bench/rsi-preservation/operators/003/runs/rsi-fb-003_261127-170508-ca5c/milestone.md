# rsi-fb-003 milestone

## 0. Problem statement and target

- **Operator** — Fused residual addition and rowwise RMSNorm with a shared channel weight. The DPS entry point writes the normalized output on the caller's stream. The official workload group and seed configuration are in Worked Example.
- **Reference and window** — `loop.toml` names the official SOL-ExecBench scoring baseline \(T_b\), [MEASURED] 0.012032396474720137 ms on B200 (`arch_baseline.json`, full-group geometric mean, `cupti_kernel_span`). The card's eager definition is the correctness golden. Use `window.toml` and the unchanged `gpu_entry.sh` / `eval/bench.py` path. The local stop threshold is the configured geometric mean of the board's \(T_{SOL}\) values, [MEASURED] 0.0022762462 ms (`eval/leaderboard/problem.json` and run target).
- **Official objective** — Match or exceed the current B200 leader with full coverage. [MEASURED] Leader SOL 0.863498 (`prior/B200_CAMPAIGN.json`, `prior/baseline-b200.json`). The local threshold and official SOL are separate readings under the card's existing protocols.
- **Hardware envelope** — [ESTIMATE] Published ceilings supplied in `prior/HARDWARE.md` and the run policy. Grade on B200 SM100/SM100a with 148 SMs. Use local GB300 SM103 for compilation, correctness and mechanism checks. For every launch and sweep, cap shared memory at 48 KiB default per CTA, 227 KiB per opt-in CTA, 228 KiB per SM, and registers at 255 per thread and 65,536 per SM. Apply the tightest concurrent residency bound, including 64 warps, 2,048 threads and 32 CTAs per SM, with at most 1,024 threads per CTA. Use at most 8 CTAs per portable cluster. Budget up to 512 TMEM columns (256 KiB) per SM with allocation granularity and concurrent allocations included. Count PyTorch, reference, harness and native allocations against 180,000,000,000 bytes of HBM and leave runtime headroom. Resolve the device architecture at runtime. For any SM-sized scheduling or workspace, clamp `FK_TARGET_SMS` to the queried device count when set and use the queried count otherwise. Use compiled resource metadata where available and cross-check the export for SM100.

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
|---|---|---|
| `hidden_states`, `residual` | \(B \times H\) | BF16, dense batch-major |
| `weight` | \(H\) | BF16, dense and shared by all rows |
| `output` | \(B \times H\) | BF16, dense batch-major, caller-provided |

For row \(b\) and channel \(h\), let \(x_{b,h}=\operatorname{fp32}(\mathrm{hidden\_states}_{b,h})+\operatorname{fp32}(\mathrm{residual}_{b,h})\). Compute \(m_b=\sum_h x_{b,h}^2/H\) and write \(\operatorname{bf16}((x_{b,h}/\sqrt{m_b+\epsilon})\operatorname{fp32}(\mathrm{weight}_h))\). Accumulate and scale in FP32 with the card's fixed epsilon. The output is the only destination. For an empty batch the destination is empty.

## 2. Decision DAG + phase order

- **M0** — Establish the first runnable foundation from the official full-coverage seed. Bind the DPS and fused reduction contract, preserve the seed launch topology, certify its real launches, then close with the full-card gate.
- `D0.1 → D0.2 → D0.3 → M0-gate`. The gate is an acceptance row after the deliveries. Official speed trials follow a passing gate and use subsequent decisions supplied by meta.
- `D0.3 → D0.4`. D0.4 is the terminal M0 evidence decision for D0.2’s reduction and epilogue topology.
- **Seed entry check** — The driver can evaluate the first report on an existing seed automatically. Before emitting the first decision record, run the launch-only probe on the checked-out seed, starting with the priority workload and continuing through the group and guarded route. Carry that verdict into the decision records for the same delivery.
- **Baseline evidence** — `arch_baseline.json` supplies the B200 device-time reference. Its NCU signature is unavailable. The M0 launch predicate uses the seed's source-derived grid and block formulas and the existing local seed launch trace identified in Worked Example. Judge mechanisms from a probe of the gated tree.

## 3. Decision details

### M0 — Seed architecture and first runnable gate

#### D0.1 Bind the seed and its algorithm contract

- **Action** — Use the checked-out seed identified in Worked Example as the M0 delivery and retain its fused row reduction and normalization under the card's DPS interface. [VERIFY: correctness]
- **Purpose** — Preserve the confirmed semantic and coverage baseline while giving the student a concrete foundation to deliver. The FP32 sum and sum of squares feed the same row's epilogue. Each output channel has one owner, a CTA may replicate the full-row statistics to cover its own stripe, and there is no inter-kernel intermediate ABI.
- **Trigger condition** — At M0 entry, verify the working-tree seed hash against the campaign's fully timed submission and obtain the seed entry probe verdict before recording the decision.
- **Cost** — Keep the CTA's FP32 row values live across the reduction until its output stripe is consumed. Replication rereads the full input row and repeats reduction work. The weight broadcast is a read of the shared channel vector.
- **Depends on** — None

#### D0.2 Preserve the seed launch and resource topology

- **Action** — Bind each nonempty invocation to the seed's aligned row-and-stripe geometry or its guarded Triton row route, with the source parameters in Worked Example. [VERIFY: correctness] Use launch-probe assertions for this contract.
- **Purpose** — Retain the seed's short-batch parallelism and alignment-safe coverage. The aligned route covers a full hidden row per CTA, writes only the assigned stripe and applies the seed's cluster policy. The other route uses a masked full-row tile per CTA. Each route resolves on the caller's device and stream.
- **Trigger condition** — Select the guarded route if any operand or destination fails the seed's alignment predicate. Select the aligned route by the seed's batch predicates otherwise.
- **Cost** — Use registers for row values, FP32 reduction state and weights. For aligned replicated stripes, the live set includes the owned weights before the row reduction. For aligned whole-row CTAs, weight loads follow the reduction. The aligned shared-memory inventory is the CTA-local FP32 warp-subtotal exchange, with lane-leader scalar writes and scalar reads after the CTA rendezvous. Bound that inventory by one FP32 scalar per launched warp [ESTIMATE, seed source]. The masked Triton route may use compiler-generated CTA-local reduction scratch within the device envelope. The intermediate MMA consumption-path ledger is **none**. There is no MMA, TMEM, persistent workspace, or staging pipeline. The replication cost is extra row traffic and reduction work, with concurrent residency limited by the compiled resource footprint.
- **Depends on** — ⇐ D0.1
- [SYNC: none] CTA-local reduction only. [GATHER: none] Affine row and channel addresses. [PHASE: none] No consumer warpgroup phasing.

#### D0.3 Certify real launches before the gate

- **Action** — Run a launch-only GPU probe on the delivered seed, starting with the previously failing official workload named in Worked Example, then cover the rest of the official workload group and the seed's guarded route. [VERIFY: correctness] Use the runner's `PROBE_REQUEST` verdict.
- **Purpose** — Isolate launch viability ahead of numerical evaluation. For the first workload, launch through `run` with the card's real inputs, destination and current stream, and synchronize that stream so asynchronous launch errors surface. Capture the actual kernel, block/grid and cluster launch attributes for the probe assertions. Repeat for the remaining routes at real workload extents. A same-extent misaligned input can exercise the guarded route.
- **Trigger condition** — Before filing the whole-card correctness gate, carry forward the passing entry probe for the same delivery. Probe again if the kernel or launcher changes.
- **Cost** — One build probe covering dispatch and completion, with the first case reported separately. If a launch fails, record the workload, route, architecture, context, stream, cluster geometry and first failing compile, launch or synchronization status. Resolve it before requesting the gate.
- **Depends on** — ⇐ D0.2

#### D0.4 Record the reduction schedule and segmented live sets

- **Action** — Record the issue order and coexisting fragments together for each D0.2 route, using the [MEASURED] live-set bounds in Worked Example. [VERIFY: correctness] Use a same-tree GPU probe verdict backed by the launched binaries’ register liveness and instruction order.
- **Purpose** — Account for the FP32 row fragments that survive the reduction, the weight fragments that overlap it, and the lifetimes ended by BF16 packing. Each collective waits only for subtotals or the final scalar of the current CTA’s row.
- **Trigger condition** — After D0.3 confirms which binaries launch, record the schedule and peak for each route in the M0 resource evidence. Recheck the affected route when the gated binary differs from the measured seed.
- **Cost** — Count the per-lane GPR working set by segment, including address and conversion temporaries. The measured peaks include reduction registers as a conservative upper bound on non-accumulator words. End each upstream FP32 output fragment’s live range at its BF16 pack and retire the packed fragment at its store or layout exchange. On an overrun, first shorten address and conversion lifetimes, then retire completed fragments at their last consumer. A persistent overrun, a spill, or a different handoff order falsifies the recorded pair. [ESTIMATE, candidate for a priced reopen] Retest the failing route’s schedule and live-set pair together if those lifetime adjustments fail.
- **Depends on** — ⇐ D0.2 ⇐ D0.3

| Route | Input and thread-local squares | Collective through reciprocal RMS | Epilogue through output write |
|---|---|---|---|
| Aligned replicated stripe | Read the row fragments and issue the owned weight load before the warp collective. Input and conversion fragments, FP32 row values, owned BF16 weights and square partials can coexist. | Warp shuffles precede the warp-leader shared subtotal writes and CTA rendezvous. The compiled CTA fold reloads the subtotals in groups and produces the reciprocal RMS. FP32 row fragments and owned weight fragments coexist with the reduction state. | Owners apply the reciprocal and weight, pack to BF16 and write their stripe. Unconsumed FP32 row values, weights, scale and packed output can coexist. |
| Aligned whole row | Read the input fragments and accumulate squares locally. Input and conversion fragments, FP32 row values and square partials can coexist. | Warp shuffles, shared subtotal writes and CTA rendezvous precede the CTA fold and reciprocal RMS. The FP32 row fragments coexist with the reduction state. The weight reads issue in the epilogue. | Retain the row scale and unconsumed FP32 values while loading the weight for each output fragment. Later weighted FP32 fragments can coexist with earlier packed BF16 fragments awaiting stores. |
| Guarded Triton row | Mask the input fragments and form thread-local squares. Input and conversion fragments, FP32 row values, square partials and any weight fragments already issued can coexist. | Warp shuffles feed CTA-local shared warp subtotals. After the CTA rendezvous, a warp folds the subtotals and publishes the row total through shared memory for all warps to read after a second rendezvous. Weight loads can overlap the collective and finish issuing before reciprocal RMS. FP32 row values, weight fragments and reduction state coexist. | Apply the scale and weights to the masked row fragments, pack to BF16 and write. Scale, weights, unconsumed FP32 and packed BF16 fragments can coexist. Guarded output specializations that change layout exchange packed fragments through CTA-local scratch before writing. |

### M0-gate — Mandatory Gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — A passing same-tree probe records the priority workload first and all other required launches completing at their real shapes, including the alignment-guarded route. Smoke checks launch completion and usable dispatch geometry. The numerical verdict comes from the gate evaluation.
- [ ] **Full-card correctness** [VERIFY: correctness] — File `M0-gate` on its own with the whole-card workload scope (unset or `all`). Require `correctness.pass` on the entire official group against the unchanged reference and integrity checks. Keep the matched ratio per workload.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Require a GPU probe PASS on the exact gated tree for the fused launch footprint. [ESTIMATE, derived from the seed's dispatch] Each nonempty call has one device kernel launch. Its aligned CTA grid is batch by output stripes and its block and cluster dimensions match the selected seed regime. The guarded route launches one CTA per row. Compare the actual GPU launch count and block/grid footprint with these predicates and the recorded local seed trace where covered. A launch-count or geometry mismatch falsifies conformance even if the numeric check passes.
- [ ] **Resource conformance** [VERIFY: correctness] — Attach probe/resource metadata for the exercised routes and check against the B200 envelope. For the aligned route check the warp-subtotal inventory and zero dynamic shared-memory request, as derived from the seed. Record compiled registers and shared memory where available, and calculate concurrent CTA feasibility using the strictest applicable limit.
- [ ] **Timing record** — Record whole-card device time under the unchanged protocol against the §0 scoring baseline when available. M0 closes on correctness and mechanism evidence. The §0 stop threshold belongs to the loop.

| Gate ruling | Required record |
|---|---|
| PASS | One line with the verified item, [MEASURED] job or probe and reading. |
| DEFERRED | For an applicable performance mechanism, show the reference meets it in the same resource envelope, measured local attempts do not move it with a mechanism explanation, and name the planned receiving gate and its falsifier. The last structural gate resolves any deferred line as PASS or INFEASIBLE. |
| INFEASIBLE | Give the Rules-section metric-by-metric comparison and route a proved counterexample through meta diagnosis. |
| N/A | Remove a line if structural inapplicability is discovered at runtime. |

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| None recorded | No evaluated delivery in the inner trajectory | — | — |

## 5. Global correctness / performance gate

- **Correctness** — Preserve the card's full workload group, input/output semantics, matching rule, rounds, integrity checks and DPS ABI. [ESTIMATE, configured contract from `eval/leaderboard.py`] For normal finite elements, the scoring card requires a matched ratio of at least 0.99 under \(|y-y_{ref}|\le 0.01+0.01|y_{ref}|\). The existing harness owns the nonfinite and integrity verdicts.
- **Local device-time health** — Use the whole-group geometric mean only with the same device timing window and recorded basis as the reference. Keep launch or route failures visible by workload. Local B300 evidence qualifies correctness, launch behavior and resource use.
- **Official speed** — After M0, the coordinator evaluates substantive, correct candidates in DAG order. Select candidates using B200 specifications, B200-safe bounds with a falsifier, and authentic official feedback. Require complete timing coverage before comparing official SOL with the strongest confirmed result and the current leader in `prior/B200_CAMPAIGN.json`. Keep the strongest confirmed artifact available.

## 6. Rules

- Sub-steps compile and use local contract probes while building. Keep a gate as a separate row. After green, commits reuse a same-tree reading where available or record one whole-card evaluation. Record shared budgets and knobs for bundled decisions and attribute the verdict to the bundle as a whole.
- Mount any newly introduced high-risk launch mechanism individually and smoke it before adding another. If the same bundle fails twice in a row, unbundle before retrying. Any temporary conservative substitution in that failure response must use the policy's placeholder and restoration ledger, cleared before the gate can close.
- Mark measured readings with `[MEASURED]` and the job, probe or campaign source. Mark estimates with `[ESTIMATE]` and their derivation. Treat supplied hardware ceilings as specification bounds.
- **Allowed sources** — The current workspace's `kernel.py`, card, harness, milestone, KB, local DSL sources and supplied `prior/` material. The checked-out seed is the starting point. Preserve existing attribution and verify a source's license before taking any code from another local implementation. Use public technical material for mechanisms described in your own words and certify hardware tactics by GPU probe per the KB rules.
- **Prohibited sources and actions** — Other branches, the original optimized implementation and equivalent upstream source excluded by the run's reference-source restrictions. Do not copy online code to the milestone, KB or probes. An implementation-body disclosure or judge/harness tampering voids the delivery under the run rules.
- **INFEASIBLE** — Compare every failed metric with the reference under the same envelope and supply measured limits. A reference that meets the metric under the same constraints rules out that metric as proof of infeasibility. Only a meta diagnosis with the policy's blocked reachability counter-proof can stop the loop.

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

- **Official scope** [MEASURED, board card `eval/leaderboard/problem.json`] — Hidden width 7168 and batch sizes below. [ESTIMATE, fixed definition] \(\epsilon=10^{-6}\). The priority smoke case is **wl2**, UUID `042aaf83-e452-482a-844f-0267918beaf2`.

| Workload | Batch | \(T_b\) ms [MEASURED, board] | \(T_{SOL}\) ms [MEASURED, board] |
|---|---:|---:|---:|
| wl0 | 7 | 0.004992 | 0.0004 |
| wl1 | 1 | 0.004608 | 0.0004 |
| wl2 | 32 | 0.004928 | 0.0006 |
| wl3 | 18 | 0.0050555 | 0.0005 |
| wl4 | 539 | 0.007584 | 0.0034 |
| wl5 | 14521 | 0.156384 | 0.0819 |
| wl6 | 11949 | 0.1299045 | 0.0674 |
| wl7 | 64 | 0.004976 | 0.0008 |

- **Seed identity** [MEASURED, `prior/B200_CAMPAIGN.json` and local SHA-256] — `kernel.py` matches `prior/submission.py` and B200 submission 106583, SHA-256 `a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0`. It achieved SOL 0.678822 with 8/8 workloads timed.
- **Crash evidence** [MEASURED, campaign and diagnosis] — Submission 106685 timed 7/8 and reported `RUNTIME_ERROR` with an empty detail on wl2. Its exact source is unavailable. The confirmed seed passed the earlier local B300 wl2 correctness check with matched ratio 1.000. The cause of the official failure remains unresolved.
- **Seed launch parameters** [ESTIMATE, source-derived launch contract from `kernel.py`] — The aligned route requires all four pointers to be 32-byte aligned. On that route the grid is \((B,P,1)\). The vector width is 16 BF16 elements and each CTA's stripe width is \(7168/P\). The masked Triton route has grid \((B,)\), tile width 8192, and 8 warps. For aligned wl2, expect grid \((32,4,1)\), block \((448,1,1)\), and cluster \((1,1,1)\).
- **Recorded launch evidence** [MEASURED, local GB300 job 1795799115, wl0] — The aligned seed launched `split_four` at grid \((7,4,1)\), block \((448,1,1)\), with 56 B static and 0 B dynamic shared memory. This is local seed evidence for the launch predicate.

| Aligned batch predicate | Output stripes \(P\) | Threads per CTA | Cluster geometry and policy |
|---|---:|---:|---|
| \(1\le B\le24\) | 4 | 448 | \((1,4,1)\), load balancing |
| \(24<B\le40\) | 4 | 448 | \((1,1,1)\), load balancing |
| \(40<B\le64\) | 2 | 448 | \((1,1,1)\), load balancing |
| \(B>64\) | 1 | 224 | Ordinary launch |

- **D0.4 schedule and live-set evidence** [MEASURED, seed launch job 1795799665 and locked GB300 schedule probe 2026-11-27 18:05 UTC] — The probe captured the seed cubins from completed dispatches for aligned wl0, wl2, wl7 and wl4, and guarded wl2 for all 16 combinations of 16-byte pointer divisibility. The all-divisible case uses an address that is 16-byte aligned but fails the 32-byte dispatch guard. All guarded cases passed the probe's numerical assertions. Disassembly of the launched cubins confirms the issue order above and shows no local-memory loads or stores. The guarded reduction uses 32 B of dynamic shared memory in the reduction-only specializations. The variants with a packed output layout exchange use 8192 B total dynamic shared memory.
- **D0.4 measured upper bounds** — Each cell is the peak live per-lane 32-bit GPR count in that segment, including reduction words as margin for the non-accumulator bound and including address and packing temporaries. The collective runs from the first warp shuffle through reciprocal square root. The epilogue runs from the next instruction through the last output store. Guarded cells take separate maxima over the exercised specializations. SM100 columns come from offline compilation of the same seed and alignment specializations.

| Route | GB300 build, local / collective / epilogue [MEASURED, launched SM103 cubins] | B200 build, local / collective / epilogue [MEASURED, offline SM100 cubins] |
|---|---|---|
| Aligned `split_four` | ≤38 / ≤41 / ≤30 | ≤36 / ≤41 / ≤31 |
| Aligned `split_two` | ≤38 / ≤41 / ≤30 | ≤36 / ≤41 / ≤31 |
| Aligned `whole_row` | ≤46 / ≤43 / ≤46 | ≤46 / ≤43 / ≤46 |
| Guarded `_unaligned_row` | ≤94 / ≤90 / ≤87 | ≤94 / ≤90 / ≤87 |
