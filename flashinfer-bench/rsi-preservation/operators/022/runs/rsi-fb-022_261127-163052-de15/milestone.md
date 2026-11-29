# RMSNorm milestone

## 0. Problem statement and target

- Normalize each row of a contiguous BF16 input with a shared BF16 feature-weight vector. Scope is the full FlashInfer-track workload group in `eval/leaderboard/problem.json`.
- **Equivalence judge** — The card's definition reference and unmodified SOL correctness and integrity checks. See §5 for the numeric criterion.
- **Hardware** — NVIDIA B200 (SM100) for official scoring. Local GB300 (SM103) supports compilation, smoke, correctness and mechanism verification. The B200 limits in `prior/HARDWARE.md` apply to both.
- **Scoring reference** — B200 `T_b` geometric mean of 0.005995933513232999 ms [MEASURED] from `arch_baseline.json`. The device target is the geometric mean of the board's `T_SOL` readings, approximately 12.15% of the corresponding `T_b` aggregate [MEASURED, derived from the board card].
- **Official score objective** — Mean B200 SOL ≥ 0.818143, the public leader [MEASURED, `prior/B200_CAMPAIGN.json`]. The official mean SOL and the RSI device-time threshold are separate criteria.

target_ms: 0.0007284171 [MEASURED, geomean of the board card's T_SOL]
target_window: device

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, weight, output)` writes the caller-provided BF16 output of the same shape as the input. The input and output have axes `batch_size × hidden_size`. The weight has axis `hidden_size` and applies to every row.
- **Computation** — For row \(r\), the output at feature \(j\) is \(\operatorname{BF16}\big((x_{rj}\,(\operatorname{mean}_{k} x_{rk}^{2}+\epsilon)^{-1/2})\,w_j\big)\). The reference performs the arithmetic in FP32 and casts the final result to BF16. The card fixes \(\epsilon\) in the definition.

## 2. Decision DAG + phase order

- **M0** — D0.1 → D0.2 → M0-gate. Establish the fused row reduction, destination-passing contract and CTA schedule on the complete workload group before choosing a performance lever.
- **Reference evidence** — The board timing baseline in §0 includes no launch-count reading. The launch-count predicate comes from the fused topology in D0.1 and is verified directly on the delivered kernel.

## 3. Decision details

### D0.1 Fused destination-passing row reduction

- **Action** — Use the confirmed seed's single-launch Triton structure to reduce each complete row within one CTA, apply the weight and write the result directly into the supplied destination.
- **Purpose** — Keep the row statistic and its consumer in the same CTA and avoid a separate launch or a global intermediate.
- **Trigger condition** — Start here for the card's contiguous BF16 inputs and nonempty batch sizes. A CTA owns a contiguous row tile, and a partial final tile must preserve the input and destination bounds.
- **Cost** — Input values stay live through the FP32 reduction and scale application, so additional rows per CTA increase the live set. The seed launch parameters are in the Worked Example. Check compiled resource metadata against the B200 limits before benchmarking. The topology uses zero explicit intermediate buffers and zero global scratch bytes [ESTIMATE, derived from private row ownership and direct destination writes]. Triton controls the reduction's internal exchange.
- **Depends on** — None.
- **Intermediate consumption-path ledger** — None. The row statistic is consumed by the same CTA's normalization epilogue, with the FP32 statistic reduced once per row.
- **Topology** — [SYNC: none] [GATHER: none] [PHASE: none]. Row addressing is affine, and each CTA computes and writes its own rows.
- **Verification** — [VERIFY: ncu-direct] Direct kernel count from a CUDA activity trace, as specified in M0 Gate.

### D0.2 Fused CTA issue order and live-set budget

- **Action** — Record and preserve the fused CTA's load-to-use schedule together with the non-accumulator register working-set cap for each segment of every shipped specialization.
- **Purpose** — Preserve the weight load's overlap window with independent CTA work and expose the register pressure of keeping input and weight fragments live across the row reduction.
- **Trigger condition** — Once the D0.1 kernel launches, collect the paired schedule and live-range record on that tree before closing M0. Cover each compiled specialization used by the workload group, including its applicable bounds paths.
- **Cost** — Early weight issue can extend the lifetime of the weight fragments across the reduction. Use the Worked Example's measured caps in live per-thread GPR words. Count addresses and data temporaries and report predicate and uniform registers separately. The seed caps conservatively include the reduction accumulators. If a segment exceeds its cap or spills, first shorten already-consumed fragment lifetimes, then shorten address or conversion temporary lifetimes within the observed issue order. Persistent overflow or spill falsifies the contract at M0.
- **Depends on** — ⇐ D0.1.

| Segment | Issue order and overlap to record | Fragments that may coexist |
|---|---|---|
| Input load and conversion | Record input loads and any early weight load. Identify the independent input unpacking or address work between early weight issue and its first dependent instruction. | Packed or converted input, any early weight fragment and addressing temporaries. |
| Row reduction | Record square accumulation, warp reduction and any CTA exchange. Pair each weight load issued by this point with its first dependent unpack or use and identify the intervening reduction work. Any exchange waits on partials or the completed statistic for the current CTA tile. | Retained input, issued weight fragments, reduction partials and exchange or addressing temporaries. |
| Scale and weight application | Record reciprocal-square-root issue after the corresponding row statistic and the first scale and weight consumers. For any weight load issued here, identify the independent epilogue work before its first consumer. | Retained input, row scales, packed or converted weights, normalized fragments and store addresses. |
| BF16 packing and writeback | Record packing before the matching output store and any remaining epilogue work interleaved with those stores. Each normalized FP32 fragment reaches its last use at its BF16 pack. | Packed output, the operands and temporaries of unfinished fragments, and store addresses. |

- **Verification** — [VERIFY: ncu-direct] Check loaded-kernel resource metadata and spills. Use a GPU probe verdict for the paired schedule and live ranges. Identify the cubin from a synchronized real-workload launch and attach instruction order, dependency boundaries and live-word peaks from that binary. Record runtime overlap when the probe observes it directly. Report intervening independent instructions as a scheduled overlap window and mark elapsed overlap unresolved when the probe cannot time it.

### M0 Gate

- [ ] **Whole-machine smoke certificate** — Before submitting `M0-gate`, obtain a passing smoke probe on the delivered tree. Confirm the kernel lowers and completes a synchronized launch for every workload in the Worked Example.
- [ ] **Correctness** — [VERIFY: correctness] Record a PASS from the card's whole-machine correctness and integrity checks for every workload in the group, using the normal destination-passing entry.
- [ ] **Mechanism-verification line** — [VERIFY: ncu-direct] Require `kernel_count = 1` per nonempty `run` call for each workload [ESTIMATE, one launch for the fused reduction and writeback]. With NCU disabled in `loop.toml`, use a GPU probe to count CUDA kernel activity records in one isolated, warmed-up `run` call per workload. Prepare inputs and destination outside the trace, synchronize at the end of the call and record the observed kernel names and counts with the probe job ID [MEASURED]. Count activity instances, including repeated launches of a single symbol. A missing or extra launch keeps the gate open.
- [ ] **Schedule and live-set conformance** — Require a D0.2 GPU `PROBE PASS` with the job ID and specialization-to-workload mapping [MEASURED]. Check the launched binary for the load-to-use relations in the Worked Example, the corresponding fragment lifetimes, segment peaks at or below the measured caps and zero reported spills [MEASURED, seed probe in Worked Example]. A missing overlap window, a missing segment reading or an over-budget reading keeps the gate open.
- [ ] **Device-time record** — Record the full-group device geomean and its timing basis [MEASURED, gate job], with §0 as board context. M0 closes on correctness and mechanism evidence. Its timing establishes the first student measurement.

**Gate ruling**

| State | Evidence and disposition |
|---|---|
| PASS | Record the observation and job ID on one line [MEASURED]. |
| DEFERRED | Eligible performance metrics require a measured same-resource reference result, measured local nonresponse with an explanation, and a named later gate with a falsification test. This gate has no receiving phase. Structural and correctness lines must pass here. |
| INFEASIBLE | Compare against the reference metric by metric and apply the stop rule in §6. |
| N/A | Remove a line only for structural inapplicability discovered at runtime. All card workloads remain in scope. |

## 4. Known dead ends

| Locus | Evidence | Disposition |
|---|---|---|
| Missing M0 entry | Iteration 0 returned EXHAUSTED before evaluation (`../../run.log`). | D0.1 supplies the entry. Performance attribution awaits a gate reading. |

## 5. Global correctness / performance gate

- **Correctness** — On every workload, preserve the card's destination-passing interface, shapes, dtypes, workload checks and numerical verdict. The SOL judge requires a matched fraction ≥ 0.99 under \(|\Delta| \le 0.01 + 0.01|\mathrm{ref}|\) [MEASURED, judge settings transcribed from `eval/leaderboard.py`]. Preserve its sanity and integrity checks.
- **Mechanism health** — The trace must cover a synchronized call with the real workload tensors. A count above the one-launch contract indicates separate device work within the call. A missing record calls for checking trace capture and the destination write.
- **Timing health** — Preserve the runner's full-group device timing protocol, including the timing-basis label. Use official full-coverage B200 results to judge progress toward §0.

## 6. Rules

- **Delivery** — Deliver D0.1 before the standalone `M0-gate` acceptance row. Build sub-steps use compilation and a local probe and are NEUTRAL until the first whole-machine correctness PASS. After green, use the runner's per-commit measurement and regression rules. For any bundled delivery, join decision IDs with `+` and record the shared resource budgets and knobs. Attribute a revert to the measured bundle and unbundle before retrying under the same conditions.
- **Launch failures** — Smoke each newly mounted high-risk mechanism individually. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle before retrying. If a conservative placeholder is needed in that failure path, record its `[PLACEHOLDER: …]` and `[RESTORED: …]` ledger entries and clear the ledger before gate closure.
- **Evidence** — Label observed readings `[MEASURED]` with their source or probe job and estimates `[ESTIMATE]` with their derivation. Keep the locked runner and official evaluation criteria intact.
- **B200 bounds** — Apply `prior/HARDWARE.md` to every candidate and tuning range. Check compiled metadata under B200 per-CTA and aggregate per-SM ceilings. Apply the documented `FK_TARGET_SMS` clamp when sizing persistent grids, splits or per-SM workspaces. Official B200 evaluation determines score progress and candidate ordering.
- **Allowed sources** — The card, the harness, the supplied seed and provenance files, the hardware KB and public documentation. Keep the supplied seed as the starting source. Reuse other prior code only with a permitting licence. Exclude private reference-source paths listed in `loop.toml`, any oracle body and other submissions' source. Reject copied online code in milestone, KB and probe artifacts. Public material may inform mechanism descriptions and the KB's GPU certification process.
- **INFEASIBLE** — Give a metric-by-metric reference comparison before declaring a gate unreachable. The driver stops only on a meta diagnosis of INFEASIBLE with BLOCKED reachability and an optimistic floor above the target × 1.20 [ESTIMATE, policy threshold]. A reference meeting the line under the same envelope rules out that declaration for the line.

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

- **Card values** — Hidden size 512, epsilon `1e-6` and eight workloads. In card order, batch sizes are `wl0=7`, `wl1=1`, `wl2=32`, `wl3=18`, `wl4=539`, `wl5=14521`, `wl6=11949`, `wl7=64` [MEASURED, workload card values].
- **Seed launch settings** — Source-declared starting settings [ESTIMATE pending the launch probe]. A partial row tile requires bounds masking. The CTA count is the ceiling of batch size divided by rows per CTA.

| Batch size | Rows per CTA | Warps per CTA | Starting stage count |
|---|---:|---:|---:|
| Up to 64 | 1 | 4 | 1 |
| 65–1024 | 4 | 4 | 1 |
| Above 1024 | 8 | 4 | 1 |

- **Seed evidence** — `kernel.py` matches the source hash of official submission 106855. That submission timed 8/8 workloads and scored 0.495198 mean B200 SOL [MEASURED, `prior/B200_CAMPAIGN.json`].

- **D0.2 schedule and live-set reference** — All workloads ran with the locked local GB300 runner in probe `rsi-m0-schedule.ctOuqVPp` on 2026-11-27. The table derives conservative non-accumulator caps from the maximum total live per-thread GPR words in each segment of the cubin used by the synchronized seed launch [MEASURED, launched SM103 binaries and their `nvdisasm` register liveness reports]. Start successive segments at entry, the first square, the first reciprocal square root and the first BF16 pack. End the final segment at the last output store. All specializations reported zero spills [MEASURED, same probe]. The issue relations identify scheduled overlap windows. The probe did not resolve elapsed overlap.

| Workloads | Observed weight load-to-use schedule | Input load and conversion | Row reduction | Scale and weight application | BF16 packing and writeback |
|---|---|---:|---:|---:|---:|
| wl0, wl1, wl2, wl3, wl7 | Weight issues during square accumulation. The remaining reduction and CTA exchange precede its first unpack. The exchange makes warp partials visible at the first barrier and the row sum visible at the second, within the current CTA tile. | 10 | 14 | 13 | 7 |
| wl4 | The early weight load precedes reduction and is first unpacked after reciprocal-square-root issue. The late weight load precedes independent use of the early weight fragment and output address work before its first unpack. | 23 | 30 | 30 | 26 |
| wl5, wl6 | One weight load precedes square accumulation and the other issues during it. The remaining square accumulation and warp reduction precede either weight's first unpack. | 37 | 53 | 53 | 50 |
