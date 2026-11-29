# rsi-fb-026 milestone

## 0. Problem statement and target

target_ms: 0.001858118
target_window: device

- **Operator** — FlashInfer row-wise RMS normalization with a shared weight vector. The fixed width and complete workload set are in the Worked Example.
- **Timing reference** — [MEASURED] The configured B200 architecture reference is the SOL-ExecBench board baseline `T_b`, 0.02049079642723441 ms geometric mean over the card group, with `cupti_kernel_span` as the recorded window basis in `arch_baseline.json`. The device stop threshold above comes from `student/governor_ledger.jsonl`. [ESTIMATE] The reference divided by the configured threshold gives an effective equivalence ratio of approximately 11.0277. The board reference has no recorded NCU signature in this run.
- **Evaluation** — `eval/bench.py` and `eval/leaderboard/problem.json` define the workload group. The eager definition in the card is the correctness reference. `eval/ncu_run.py` is the optional diagnostic path, with NCU unavailable in the current run configuration.
- **Official B200 objective** — [MEASURED] Reach SOL ≥ 0.937995, public submission 104798. Campaign best 106095 scored 0.788612 with full coverage. The checked-in seed matches submission 106239, which scored 0.778375 with full coverage. The official score and RSI device stop threshold are different readings.
- **Hardware** — `prior/HARDWARE.md` specifies the B200 SM100/SM100a envelope at 148 SMs and local B300 SM103 for correctness, compilation and diagnostics. Normalize same-path capacity to B200 = 1.0. The precision path is BF16 storage and FP32 scalar/reduction arithmetic. MMA, packed or native INT4, and NVFP4 are absent.

## 1. Problem contract (Math Spec)

- **Interface** — `run(hidden_states, weight, output)` writes the preallocated destination in place. Preserve the card's inputs and destination-passing ABI.
- **Tensors** — `hidden_states` and `output` are BF16 row-major matrices of shape `(B, H)`. `weight` is a contiguous BF16 vector of length `H`, broadcast across rows.
- **Result** — For each row, take the mean of squared FP32 activation values across all columns, add the card's epsilon, and take the reciprocal square root. Multiply each FP32 activation by this row scale and its FP32 column weight, then cast the result to BF16. Every output element belongs to its original row and column.

## 2. Decision DAG + phase order

| Phase | Goal | Decision and closing row |
| --- | --- | --- |
| M0 | Establish the verified dispatch and its full-workload checkpoint. | D0.1 → M0-gate |
| M1 | Isolate a launch-width change within the segmented path. | D1.1 ⇐ D0.1, then M1-gate |

## 3. Decision details

### D0.1 Establish the verified dispatch [VERIFY: ncu-direct]

- **Action** — Adopt the checked-in seed's three batch regimes, using replicated row statistics with disjoint output spans for small batches, one whole-row CTA per row for medium batches, and one segmented CTA per row for large batches, with starting launch values in the Worked Example.
- **Purpose** — Preserve the working SM100 launch for every card workload and establish a control for tuning the segmented path independently.
- **Trigger condition** — Start with this decision when the lineage has no evaluated checkpoint. [MEASURED] Seed 106239 timed the full group. Submission 107657 reported `RUNTIME_ERROR` for the small-batch workload identified in the Worked Example. Smoke that case on the preserved small dispatch before the full gate. Record the existing seed contract without rewriting the matching implementation.
- **Cost** — Small CTAs duplicate the full-row statistic and trade redundant reads and reduction work for grid parallelism. Medium CTAs carry the padded whole-row values. Large CTAs retain BF16 activation segments across a single FP32 row reduction and stream each weight segment into the epilogue. This retains a register live set through the reduction and avoids a global intermediate.
- **Depends on** — None.

**Resource topology**

| Item | Contract and verification basis |
| --- | --- |
| Work ownership and ABI | One kernel launch per call, row-local normalization, exclusive output ownership, and no global workspace. The launch probe checks the seed-derived launch signature in the Worked Example. A mismatched grid, block, or launch count falsifies dispatch conformance. |
| Intermediate consumption-path ledger | None. The FP32 row statistic stays CTA-local and feeds the output calculation. |
| Shared-memory inventory and supply | No explicit exchange or staging buffers. Account for compiler-generated intra-CTA reduction scratch from metadata. There is no producer/consumer pipeline, cluster, or TMEM allocation. |
| Register live set | The segmented path keeps activation values in BF16 through the row reduction. FP32 partial sums and the epilogue's active segment are the working set. Use compiler allocation and spill diagnostics to check the fit within the B200 envelope. |
| Orchestration | [SYNC: none] [GATHER: none] [PHASE: none]. The kernel has a CTA-local reduction and computed addresses. |

### M0 Gate

- [ ] **M0-gate entry** — Obtain a whole-machine GPU smoke certificate by lowering and launching the actual seed dispatch at every card shape. Synchronize each call and record the verdict with `max_diff=n/a`.
- [ ] **Correctness** [VERIFY: correctness] — Run the full card on the accepted tree and require all workloads to pass the definition judge and integrity checks in §5. Record the device-window group measurement. M0 closes on correctness and architecture conformance.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — With NCU unavailable, use a GPU launch probe to read the actual kernel count, branch identity, grid and block dimensions. Match the seed-derived signature exactly for every workload [ESTIMATE], including the replicated path's second grid axis and the single-axis grids of the other paths. Report the observed values with the job ID and confirm the B200 resource bounds. The seed launch configuration is the basis for this signature because the board reference provides no launch counters.

### D1.1 Evaluate segmented-path launch width

- **Action** — A/B the Worked Example warp-count pair on the existing large-batch segmented kernel as a separate candidate commit, holding the segment tile, row ownership, precision, cache choices, weight-load schedule, and other dispatch paths fixed.
- **Purpose** — Test whether fewer threads per CTA can raise effective CTA residency and sustain more load/store issue on the large workloads within the B200 envelope.
- **Trigger condition** — After M0-gate passes, use the two weakest workloads in campaign-best submission 106095 to prioritize the test. [MEASURED] The latest completed submission 107810 scored 0.756158 with full coverage after advancing weight loads. This trial varies the launch configuration alone. The campaign lists no pending trial for this change.
- **Cost** — [ESTIMATE] Halving the thread count doubles logical segment lanes per thread. Extra registers, spills, or lower effective resident warp count can erase any CTA-residency gain. Compare compiled SM100 resource metadata for both settings, with local SM103 data for diagnosis. The residency hypothesis is falsified if the B200 resource model shows no higher attainable CTA residency. An official result with incomplete coverage or no full-score gain over the seed falsifies the performance case for this candidate.
- **Depends on** — ⇐ D0.1.

### M1 Gate

- [ ] **M1-gate correctness** [VERIFY: correctness] — Require the unchanged full card and integrity checks on the candidate, with the M0 small-path coverage intact. Hand off the distinct correctness-tested commit for official evaluation through the coordinator and keep its SHA available across any local watermark revert.
- [ ] **Mechanism-verification line** — Require a GPU launch probe to report the compiled `num_warps` and actual block dimensions for both settings, with the predicted decrease in the Worked Example [ESTIMATE]. Require identical grids and dispatch for the control paths. Report registers, scratch, and spills with the probe evidence. Attribution of any B200 gain to residency also requires a higher B200 residency bound from the compiled budgets.
- [ ] **Performance** — Require official B200 full coverage and an improvement over the [MEASURED] 0.778375 SOL control from 106239 for the variant to pass. Report the two priority workloads against the same card board reference and the full score against the [MEASURED] 0.788612 campaign best from 106095. Promote the candidate as campaign best only if it exceeds the best verified full score. Record the gate's device span against the board baseline for the RSI ledger. Use local B300 results for correctness and diagnosis.

**Gate rulings for each phase**

- **PASS** — Record one line per met criterion as `PASS: <criterion> [MEASURED, job N] <reading>` using the official submission ID for board evidence. A performance PASS with a missed mechanism line requires attribution before closure.
- **DEFERRED** — After measured failed attempts, document a reference that meets the line within the same resource envelope, a measured lack of response to the phase's levers with a mechanism explanation, and a named later gate with a falsifiable receiving decision. The last structural gate resolves every deferred line as PASS or INFEASIBLE.
- **INFEASIBLE** — Supply the metric-by-metric reference comparison and follow the Rules. A losing A/B falsifies its candidate at that setting and preserves the measured control.
- **N/A** — Remove a line only when runtime evidence establishes structural inapplicability. Correctness and architecture conformance are rigid and stay at their own gate.

## 4. Known dead ends

- The current lineage has no evaluated decision or KEEP/REVERT row. Campaign evidence for distinct previous variants is in `prior/B200_CAMPAIGN.json`. The regression workload for 107657 is specified in the Worked Example.

## 5. Global correctness / performance gate

- **Correctness** — Judge all card workloads against the definition under SOL-ExecBench tolerances from `eval/leaderboard.py` and the unchanged card. Use the original inputs, dtypes, layouts, randomization and integrity checks.
- **Mechanism health** — For launch mismatches, check batch regime, output span coverage, and compiled launch dimensions. For a segmented launch-width miss, check effective register allocation, reduction scratch, spilling and the resulting residency bound before attributing it to memory throughput.
- **RSI performance** — Use the geometric mean over the full workload group in the `device` window, with the card's CUPTI kernel-span basis and §0's configured threshold. Preserve the timing protocol and preallocated output.
- **Official performance** — Rank full-coverage candidates by official B200 SOL. Preserve the strongest verified artifact while the coordinator evaluates additional candidates. A B300 reading supplies no official B200 score.

## 6. Rules

- **Delivery** — Commit the decision and its gate row separately. Record the build probe and use the driver's NEUTRAL semantics if the lineage is still in build. After correctness passes, record one measurement per committed decision or reuse the same tree's eligible KEEP reading. Use the ledger for shared knobs and budgets when bundling, with all delivery IDs joined by `+`. Keep the performance watermark outside declared companion-group intermediate steps, subject to measurement noise.
- **Failure path** — Smoke each newly mounted high-risk runtime mechanism separately. If the same multi-decision bundle FAILs twice, unbundle before retrying. If a downgrade is required after those failures, use the `[PLACEHOLDER: D<x>.<y> → <real form>]` ledger and clear it with `[RESTORED: D<x>.<y>]` before gate closure.
- **Evidence** — Label readings `[MEASURED]` with their reference, job, or submission. Label derived expectations `[ESTIMATE]` with their basis. Use the card and hardware policy for exact contract constants and resource limits.
- **Source boundary** — Read the current workspace's seed, card and harness, `prior/` and the approved hardware KB. Consult public material permitted by the harness and record license provenance for any permitted reuse of a local prior. Oracle source, hidden reference implementations and other solution branches are forbidden reading. Reject copied online code, oracle transcriptions and protected harness edits.
- **B200 bounds** — Apply `prior/HARDWARE.md` to every candidate, including on B300. Bound concurrently resident allocations, account for runtime and harness HBM, and keep an SM100-compatible export. For any SM-scaled scheduling or workspace use the queried SM count clamped by `FK_TARGET_SMS` when set. The ordinary row grid is a work count and may run in waves.
- **INFEASIBLE** — Compare each failed metric with the reference and document measured attempts and the resource limits. A reference that meets the line under the same limits rules out this disposition. Only meta diagnosis `cause_class: INFEASIBLE` can stop the loop, with BLOCKED reachability and an optimistic floor above the policy threshold.

### B. Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

**Card constants** — `H = 7168` and epsilon `1e-6`, per `eval/leaderboard/problem.json`. The default card judge requires at least `0.99` of elements to satisfy `abs(error) <= 0.01 + 0.01 * abs(reference)`, with tensor sanity and integrity checks per `eval/leaderboard.py`.

**D0.1 starting geometry** — [ESTIMATE] Launch predicates derived from the checked-in `kernel.py` matching 106239. Each call launches one kernel. Small applies for `B <= 64` and uses an 8,192-element padded row reduction, a grid of `(B, parts)` and disjoint spans of `H / parts`. Medium applies for `64 < B < 1024` and uses an 8,192-element padded tile. Large applies for `B >= 1024` and uses 1,024-element tiles with `H / 1024 = 7` segments.

| Workload | Batch | Path | Parts | Grid | Warps / threads per CTA |
| --- | ---: | --- | ---: | --- | --- |
| wl0 | 7 | Small | 7 | (7, 7) | 16 / 512 |
| wl1 | 1 | Small | 14 | (1, 14) | 16 / 512 |
| wl2 | 32 | Small | 4 | (32, 4) | 16 / 512 |
| wl3 | 18 | Small | 4 | (18, 4) | 16 / 512 |
| wl4 | 539 | Medium | — | (539,) | 8 / 256 |
| wl5 | 14521 | Large | — | (14521,) | 4 / 128 |
| wl6 | 11949 | Large | — | (11949,) | 4 / 128 |
| wl7 | 64 | Small | 2 | (64, 2) | 16 / 512 |

- [MEASURED] **Coverage regression** — 107657 timed 7/8 and failed wl0, batch 7, UUID `98773f58-2d55-497d-a79d-df0bca20e369`. Reproduce using the card's random BF16 tensors, row-major strides and normal allocator/alignment. The seed's batch-7 path passed in 106239. Preserve it through the A/B.
- [MEASURED] **B200 priority workloads** — In 106095, wl6 (11949) scored 0.727877 and wl5 (14521) scored 0.738449, the two lowest scores in that full submission.
- [ESTIMATE] **D1.1 launch change** — Trial `num_warps=2` (64 threads) against the seed's `num_warps=4` (128 threads), a 50% block-width reduction on the large path only. The B200 thread/warp ceilings alone allow at most 32 versus 16 resident CTAs per SM. Use the strictest cap after accounting for register and shared-memory allocation granularity, compiler allocations and hardware residency. For the segmented trial, use the default 48 KiB shared-memory ceiling per CTA and the 228 KiB aggregate SM cap, 65,536 registers per SM with at most 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM. This path uses no TMEM or cluster resources. For the largest case, the BF16 inputs and destination occupy 416,360,448 bytes (`2H(2B+1)`), before harness/runtime allocations under the 180,000,000,000-byte B200 budget.
