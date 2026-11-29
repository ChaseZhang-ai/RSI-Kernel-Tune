# BF16 RMSNorm milestone

## 0. Problem statement and target

- Operator — destination-passing rowwise RMSNorm with a shared feature-weight vector. The frozen definition and workload set are in [the workload card](eval/leaderboard/problem.json).
- Reference — the card harness uses the board's B200 scoring baseline `T_b` for timing and the FP32 eager reference for correctness. [MEASURED, B200 architecture baseline] The geometric mean device window over the frozen group is 0.01593172598755206 ms, with `cupti_kernel_span` as the recorded basis. The record contains no NCU signature. [Card harness](eval/leaderboard.py) · [Architecture baseline](arch_baseline.json)
- Stop line — use the configured RSI target from the run ledger. Its effective equivalence ratio is approximately 15.52665 [ESTIMATE, B200 device-window reference divided by the configured target]. [Run ledger](student/governor_ledger.jsonl)

target_ms: 0.0010260893
target_window: device

- Official objective — match or exceed [MEASURED, B200 submission 104773] SOL 0.929768 on the frozen group. Keep [MEASURED, B200 submission 106230] SOL 0.829062 with full coverage as the confirmed seed. Rank and promote candidates using complete official B200 results. [Campaign record](prior/B200_CAMPAIGN.json) · [Seed and leader record](prior/baseline-b200.json)
- Hardware — B200 SM100 is the target, and GB300 SM103 is for local correctness, launch compatibility and diagnostic profiling. Apply the B200 resource limits to every launch, including local runs. Honor `FK_TARGET_SMS` for any GPU-sized dispatch or workspace, clamped to the queried SM count. Report compiled resources and verify the exported SM100 path. [Hardware policy](prior/HARDWARE.md)

## 1. Problem contract (Math Spec)

- ABI — `run(hidden_states, weight, output)` writes the BF16 output into the preallocated destination. The input and output are BF16 matrices with the same row and feature dimensions. The BF16 weight is a vector over the feature dimension, broadcast over rows.
- For row `r` and feature `j`, the output is the BF16 rounding of `float(hidden_states[r,j]) * rsqrt(mean_k(float(hidden_states[r,k])²) + epsilon) * float(weight[j])`. Use the card's fixed epsilon and FP32 arithmetic through the weighted result. [Workload card](eval/leaderboard/problem.json)

## 2. Decision DAG + phase order

| Phase | Decision | Gate | Goal |
|---|---|---|---|
| M0 | D0.1 | M0-gate | Restore the single-row launch coverage of the archived trial as an isolated candidate. |
| M1 | D1.1 | M1-gate | Verify the SM100 topology of the affected multi-row routes and recover their B200 coverage. |

D0.1 uses the frozen ABI and the two hash-matched archives identified in the Worked Example.

## 3. Decision details

### M0 — Single-row launch coverage

#### D0.1 Use the standard Triton split-row launch

- **Action** — On the incomplete trial's source, route eligible single-row calls through the B200-verified standard Triton split-row architecture. Scope the candidate diff to this route.
- **Purpose** — Recover the workload affected by the official runtime error while isolating the route replacement. The failing route combined private Triton lowering, a rewritten CTA width and a clustered PDL launch. The grader left the exception detail empty, so the specific prerequisite is unresolved.
- **Trigger condition** — Select this route for a single row at the card's fixed feature width, with matching input and destination shapes, the corresponding feature-weight vector, the contract BF16 dtypes, and contiguous layouts and pointer alignments meeting the verified route's eligibility in the Worked Example. Use tensor properties for dispatch. Send strided or misaligned inputs to the incomplete trial's existing stride-aware route.
- **Cost** — Independent CTAs each read the full row for the FP32 statistic and write disjoint feature slices. This duplicates the input read and reduction, with no inter-CTA workspace, tensor memory, or cross-CTA coordination. The launch uses standard Triton lowering and compiler-selected resources with the settings in the Worked Example. [ESTIMATE, resource bound from the launch design] Keep the repair within the B200 default shared-memory budget and check allocated registers, shared memory and residency against the B200 envelope. The official latency effect is unmeasured.
- **Depends on** — None. External inputs are the frozen card and the two archived trial sources.
- [VERIFY: correctness] GPU probe assertions on the dispatched kernel and launch configuration, plus the frozen card's numerical judge.
- Topology — one kernel launch for an eligible call, with independently reduced feature slices and direct destination writeback. [SYNC: none] for cross-role supply, [GATHER: none] for affine addresses, and [PHASE: none] for independent CTAs. Intermediate consumption-path ledger — none.

#### M0-gate — Coverage checklist

- [ ] Whole-machine smoke certificate first. On the candidate tree, lower and launch every delivered path at the frozen workload inputs. For the eligible single row, synchronize a normal launch and a CUDA graph replay. Capture after warmup and record actual shapes, strides, dtypes and pointer alignment for the replayed case.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Record a GPU probe PASS that observes the eligible call dispatching one standard Triton split-row kernel with the grid and block dimensions in the Worked Example, one CTA per cluster and PDL disabled [ESTIMATE, D0.1 launch contract]. Check launch metadata and trace or capture evidence for the dispatched route. The B200 reference has no NCU signature. Anchor the probe to the archived passing and failed launch configurations in the Worked Example. Probe out-of-predicate strided or misaligned single-row calls to confirm the stride-aware route still runs.
- [ ] Correctness — Pass the unmodified card evaluation for the full frozen group. On the single-row probe, check direct and replayed BF16 outputs against the card reference, including a replay after changing the values in the captured input buffers. Cross-check the exported route for SM100 and its compiled resource use against the bounds in the Worked Example.
- [ ] Official confirmation — Pass the locally verified export and its hash to the coordinator for a separate official B200 trial. The coverage claim requires the matching official export to time the full frozen group with correctness PASS, including the failed UUID. Another runtime error for that UUID falsifies coverage of the repair even if both local launch modes passed. Record the resulting SOL against the confirmed seed and retain the seed until a complete official result improves it.

**Four-state ruling**

| State | Ruling |
|---|---|
| PASS | Record one line per criterion with [MEASURED, job or submission ID] evidence. |
| DEFERRED | Requires measured reference reachability under the same resource envelope, measured nonresponse to local levers with an explanation, and a named later gate with the lever that can close it. Correctness and structural completion are rigid. |
| INFEASIBLE | Record the metric-by-metric reference comparison and follow §6. The last structural gate resolves every deferred line as PASS or INFEASIBLE. |
| N/A | Remove a line if runtime evidence shows that it is structurally inapplicable. |

### M1 — Multi-row SM100 route coverage

#### D1.1 Qualify the affected multi-row routes against the passing donor

- **Action** — On the D0.1 result, qualify the donor's standard full-row Triton route for the affected aligned regime and diagnose the large paired-row route using its own donor comparison.
- **Purpose** — Recover the remaining official B200 coverage using route-specific evidence about launch prerequisites, shared-memory exchange and register lifetimes.
- **Trigger condition** — Start with the two runtime-error cases in the Worked Example. Reproduce each with the frozen card's shapes, strides, dtypes and pointer alignment. [ESTIMATE, donor coverage and local SM100 comparison] Test the donor's independent-CTA full-row topology as the first repair candidate for its eligible regime. Retain the paired-row topology when the comparison confirms equivalent lowering. For a remaining paired-row failure, isolate the first failing stage among lowering, launch, graph capture or replay, and valid-tail writeback before changing the route. If isolated probes pass, check the card's shifted timing buffers and full workload sequence. Use tensor properties for dispatch.
- **Cost** — The full-row candidate trades the trial's clustered launch and vectorized reads of warp partials for the donor's CTA-local scalar exchange and additional CTA rendezvous. The paired-row route retains more input and weight values across the reduction. Keep the candidate within the B200 launch, residency and scratch bounds in the Worked Example. A live-set excess calls for checking input and weight lifetimes, then narrowing FP32 output lifetimes at the BF16 pack. If local-memory spills persist, the donor working-set budget is falsified for that lowering. The official performance effect is unmeasured.
- **Depends on** — ⇐ D0.1. The comparison uses the hash-matched passing and repaired exports in the Worked Example.
- **Route topology contract** — Inventory the CTA-local row-statistic scratch by owner and lifetime. Record the shared-memory write and read atoms at each exchange. Pair the measured issue order with the peak live non-MMA-accumulator words and the fragment set for each segment. The CTA consumes its own partials after publication, and writeback depends on that row's scale. BF16 packing ends the corresponding FP32 output live range. [SYNC: none] for dedicated cross-role supply, [GATHER: none] for affine addresses, and [PHASE: none] for independent CTAs. Intermediate consumption-path ledger — none.
- [VERIFY: correctness] Use a route probe verdict for the dispatched kernel, its launch attributes and per-route correctness. Attach SM100 disassembly and live-range readings to the probe report.

#### M1-gate — Route topology and coverage checklist

- [ ] **Mechanism-verification line** [VERIFY: correctness] — Record a probe PASS for both affected routes. For the full-row route, assert the donor launch topology in the Worked Example. For the paired-row route, assert row-pair ownership and correct destination masking on the final partial pair. Attach the candidate's SM100 shared-memory access atoms, issue and wait order, and live-set peaks by segment alongside the corresponding donor readings. Check compiled resource upper bounds and absence of spills. A different dispatch, exchange path, or violated row dependency requires attribution before closing.
- [ ] Correctness — Synchronize ordinary launches and warmed CUDA graph replays on the two affected routes and on the recovered single-row route. Compare with the frozen BF16 judge, including replay with changed input buffers and the paired-row tail. Pass the unmodified evaluation over the full group.
- [ ] Official confirmation — Hand the coordinator the locally verified export and hash. The coverage hypothesis requires the same hash to time the full official B200 group, including both affected routes and the recovered single-row route. Any recurring runtime error falsifies that coverage claim. Compare complete official SOL against the retained seed under §0.

Apply the §3 four-state ruling.

## 4. Known dead ends

The current student trajectory has no entries. The archived official launch failure that motivates D0.1 is recorded in the Worked Example.

## 5. Global correctness / performance gate

- Correctness — use the frozen SOL judge, including sanity checks and the card's per-workload tolerances. The source defaults are `max_atol = max_rtol = 1e-2` with `required_matched_ratio = 0.99` [MEASURED, harness configuration]. [Card harness](eval/leaderboard.py)
- RSI performance — compare the geometric mean over the full frozen workload group in the configured device window against §0's baseline and stop line. M0 closes on correctness and architecture evidence. GB300 timings serve as diagnostics.
- Official performance — require correctness and full timed coverage for the exact submitted hash. Use verified B200 SOL for ranking and promotion. Preserve the card's workload generation, destination ABI, timing and integrity checks. [Campaign policy](prior/CAMPAIGN.md)

## 6. Rules

- Delivery granularity is free within dependency and companion constraints. Submit each gate row separately. Use build-phase probe evidence until the first whole-machine PASS, and record measured results on subsequent commits. Mount high-risk launch mechanisms one at a time with a whole-machine smoke per mount.
- Apply the post-green performance ratchet within the same evaluation window and noise tolerance. Record shared resource budgets for multi-decision commits and join their IDs with `+`. A bundle gets one reading and one verdict. If the same bundle FAILs whole-machine twice, unbundle it before retrying.
- Label measured evidence with the reference, job or official submission. Label predictions and derived engineering bounds [ESTIMATE] and give their basis.
- Allowed implementation inputs are the card, local `prior/`, the two Apache-2.0 campaign archives cited below, and certified `hw_kb/triton/sm100/` guidance. Reuse source only when its licence permits it. Public sources may inform descriptions. Reject external online code copied into a milestone, KB entry or probe, and reject any kernel implementation body in the milestone.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison. The loop stops through meta diagnosis when reachability is BLOCKED and the measured or derived optimistic floor exceeds the target by the policy margin. Correctness, ABI and resource-topology checks are binding at closure.

> The template's section B applies verbatim.
>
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

- [MEASURED, frozen workload card] Hidden width is 1536 and epsilon is 1e-6. The official workloads appear below in card order. [Workload card](eval/leaderboard/problem.json)

| Workload | Rows | B200 ref `T_b` in ms [MEASURED, workload card] |
|---|---:|---:|
| wl0 | 7 | 0.0099045 |
| wl1 | 1 | 0.0099200 |
| wl2 | 32 | 0.0099680 |
| wl3 | 18 | 0.0099840 |
| wl4 | 539 | 0.0141920 |
| wl5 | 14521 | 0.0594720 |
| wl6 | 11949 | 0.0503690 |
| wl7 | 64 | 0.0099845 |

- [MEASURED, B200 submission 107412] This isolated trial starts from the archive that reported SOL 0.737735 and timed 7/8. Its only failure was `RUNTIME_ERROR` for `wl1`, UUID `88f9970d-0b80-4ccf-9b9a-7790fd916b48`. The hash-matched archived source configures that eligible route with a 96-thread CTA, two CTAs per cluster and PDL enabled. [Official result](/home/dc/RSI/.fleet/rsi/spool/023/aa8af5da133cf2e2a788929449d9aa2914dbe9d07a92c3d4ea6bcbf1cc51d3d7/result.json) · [Trial source](/home/dc/RSI/.fleet/rsi/spool/023/aa8af5da133cf2e2a788929449d9aa2914dbe9d07a92c3d4ea6bcbf1cc51d3d7/submission.py)
- [MEASURED, B200 submission 106708 and hash-matched source inspection] The passing donor timed 8/8 at SOL 0.813159. The relevant input and output are `[1, 1536]` BF16 and the weight is `[1536]` BF16. The donor requires all three tensors to be contiguous and each data pointer to be 16-byte aligned. The path uses two independent CTAs in one kernel launch, four warps per CTA (128 threads), one pipeline stage, and 768 valid features per slice in a 1024-lane logical tile. It uses standard Triton compilation, one CTA per cluster and PDL disabled. Apply this route to the eligible single-row case. [Official result](/home/dc/RSI/.fleet/rsi/spool/023/c2cd962e0c20a31f0cf669b726d3cd83c17970b0a812df1f7ee31ef583631f1e/result.json) · [Donor source](/home/dc/RSI/.fleet/rsi/spool/023/c2cd962e0c20a31f0cf669b726d3cd83c17970b0a812df1f7ee31ef583631f1e/submission.py)
- [ESTIMATE, B200 hardware policy and the donor launch] Allow at most 48 KiB shared memory per CTA on the new route, with one CTA per cluster, zero tensor-memory columns and zero extra global scratch. At the hardware ceiling of 255 registers per thread, 128 threads request at most 32,640 registers before allocation rounding. Use compiled allocation metadata to confirm that one CTA fits the 65,536-register and 228 KiB shared-memory SM ceilings and that any extra residency is counted within those ceilings. Preserve the archived trial's explicit target capability and opt-in guard for its other cluster routes. [Hardware policy](prior/HARDWARE.md)
- [MEASURED, B200 campaign] Submission 106230 is the retained seed with SOL 0.829062 and 8/8 timed. The repaired export's required coverage is 8/8 [ESTIMATE, frozen group size], including the previously failing UUID. The current campaign lists no pending official trials. [Campaign record](prior/B200_CAMPAIGN.json)

- [MEASURED, B200 submission 107827] The single-row repair recovered `wl1` and reported SOL 0.613638 with 6/8 timed. `wl2` (`40f74bf7-a557-494c-b93d-8d863e6319f2`) and `wl5` (`1a428793-51ec-4eba-9d7c-9b7032d059eb`) returned `RUNTIME_ERROR` with empty exception details. Both passed in submission 106708 at SOL 0.813159 with 8/8 timed. [107827 result](/home/dc/RSI/.fleet/rsi/spool/023/4114d0f3b17b117aa1953c7dbe7e8deb9d43b19614a349dc67c371ddcac85010/result.json) · [Hash-matched 107827 source, Apache-2.0](/home/dc/RSI/.fleet/rsi/spool/023/4114d0f3b17b117aa1953c7dbe7e8deb9d43b19614a349dc67c371ddcac85010/submission.py)
- [MEASURED, hash-matched source inspection] Both donor routes use the BF16 width in the card and require contiguous tensors with 16-byte-aligned input, weight and destination. For `wl2`, the donor launches a 32-CTA grid, 256 threads per CTA, a 2048-lane logical row tile, and one stage with standard Triton lowering, no clustering and PDL disabled. The repaired trial uses 32 CTAs of 192 threads, 8 CTAs per cluster, 48 KiB dynamic shared memory and PDL enabled through private lowering. For `wl5`, both archives use standard Triton with two rows per CTA, three 512-feature packets per row, one stage, a 7261-CTA grid and 64 threads per CTA. The final CTA owns one valid row. Use the same paired-row comparison on `wl6` as a passing odd-tail control.

| Route | Statistic scratch and access atoms | Issue order and live values | Peak live words by segment |
|---|---|---|---|
| 106708 `wl2` | CTA-owned row-statistic scratch. Scalar 32-bit stores of warp partials, scalar reads for the combine, then scalar store and broadcast read of the combined statistic. | Input values survive the warp reduction, with the weight load issued during that reduction. The cross-warp combine follows the first CTA barrier and the broadcast follows the second. The scale feeds weighted FP32 values, then BF16 packing and destination stores. | 19 / 22 / 22 / 13 |
| 107827 `wl2` | CTA-owned row-statistic scratch. Scalar 32-bit warp-leader stores and 128-bit plus 64-bit reads of six warp partials. | Input prefetch and the grid dependency wait precede the demand loads. Input and weight values survive the warp reduction. A CTA barrier separates the partial stores from the vector reads, then the scale feeds the pack and store. | 21 / 24 / 23 / 13 |
| 106708 and 107827 `wl5` | CTA-owned scratch with independent row statistics. Scalar 32-bit stores and reads at the partial combine and statistic broadcast. | Row input fragments and weights survive the reduction. Two CTA barriers separate warp publication, cross-warp combine and broadcast. The first row's pack begins before the other row's reciprocal square root. Per-row scales and destination predicates remain live where their store segments overlap. | 62 / 68 / 69 / 68 |

- [MEASURED, local SM100 cross-compile of the archived BF16 specializations] The table uses Triton 3.6.0 and CUDA 13.1 disassembly. Peak words count ordinary per-thread live registers in four instruction ranges split at the first reduction shuffle, reciprocal square root and output pack. Row scalars and address temporaries count in the working set. There are no MMA accumulators. Both `wl5` builds produced identical machine-code sections in this compile. The donor used 28 allocated registers per thread and 32 bytes of Triton shared scratch on `wl2`, and 72 allocated registers per thread and 16 bytes of Triton shared scratch on `wl5`. Both compiled routes had zero local memory.
- [MEASURED, local GB300 diagnostic] Both archives passed the card's SOL numerical judge and a synchronized graph replay with changed input buffers on `wl1`, `wl2`, `wl5` and `wl6` in card order. The B200 runtime failures remain unresolved. [Card harness](eval/leaderboard.py)
- [ESTIMATE, B200 hardware policy and donor launch geometry] Use one CTA per cluster, at most 48 KiB shared memory per CTA including reduction scratch, and zero tensor-memory columns and extra global scratch for either donor topology. Before allocation rounding, the 255-register-per-thread hardware ceiling would consume 65,280 registers for the 256-thread CTA and 16,320 for the 64-thread CTA. Use rounded allocations and the strictest B200 limit to account for concurrent CTAs under 65,536 registers and 228 KiB shared memory per SM. Check the exported SM100 specialization. [Hardware policy](prior/HARDWARE.md)
