# rsi-fb-018 milestone

## 0. Problem statement and target

```text
target_ms: 0.0008546855
target_window: device
```

- Implement paged multi-head latent attention decode in Triton using the frozen destination-passing contract and the full workload group in `eval/leaderboard/problem.json`.
- [MEASURED] The reference anchor is the official B200 board's matched-window `T_b` geomean, 0.39674568938812643 ms (`arch_baseline.json`). The configured device stop in `task.toml` is the rounded geomean of the matching card's `T_SOL` values. Use the frozen single-call, cold-L2 device span. The mean official SOL is a separate aggregate.
- [MEASURED] The official B200 SOL objective is to reach the public leader at 0.994987 with full coverage. Submission 107617 scored 0.942347 with full coverage and is the dispatch coverage control (`prior/B200_CAMPAIGN.json`). The workspace seed hash matches that submission.
- Hardware envelope ([ESTIMATE] design bounds from the supplied B200 hardware policy). Target SM100 on B200. Use SM103 on GB300 for local launch, correctness and diagnosis, and cross-compile the exported Triton specializations for SM100. Budget at most 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB per SM. The per-SM limits are 65,536 registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns. Per CTA allow at most 1,024 threads and per thread at most 255 registers. Include all simultaneously resident allocations and account for compiler allocation granularity. Any cluster is limited to 8 CTAs unless SM100 support and opt-in are established. Keep total HBM use below 180,000,000,000 bytes including harness, framework and native allocations, with runtime headroom. Clamp `FK_TARGET_SMS` to the queried SM count for SM-count-derived grids, split heuristics and workspaces. Use the queried count when the override is absent. The supplied B200 local override is 148. Normalize operation-specific capacity estimates to B200 = 1.0 and cap them by the smaller verified capacity.

## 1. Problem contract (Math Spec)

- Each query row reads the page IDs in its half-open CSR interval. For each query head and selected page, the scaled logit is `sm_scale · (q_nope · ckv + q_pe · kpe)`, where the inner products contract the corresponding feature axes.
- The output is the softmax-weighted sum of the selected compressed KV vectors. The LSE is the base-two log of the sum of the exponentiated scaled logits. An empty row writes a zero output and negative-infinite LSE.
- Inputs are BF16 query and cache tensors, INT32 CSR offsets and indices, and the scale. The preallocated output is BF16 and LSE is FP32. The frozen card specifies axis extents and correctness settings.

## 2. Decision DAG + phase order

| Phase | Goal | Decision | Closing gate |
|---|---|---|---|
| M0 | Establish a runnable, shape-safe split-KV dispatch contract before scoring a specialized route | D0.1 (root) | M0-gate |

## 3. Decision details

### D0.1 Shape-safe split-KV dispatch

- **Action** — Add a runtime eligibility check to split-KV dispatch that admits a candidate specialization only when its shape, strides, dtype, alignment, index and workspace bounds, and SM100 launch prerequisites hold, and selects the seed route otherwise.
- **Purpose** — Preserve full official coverage while isolating candidate-specific launch regressions. Make producer and merge agree on the live splits, slot ownership and scratch layout for ragged CSR rows.
- **Trigger condition** — Apply when dispatch would select a changed split-KV specialization. [MEASURED] Official B200 submission 107813 reported 0.921197 and a runtime error on the first fixture listed in Worked Example. Submission 107429 reported 0.921771 and a runtime error on the second fixture. Both were incomplete. Exercise both exact fixture views with the coverage control and the candidate dispatcher before sending the candidate to full-coverage B200 scoring.
- **Cost** — The eligibility check adds host dispatch work. Use host-visible tensor metadata and conservative bounds where row lengths live on the device, avoiding a new timed host synchronization. Bound scratch over every slot the producer can write or the merge can read, including stride and offset arithmetic. Price each SM100 launch from compiled resource metadata and include simultaneous residency and scratch in the B200 budget. A candidate whose required grid, workspace or compiled resources exceed its bounds is ineligible.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Use synchronized GPU probe verdicts for launch and dispatch evidence, then the frozen correctness judge. Keep the seed's BF16 matrix-product path and FP32 accumulation and statistics. The seed gathers page indices in tiles and assigns no explicit producer and consumer warpgroup roles. This decision governs the inter-kernel workspace handoff.

| Split-KV workspace | Producer and storage contract | Merge and ordering contract |
|---|---|---|
| Partial output | Global scratch indexed by split slot, head and value column. The dispatcher allocates it and the producer fully writes each live slot. Preserve the seed's route-dependent partial dtype. | The merge reads live slots only, after the producer on the same stream. Unwritten slots require no initialization. |
| Softmax statistics | Global FP32 scratch indexed by split slot and head, containing the base-two maximum and relative weight sum. The dispatcher allocates it and the producer writes each live slot. | The merge uses the same slot ownership, rescales the partials consistently, and handles empty rows without reading scratch. |

### M0-gate

- [ ] **Prerequisite — whole-machine smoke certificate.** Use the frozen card's `workload_views` and input generator to run the exact regression fixtures in Worked Example with the coverage seed and candidate dispatcher. Record dtype, strides, alignment and the actual specialization selected. Lower and launch every delivered kernel at a real supported shape, with a GPU synchronization after the call to surface asynchronous errors. Record the probe job and `PROBE PASS` only after all launches finish.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — For both fixtures, check the observed route and producer/merge launch configuration against the eligibility predicate. For each executed split route, check actual producer writes and merge reads in a diagnostic probe against live split ownership independently calculated from the frozen CSR metadata. Every live read must have exactly one earlier write from the same row within the allocated slot span, with zero out-of-range or unwritten live slots [ESTIMATE, required by the split workspace contract]. A mismatched route, slot, or resource bound fails the probe even if output comparison passes. The reference profile in `arch_baseline.json` supplies no NCU signature, so use the recorded probe verdict and compiled SM100 metadata.
- [ ] **Correctness and continuity** [VERIFY: correctness] — Compare both destination tensors on both exact fixtures against the frozen SOL judge, then require the separate whole-card M0 gate row to pass every official workload in the local harness. Changes to valid inputs on nonempty rows must propagate through the producer and merge to the outputs. Require SM100 build compatibility, including for the coverage route, before official scoring.

## 4. Known dead ends

- No current-run attempt is recorded. The official runtime errors identify regression fixtures and leave the failing operations unresolved.

## 5. Global correctness / performance gate

- Use the frozen SOL-ExecBench evaluator and per-workload tolerances, including the matching negative-infinite LSE rule where enabled. Keep the input generation, destination buffers, correctness checks, timed workload list and timing protocol intact.
- M0 closes on synchronized smoke, dispatch mechanism verification and correctness. The §0 device stop applies to the full matched-window geomean. Rank and promote candidates only on official B200 SOL with full timed coverage and keep submission 107617 as the available full-coverage seed until an official improvement clears that requirement. Use B300 readings for correctness, compatibility and diagnosis.

## 6. Rules

- Delivery granularity is free within the dependency graph. Submit each gate as its own row. Before first green, use compile and GPU probes for build self-checks and deliver intermediate rows as NEUTRAL. Mount high-risk launch mechanisms individually and smoke after each mount. After first green, record one evaluation per code delivery, keep clear improvements, and revert clear regressions outside declared companion groups. Record bundled IDs and shared resource budgets. If the same bundle fails twice, unbundle before retrying and track any temporary placeholder and its restoration in the ledger before gate closure.
- Mark observed numbers `[MEASURED]` with their source and derived bounds `[ESTIMATE]` with their basis. Record each gate line in one of four states. A clean PASS is one line with the measured job. Remove N/A only when the line is structurally inapplicable. DEFERRED requires a reference that meets the line in the same envelope, measured local nonresponse with a mechanism explanation, and a named later gate with a falsifiable receiving mechanism. Correctness, structural completion and metrics controlled by the current milestone must close here. Resolve every deferral at the final structural gate.
- Use INFEASIBLE only after a metric-by-metric reference comparison and an accepting driver diagnosis of blocked reachability. A reference that satisfies the metric within the same envelope rules out infeasibility. Performance health lines may be relaxed early only with an explicit description of what the line catches and lets through and a tightening point. Declared companion-group intermediate performance is settled at the closing gate. Use A/B evidence for steps with an unpriced conceptual gain. Correctness and structural checks stay binary.
- Read the current workspace source, supplied priors and provenance, frozen card, harness and certified hardware KB. Sealed references and other runs' source trees are outside the student read scope. The milestone gives decision and interface contracts only. Reuse source code only with permission from its license. Describe public mechanisms in original words and use GPU certification for hardware-interface recipes. Reject copied public code in the milestone, KB or probes and any transcription of an optimized implementation body into the milestone.

## Worked Example

- [MEASURED] The frozen card has 47 workloads, 16 query heads, compressed KV width 512, positional width 64 and one token per page. Both regression fixtures use batch 64, 989,669 allocated cache pages, CSR indptr length 65, contiguous BF16 query/cache inputs and INT32 CSR tensors. Load the file-backed CSR tensors from each card view and use the card's scalar and input generator for the other inputs.

| Frozen fixture | Official B200 failure [MEASURED, campaign] | CSR indices and longest row [MEASURED, card and frozen tensors] | Seed split capacity [ESTIMATE, source and CSR arithmetic] |
|---|---|---|---|
| wl46 / `1c3743b9-d48e-453a-a023-9b52b1b73989` | 107813, 0.921197 SOL, 46/47 timed, `RUNTIME_ERROR` on wl46 | 68,745 indices, 9,097 pages in the longest row | 72 longest-row splits, 601 allocated slots, highest live slot 599 |
| wl37 / `f4367b30-b3e2-4e11-8554-e10602245b1d` | 107429, 0.921771 SOL, 46/47 timed, `RUNTIME_ERROR` on wl37 | 48,045 indices, 3,023 pages in the longest row | 24 longest-row splits, 439 allocated slots, highest live slot 438 |

- [ESTIMATE] The coverage seed chooses a 128-page split with a 32-page tile, four producer warps and three producer stages on both fixtures (source settings). It reserves `batch + floor(total_indices / split_pages)` slots. The live split count uses the ceiling of each row length divided by the split size. In the packed seed layout, the highest live slot is the maximum of the row's slot base plus its live split count minus one. Both fixtures fit the seed's capacity.
- [ESTIMATE] The seed's requested scratch payload is 9,923,712 bytes on wl46 and 7,248,768 bytes on wl37, computed from the allocated slots times the query heads times the bytes per head for a BF16 partial vector and two FP32 statistics. Use compiled resource readings and allocator overhead to check the full hardware budget.
- [MEASURED] Submission 107617 scored 0.942347 with 47/47 timed. The leader gap is 0.052640 SOL. The regression fixtures are gates for coverage and dispatch evidence. Candidate speed still requires official B200 evaluation.
