# Paged causal grouped-query attention prefill milestone

## 0. Problem statement and target

- **Operator** — Batched causal grouped-query prefill over a paged KV cache. The frozen destination-passing card defines the ABI and workload group in the Worked Example.
- **Timing reference** — SOL-ExecBench scoring baseline T_b in the B200 device window. Its full-group geometric mean is 0.8024390242047663 ms [MEASURED, `arch_baseline.json`, CUPTI kernel span]. The archive supplies timing with empty `ncu` and `kernels` fields. The eager definition in `eval/leaderboard/problem.json` is the correctness reference. The runner uses `eval/bench.py` and `eval/leaderboard.py`.
- **Target** — Apply the device-window stop threshold from the active governor policy and task override [ESTIMATE, configured target in `student/governor_ledger.jsonl` and `task/task.toml`]. Compare official full-group B200 SOL with the campaign leader.
- **Hardware** — Target B200 SM100/SM100a and use local GB300 SM103 for development. Apply the B200 limits in `prior/HARDWARE.md` to both. Include rounded resource allocations, concurrent CTA residency, and total HBM including harness and scratch. Cap persistent grids, split counts, and per-SM workspaces with the queried SM count clamped by `FK_TARGET_SMS` when set. Check SM100 compilation and resource metadata on the exported source.

target_ms: 0.0000687179
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Layout | Dtype |
|---|---|---|
| `q`, `output` | Packed query token × query head × head channel | BF16 |
| `k_cache`, `v_cache` | Physical page × token within page × KV head × head channel | BF16 |
| `qo_indptr`, `kv_indptr` | Request offsets into packed queries and logical page slots | int32 |
| `kv_indices` | Logical page slot to physical page ID | int32 |
| `sm_scale` | Scalar | FP32 |
| `lse` | Packed query token × query head | FP32 |

- **Interface** — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the caller's destinations.
- **Visibility** — In a request with Q queries and K logical KV tokens, zero-based query ordinal i has visible prefix length max(0, min(K, i + 1 + K − Q)). Resolve each visible token through the page table. Query head h uses KV head floor(h / (Hq / Hkv)).
- **Outputs** — For scaled visible logits sⱼ = sm_scale × dot(q, kⱼ), write the softmax-weighted sum of vⱼ to `output` and log₂(Σⱼ exp(sⱼ)) to `lse`. Empty visibility gives a zero output vector and negative-infinite LSE. Empty query intervals own no destination rows.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
|---|---|---|
| M0 | D0.1 → same-tree whole-machine smoke and architecture verification | M0-gate |

## 3. Decision details

### D0.1 Establish the B200 reference-backed resource topology

- **Action** — Qualify the staged Triton tree and freeze the launch topology, operand paths, shared-memory access atoms, and paired issue-order and live-set budgets against workload-matched B200 architecture-reference evidence. [VERIFY: ncu-direct]
- **Purpose** — Establish runnable causal coverage and verify the actual ownership and cost of each dispatch path, including the formerly untimed cases and the split gather/attention path.
- **Trigger condition** — At M0 entry, the run has a B200 timing baseline and no matching architecture profile. Check the two identifiable B200 timing-activity misses first, then cover every exercised dispatch path.
- **Cost** — [ESTIMATE, staged tree and B200 resource envelope] A reference capture and same-tree candidate probe per distinct lowering. Indexed attention pays for dependent page loads and row reductions. Split packing adds a launch, two BF16 packed KV payloads of logical tokens × KV heads × head channels in global scratch, and publication before consumption. Dense staging adds shared-memory and possible TMEM residency. Charge all simultaneously live allocations to the strictest B200 occupancy limit.
- **Depends on** — None. The frozen card, staged `kernel.py`, and identified architecture-reference artifact are inputs.

**Reference and build evidence**

- Obtain the reference capture from the coordinator or the supplied evidence archive. Prefer an identifiable full-coverage B200 architecture artifact for the frozen card and record its submission ID and source or binary hash. If the implementation behind T_b is available and is the selected architecture reference, record that identity. If another artifact supplies the architecture, identify it explicitly and retain T_b as the timing anchor. A campaign score or a timing-only submission record establishes timing or coverage only. A reference with a missing workload can support measured rows for the workloads it actually ran.
- Match reference and candidate rows by frozen workload UUID, inputs, seed, and launch role. Record each side's target, toolchain, and job or capture ID. Collect ordered launches, grid and block dimensions, static/dynamic shared memory, register and TMEM allocation, and spills. Use B200 NCU where available and a B200 device launch trace with same-build resource metadata for fields it directly exposes. Use same-build instruction and liveness reports for access families and dependencies. Record any ambiguity and resolve it with a discriminating probe. A local SM103 launch or SM100 cross-compile supplies candidate-side evidence within its scope. If the B200 side is missing, record the outstanding workload, role and required observation for the coordinator and proceed with the local smoke and compiled-path checks.
- The first green and pending official trial in the Worked Example inform coverage checks. Reuse the staged tree and inspect the actual launches before editing. Run the frozen workload group serially through a driver launch-only probe on the delivery tree. Capture GPU activity after warm-up, synchronize, and check compiled resources. Verify every launched kernel completes and both previously untimed workloads have real activity. For a split path, separately use a probe that changes a referenced KV page on a visible row and checks the corresponding destination against the card. Record probe verdicts and job IDs with D0.1.

**Launch and consumption-path ledger**

| Dispatch or consumer | Starting architecture hypothesis [ESTIMATE, staged `kernel.py`] | Observations required to bind the contract |
|---|---|---|
| Tiny indexed and single-query paths | A direct launch owns output and LSE. Tiny-path row clearing and attention have disjoint owners in the same launch. Page IDs feed K/V loads and the weighted result is reduced directly. There is no score-to-value MMA intermediate in these paths. | Record CTA-to-row/head ownership and per-path grid, block and launch order. Verify SMEM inventory for any compiler-inserted reduction or layout exchange from its actual users. |
| Multi-request indexed attention | A direct launch assigns visible and empty rows separately. Short prefixes use direct products and reductions. Tiled prefixes retain query and row state across the KV walk and consume scores in a weighted-value contraction. | Separate reduction-only and MMA branches in the evidence. For the score-to-value edge, record producer orientation and residency, consumer operand orientation and source, and any exchange ownership and conversion. |
| Packed gather → dense attention | A gather owns separate packed K/V scratch arrays in KV-head-major order. They live across the same-stream handoff and feed affine loads in the attention launch. Query and row state stay with the query tile. Descriptor supply suggests shared-memory Q/K/V inputs to the dense contractions [SOURCE: smem]. The normalized-weight route from score processing to the value contraction is to be resolved from lowering. | Record scratch ABI, publication, lifetime and consumer. For Q/K/V and the score-to-value operand, record actual source, alias or exchange, writer and reader atoms, layout and bytes. Check accumulator placement, precision, and the route through the output/LSE epilogue. |

- For each consumed intermediate, record its producer, consumer, actual operand orientation, source/residency and falsifier. Endorse each shared-memory buffer from a consumer row and record owner, lifetime, layout, byte footprint, and separate write and read atoms. Distinguish matrix copies, vector copies, bulk transfers and descriptor reads. For an unresolved atom, record the candidate families and use an access probe with a same-workload shared-memory wavefront/conflict reading if available. Record static instruction evidence in the report. If a register-fed MMA operand is confirmed, assert that exact operand route with a probe verdict and pair it with main-kernel spill evidence.
- **Starting rulings** [ESTIMATE, staged source] — [GATHER: serial] on the direct and pack launches, where page IDs must return before dependent K/V loads for their batch of addresses. Any latency cover comes from independent CTA work and must be checked. [GATHER: none] for the affine packed consumer. [SYNC: none] for explicit cross-role warp handoffs in the source. The gather/consumer handoff is by same-stream launch order. [PHASE: none] for explicit same-role consumer warpgroup staggering. Resolve these rulings from the matched lowering and capture before freezing. For an observed cross-role handoff, compare its barrier stall signature and record the actual protocol. For any staggered consumer groups, transcribe the signal directions, blocking side and trip, prologue, statistics rendezvous placement, and measured per-trip blocking count.

**Paired issue-order and live-set contract**

| Segment boundary | Starting ordering hypothesis [ESTIMATE, staged `kernel.py`] | Live set to account for at the same boundary |
|---|---|---|
| Supply → score ready | Direct paths resolve page IDs before dependent payload loads. Packed attention starts after scratch publication, then issues its descriptor-fed work. Locate supply, acquire/wait, first consumption and any confirmed overlap. | Resident query, row state and output accumulator if present, current operands and any in-flight next operands, plus addressing and handoff state. |
| Score ready → normalized operand ready | Score completion precedes masking and normalization of its dependent rows. Locate score readback, row reductions, conversion and operand publication. Identify any independent chain issued across this interval. | Score fragment, running max/normalizer, correction, output accumulator, conversion or exchange fragment, still-live supply state. Conversion ends the upstream full-precision fragment's live range at its last use. |
| Normalized operand ready → value accumulation → store | Value accumulation consumes the published weights and V. Locate first consumption, release/reuse, and the epilogue. Record which work actually overlaps the next supply or value chain, or show serialization. | Weight operand, V and any overlapped supply, output accumulator and row state until final normalization and stores. Charge any epilogue staging to its consuming stores. |

- For each observed segment, put the ordered edges and live-set cap on the same reference row. Record allowed coexisting fragments, precision, and storage class. Compute the peak non-accumulator 32-bit words per thread/role from the same compiled reference live intervals and include scalar/control temporaries and allocation rounding. Keep shared-memory and TMEM occupancy in separate columns for concurrent CTAs. Set the candidate cap from that workload-matched resource bill [MEASURED, B200 capture ID at closure]. Report matched candidate live intervals and spill checks with each schedule row. If the budget breaks, first shorten redundant lifetimes, then rematerialize cheap address state. Persistent excess or spills falsify the pair and return it to meta before closure. Stage, swizzle and wait settings are starting levers. When supply and consumer granularities differ, test matched coarse and fine pairs under POLICY §3.

### M0-gate

- [ ] **Whole-machine smoke prerequisite** — Cite a passing same-tree driver probe showing each delivered kernel lowers and completes at its real card shapes. Include every dispatch path and the formerly untimed workloads.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — The candidate's ordered launch roles and `kernel_count` must match the recorded B200 reference mapping for each case. Verify grid/block ownership and shared-memory footprint against measured workload-specific predicates [MEASURED, matching B200 capture ID at closure]. A matched B200 launch trace with same-build metadata and a candidate probe can verify these fields when NCU is unavailable. Reject missing, extra or reordered launches and unexplained geometry or footprint.
- [ ] **Feed and handoff signatures** [VERIFY: ncu-direct] — Where available and applicable, require `stall_long_sb` on the indexed feed and `stall_barrier` on a cross-role handoff within the matched B200 measured value × 1.25 [ESTIMATE, POLICY §9]. If the counter is unavailable, use a matched probe verdict on the actual index-to-payload or handoff ordering. Static disassembly supports the report. A timing or traffic proxy cannot verify issue order.
- [ ] **Operand and schedule conformance** — Require probe verdicts on each endorsed exchange's write/read atom and on the paired issue-order and live-set bounds. Check main-kernel spill-free execution and compiled resource caps. A mismatched atom, missed dependency, unaccounted overlap, or budget excess leaves the row open. For a split path require the changed-input continuity probe [VERIFY: correctness].
- [ ] **Correctness and timing coverage** [VERIFY: correctness] — Pass §5. Record the full-group device geomean against T_b. M0 has no absolute latency acceptance line. Submit the gate row separately once the evidence closes the applicable architecture and mechanism rows.

## 4. Known dead ends

| Evidence | Symptom | Retry precondition |
|---|---|---|
| [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`] Archived seed and collection feedback | Partial official timing coverage. The collection archive names cases in the Worked Example. | Confirm a real launch in the frozen device window on the named workloads, then require a complete official B200 result. |

## 5. Global correctness / performance gate

- Exhaust the frozen workload group through the unscoped evaluator. Require both destinations to pass the card's shape, dtype, sanity, tolerance and integrity checks independently in every case.
- Require a valid CUPTI kernel span per workload under the frozen cold-L2 single-call protocol. Use the group device geomean for the driver and official B200 full-group SOL for the campaign. Local GB300 readings check correctness, coverage and mechanisms.
- For excess shared-memory wavefronts with high bank conflicts, check swizzle and access-family member. For excess wavefronts with clean conflicts, check scalarization, repeated landing and extra staging against the endorsed consumer rows.

## 6. Rules

- Follow the phase order. Record build sub-steps as NEUTRAL before first green and use compiler and probe self-checks. Delivery granularity is free, with a separate gate row. After green, record one measured or reused reading per delivery. Revert clear regressions outside declared companion groups. For a bundle, join decision IDs with `+`, record shared knobs and budgets, and attribute the result to the bundle. Freeze the destination-passing signature and resource topology after M0 closes.
- Mount launch-sensitive mechanisms one at a time and smoke each mount. If the same bundle fails the whole-machine run twice, unbundle and isolate the failure. Record a temporary form and its restoration in the driver placeholder ledger and clear it before the gate.
- Mark observations [MEASURED] with their source and analytic quantities [ESTIMATE] with their derivation. PASS takes a single evidence line. N/A requires structural inapplicability. DEFERRED requires measured reference reachability in the same envelope, measured local nonresponse with a mechanism explanation, and a named receiving milestone with a falsifier. Resolve all deferred lines at the final structural gate. An applicable row with missing architecture evidence stays open in M0. INFEASIBLE requires metric-by-metric reference counterproof and a qualifying meta diagnosis to stop the loop.
- Use the staged tree, the read-only card, the supplied `prior/` inventory, and certified `hw_kb/triton/` entries. Reject edits to the frozen evaluator or timing harness, teacher-only source access, and copied online code. `prior/SOURCES.json` lists the archived submission licence as unknown. Use the staged seed in place and import prior code only under a licence that permits it.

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

- **Frozen scope** [MEASURED, card manifest] — `wl0`–`wl29`, all 30 views of `eval/leaderboard/problem.json`, with 32 query heads, 4 KV heads, head dimension 128 and page size 1. Use the card's exact axes and UUIDs. The card requires a per-tensor matching fraction ≥ 0.99 under |x − y| ≤ 0.01 + 0.01|y|, with matching negative infinities permitted [MEASURED, frozen card tolerance and `eval/leaderboard.py` defaults].
- **Capture cases** — The staged geometry below is an [ESTIMATE] derived from the active workspace `kernel.py`. Collect B200 reference and same-tree candidate rows separately for these cases, then add a case for every distinct compiled path or resource regime absent from the table.

| Case | Query tokens / indexed KV pages [MEASURED, card manifest] | Staged path and grid [ESTIMATE, source] |
|---|---:|---|
| `wl8` | 178 / 2 | Tiny indexed, (76,) |
| `wl25` | 1,200 / 3 | Tiny indexed, (198,) |
| `wl27` | 5 / 1 | Tiny indexed, (17,) |
| `wl0` | 1 / 33 | Single query, (32,) |
| `wl6` | 13,108 / 94 | Multi-request indexed, (2,015,) |
| `wl11` | 7,938 / 16,403 | Packed gather → dense, (1,026, 4) → (515, 4) |

- **Budget example** [ESTIMATE, staged `wl11` layout] — Packed K/V scratch payload totals 33,593,344 bytes before allocator overhead. The dense starting tile covers 128 query-head rows × 64 keys and uses 4 warps and 2 stages. The two logical FP32 statistics together occupy 1,024 bytes per tile. The live-set ledger still needs the actual compiled lane distribution, concurrent fragments, physical storage and allocation rounding before setting any register or shared-memory cap.
- **Candidate-side check** [MEASURED, GB300 job 1795805843, `wl0`] — The single-query launch used a 32-CTA grid, 128 threads per CTA, 2,048 bytes of dynamic shared memory per CTA, and reported zero spill-load/store sectors. Account for the observed shared memory in this path's consumer ledger. The capture provides launch and resource evidence for the local lowering.
- **Coverage provenance** [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`] — Official seed 106248 timed 27 of 30 workloads with no verified full-group SOL. The collection identifies `wl8` and `wl25` by UUID as timing-activity misses and supplies no identity for a third standalone miss. The campaign records public leader SOL 0.995919 and trial 107399 as running at the snapshot. The local coverage tree passed all workloads [MEASURED, `student/status.jsonl`]. B200 launch, access-atom and schedule/live-set captures remain outstanding.
