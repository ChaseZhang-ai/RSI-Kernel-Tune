# Paged causal grouped-query attention prefill milestone

## 0. Problem statement and target

- **Operator** — Batched causal grouped-query prefill over a paged KV cache. The frozen destination-passing card defines the inputs, outputs and workload group in the Worked Example.
- **References** — The card's eager definition is the correctness golden. The SOL-ExecBench scoring baseline T_b is the device-window timing reference [MEASURED, `arch_baseline.json`, CUPTI kernel span]. The archive has empty `ncu` and `kernels` fields. Identify the profileable architecture reference in D0.1. The card uses `eval/bench.py` and `eval/leaderboard.py` for evaluation and `eval/ncu_run.py` for a workload-scoped profile.
- **Target** — Use the active task's configured device threshold [ESTIMATE, `task/task.toml` and the policy row of `student/governor_ledger.jsonl`]. Compare official full-group B200 SOL with the leader in `prior/B200_CAMPAIGN.json`.
- **Hardware** — Target NVIDIA B200 SM100/SM100a and develop on GB300 SM103. Apply the B200 ceilings in `prior/HARDWARE.md` on both, with allocation rounding, all concurrently resident CTAs and runtime HBM headroom. Size persistent grids, split counts and per-SM workspaces using the queried SM count clamped by `FK_TARGET_SMS` when set. Qualify the exported source on SM100 with the real call specializations.

target_ms: 0.0000687179
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical layout | Dtype |
|---|---|---|
| `q`, `output` | Packed query token × query head × channel | BF16 |
| `k_cache`, `v_cache` | Physical page × token in page × KV head × channel | BF16 |
| `qo_indptr`, `kv_indptr` | Request offsets in packed queries and logical pages | int32 |
| `kv_indices` | Logical page slot to physical page ID | int32 |
| `sm_scale` | Scalar | FP32 |
| `lse` | Packed query token × query head | FP32 |

- **ABI** — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the caller's destinations.
- **Visibility** — For a request with Q queries and K logical KV tokens, query ordinal i sees the prefix of length max(0, min(K, i + 1 + K − Q)). Resolve keys and values through the page table. Query head h uses KV head floor(h / (Hq / Hkv)).
- **Outputs** — For visible logits sⱼ = sm_scale × dot(q, kⱼ), return the softmax-weighted sum of vⱼ and log₂(Σⱼ exp(sⱼ)). Empty visibility gives zero output and negative-infinite LSE. Empty query intervals own zero destination rows.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
|---|---|---|
| M0 | D0.1 → same-tree whole-machine smoke → topology and correctness acceptance | M0-gate |

## 3. Decision details

### D0.1 Establish the per-dispatch B200 resource topology

- **Action** — Qualify the runnable Triton foundation and freeze its per-dispatch resource topology using matched launch, NCU and same-build SASS evidence from a profileable B200 architecture reference. [VERIFY: ncu-direct]
- **Purpose** — Fix launch decomposition, ownership, residency and producer-to-consumer paths before tuning. Expose missing launches, unnecessary exchanges and resource limits even when the aggregate time looks healthy.
- **Trigger condition** — Enter M0 when the timing archive lacks an architecture profile. Start with the exact workload failures in the Worked Example, then cover each distinct launch, lowering and resource regime exercised by the frozen group.
- **Cost** — A reference capture and delivery verification for each dispatch regime. [ESTIMATE, staged sources] Indexed attention pays for page-ID dependencies and row reductions. The packed dense path adds a launch, write/read traffic and two BF16 KV-head-major payloads sized by logical KV extent × KV heads × channels. Direct dense attention avoids the packed ABI and repeats indexed feed across consuming query tiles. Account for shared and tensor-memory reservations and live fragments at the highest allowed concurrent residency.
- **Depends on** — None. The immutable card and the identified reference and delivery artifacts are inputs.

**Reference selection and collection**

- Use the immutable staged seed in the Worked Example as the first profileable reference artifact for its dispatches. Its recorded B200 failures need diagnosis before it can anchor the affected rows. If a row remains uncovered, use an identified coordinator-supplied B200 artifact which passes that workload and exercises the required topology. Record its source/export hash and capture ID before comparing the delivery. For a fused dense delivery, obtain a reference that actually exercises fused dense; keep the packed profile as a comparison with a different launch and scratch topology. Preserve T_b as the time denominator.
- Match on card workload UUID, frozen input assets and draw seed, and launch role. Record B200 device and clocks, compiler and driver, reference and delivery source/cubin identity, job and artifact paths. Collect the ordered launch trace per single call and join it to NCU by kernel identity and launch ordinal after warm-up. If NCU groups identical replays, recover per-call launch count and order from the activity trace. Capture grid/block/cluster, static and dynamic shared memory, rounded registers, local spill traffic, TMEM occupancy where used, and the feed/handoff and tensor activity counters that apply. Use SASS and live-range evidence from the cubin that produced those launches.
- Inspect the real dispatch in the current workspace before editing. Use the card's workload scope for a profile and a driver GPU launch probe on the exact delivery tree. Run the smoke across the unscoped card, capture activity from each real call and synchronize. For an official runtime failure, record the earliest failing stage per workload: compile, launch, synchronization, or timing-activity collection. Keep cause open when the grader provides only a status.
- If B200 access or an applicable counter is missing, record the missing case and channel for coordinator capture. Complete local smoke, resource accounting and same-build binary/probe checks in the meantime. A compiler report can supply allocation facts and a driver probe can check a dependency or operand path directly. Use B300 observations as candidate-side evidence and report SASS transcription as evidence alongside the probe verdict. The B200 reference row stays open until the corresponding B200 evidence exists.

**Starting algorithm and hardware choices** [ESTIMATE, `kernel.py` in the staged seed and first-green delivery]

| Dispatch | Ownership, data flow and precision | Resource topology to verify |
|---|---|---|
| Tiny single-request and one-query indexed | One direct launch. CTA ownership partitions query heads and the tiny path assigns empty rows to disjoint CTAs. FP32 dot/reductions and row state yield the card's BF16 output and base-two FP32 LSE. | One launch with the observed grid/block mapping and disjoint writers. Record compiler-introduced reduction exchanges and their actual consumers. MMA-to-MMA consumption ledger is none for the reduction-only paths. |
| Sparse indexed | One direct launch with separate ownership of visible and empty rows. Short prefixes use direct reductions. Tiled prefixes keep the query and running FP32 statistics and output accumulator local to the CTA as KV streams through the page index. Weights narrow to BF16 at the value contraction. | Inventory direct and tiled branches individually. Resolve actual score-to-weight orientation, operand source and any conversion/exchange for the value MMA. Record any CTA-local reduction or epilogue scratch and demonstrate its consuming use. |
| Packed dense in the staged reference | Pack indexed pages to separate contiguous BF16 K and V arrays ordered by KV head, logical page and channel. Same-stream launch order publishes the buffers to query-tile attention. The consumer retains query/FP32 row state and accumulates the weighted result in FP32 with a BF16 weight operand. | Record allocation, strides, lifetime and publication of both buffers. Identify the producer/consumer launches, descriptor-fed operand staging and the actual score-to-value route. Test changed-input continuity through the scratch ABI. |
| Direct dense in the current delivery | One query-tile attention launch keeps query and row state with the CTA and pulls K/V from the page table into the consuming tile. Same score, weight and accumulator precision as the packed path. | Check launch ownership, streamed operand staging and actual score-to-value operand source. Verify that there are zero inter-kernel packed KV buffers. |

- **Orchestration rulings to verify** [ESTIMATE, same sources] — [SYNC: none] for explicit cross-role warp handoff and [PHASE: none] for staggered same-role consumer warpgroups. The packed path uses a launch boundary. [GATHER: serial] on direct indexed and pack supply: each payload batch depends on its page IDs. Look for latency cover from independent resident CTAs and check whether lowering actually hoists the next batch. [GATHER: none] on the affine packed KV consumer. Resolve any inconsistent ruling from the matched capture before freezing it. For a discovered producer/consumer pipeline or staggered groups, record the actual handoff, signal direction, blocking side, trip, prologue, and statistics rendezvous and count where applicable.
- **Intermediate consumption and buffer ledger** — For the tiled sparse and each dense value MMA, record the actual accumulator orientation and residency, the required A-operand orientation, and the normalized-weight conversion and route. For aligned orientation test the register-view bijection and retirement lifetime. Rule an actual transpose through shared memory. Give each final ruling its POLICY §9 operand-source tag, measured basis and falsifier. For every consumed shared-memory buffer record owner, layout, bytes, lifetime and the consuming edge, including Q/K/V supply, exchange or reduction, and epilogue staging where present. Transcribe the writer and reader instruction families separately from the matching SASS. If an exchange atom is uncovered, mark it [INFERRED] and check actual access with a probe and measured shared-memory wavefronts where observable.
- **Paired schedule and live-set ledger** — For each tiled or pipelined lowering record supply and acquire → score issue/completion → mask, normalization and weight conversion → value issue/completion → release and stores. Record which independent work runs under each in-flight chain, or record observed serialization. For each wait identify its tile, issue trip and prologue lead. On the same segment row list coexisting resident query, current and next supply, scores, weights, correction, row statistics and output accumulators as applicable. Record the storage and precision, plus the per-role peak non-accumulator words from compiled live intervals, with the last use of upstream FP32 weights at conversion. Account for spills, shared and tensor memory independently. If compiled liveness exceeds the observed budget, shorten redundant lifetimes, then rematerialize cheap addressing state. Persistent excess or spills falsify the schedule/budget pair. Stage, swizzle and wait-depth settings are starting levers. Check supply versus consumer granularity before proposing any isolated stage tuning.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite** — Cite the passing same-tree driver smoke showing every delivered kernel lowers, produces launch activity and completes for its real workload shapes. Cover the official failure cases and all other dispatches.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Each dispatch matches its B200 architecture-reference launch-role sequence, `kernel_count` and grid/block ownership, with zero missing, extra or reordered launches. Each launch fits its measured shared-memory and live-set budget at the chosen starting configuration and the B200 envelope. Attach the matched capture or direct launch-probe result for each predicate. Use actual spill traffic and a bounded register budget.
- [ ] **Indexed feed and observed overlap** [VERIFY: ncu-direct] — For a matched indexed-feed launch with NCU readings, require `stall_long_sb` ≤ the B200 reference reading × 1.25 [ESTIMATE, POLICY §9]. Use the same comparison for `stall_barrier` if the reference shows a cross-role handoff. For a contract that depends on overlapping an MMA chain, require `tensor_pct` at least the matched B200 reference lower repeatability bound [MEASURED, recorded from the reference captures]. Where a counter cannot be collected, use a direct probe verdict on the same feed, handoff or overlap relation and record the basis for the substitute.
- [ ] **Operand path and schedule** — Cite passed probe verdicts for the endorsed exchanges, the weight operand route and the segment budget. If the selected route uses the register file, require evidence of that route and zero main-kernel local spill sectors [VERIFY: ncu-direct]. For an inferred exchange atom, where observable require `smem_wavefronts_st + smem_wavefronts_ld` ≤ the matched B200 reference reading × 1.5 [ESTIMATE, POLICY §3] [VERIFY: ncu-direct]. Static instruction transcription supports these reports. For a split launch require a visible input perturbation to affect the correct destinations through the producer/consumer handoff [VERIFY: correctness].
- [ ] **Correctness and timing coverage** [VERIFY: correctness] — Pass §5 and record the group device geomean against T_b for diagnosis. Submit `M0-gate` on its own after the same-tree smoke and closure of all applicable topology and mechanism rows. Absolute latency is a run stop threshold.

## 4. Known dead ends

| Evidence | Symptom | Retry precondition |
|---|---|---|
| [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`] Prior official runs | Runtime failures or missing timing activity on the workloads in the Worked Example. | Verify the exact artifact and first failing stage, then require real activity and complete timing on the frozen group. |

## 5. Global correctness / performance gate

- Run the complete frozen card with its original inputs, tolerance, integrity checks and timing protocol. Both destinations must pass independently for every workload, including empty visibility and page-table edge cases.
- Require valid positive CUPTI kernel-span timing per workload with the card's single-call cold-L2 window. Use the device geomean for the loop and complete official B200 SOL for campaign comparisons.
- If excessive shared-memory wavefronts coincide with elevated bank conflicts, check swizzle and access-family member. If conflicts are in band, check scalarization, repeated landing and redundant staging against the consumption ledger.

## 6. Rules

- Follow the phase order. Delivery granularity is free within a phase. Before the first whole-machine correctness PASS, build sub-steps record NEUTRAL and use compiler and GPU probe self-checks. Mount launch-sensitive mechanisms individually and smoke each mount. If a bundle fails twice, unbundle before retrying. Record any failure-triggered temporary form and its restoration in the driver placeholder ledger and clear it before the gate.
- After green, record one measured or reused reading per delivery. Revert clear regressions outside noise and declared companion groups. For bundled deliveries, join decision IDs with `+`, record shared budgets and knobs, and attribute the reading and any revert to the bundle. Submit the closing gate as a separate row. Freeze the ABI and resource topology on M0 PASS.
- Label measured observations [MEASURED] with provenance and predicted values [ESTIMATE] with derivation. Record PASS with one linked evidence line. N/A removes a structurally inapplicable predicate. DEFERRED requires measured same-envelope reference reachability, measured local nonresponse with a mechanism explanation, and a named receiving milestone with a falsifier. Correctness and topology closure are binary. The last structural gate resolves every deferred line. INFEASIBLE requires metric-by-metric reference counterproof and the qualifying meta diagnosis under A.6 to stop. Missing applicable B200 evidence leaves the line open.
- Use the staged workspace, frozen card, supplied prior inventory and certified Triton KB entries. Import prior code only under a licence that permits reuse. Reject copied online code, teacher-only source disclosure and changes to the frozen evaluator or timing harness.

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

- **Frozen scope** [MEASURED, `eval/leaderboard/problem.json` and `eval/leaderboard.py`] — All 30 workloads, `wl0`–`wl29`. The definition has 32 query heads, 4 KV heads, head dimension 128 and page size 1. The SOL matching fraction is at least 0.99 per tensor under |x − y| ≤ 0.01 + 0.01|y|, with matching negative infinity allowed.
- **B200 and timing anchor** [MEASURED, `arch_baseline.json`] — Archived T_b device geomean 0.8024390242047663 ms. [ESTIMATE, `prior/HARDWARE.md` and `target/B200.json` specification ceilings] Plan for 148 SMs, 8 TB/s HBM, shared memory 48 KiB default / 227 KiB opt-in per CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps / 2,048 threads / 32 CTAs per SM, 1,024 threads per CTA, 8 CTAs per portable cluster, 512 TMEM columns per SM and 180,000,000,000 bytes HBM including harness and native allocations.
- **Reference intake** [MEASURED, staged `kernel.py` hash and `prior/B200_CAMPAIGN.json`] — The local staged seed SHA-256 is `263b4a28b49702413a187431bd70e37024ab8632dedefa0be9c1fa7909cb803d`, matching official submission 107399. It timed 28 of 30 and failed `wl10` and `wl11` with `RUNTIME_ERROR`. Later trial 107473 timed 27 of 30 and failed `wl19`, `wl22` and `wl29` with `RUNTIME_ERROR`. The archived collection lacked timing activity on `wl8` and `wl25` [MEASURED, `prior/baseline-b200.json`]. The campaign snapshot lists leader SOL 0.995919 and no confirmed full-group campaign SOL.
- **Current delivery** [MEASURED, `student/status.jsonl`, commit `7fd932936341eacee4a101a1f542cb9602273b99`] — The direct dense delivery passed the local full workload group. The representative B300 NCU capture showed one launch per call at grid (32, 1, 1), block (128, 1, 1), with 2,048 bytes of dynamic shared memory and zero spill sectors [MEASURED, job 1795813815, `wl0`]. This reading covers the one-query dispatch only. The B200 launch/NCU/SASS row remains open.

| Workload | Query tokens / indexed pages [MEASURED, card] | Starting grid and topology [ESTIMATE, staged and delivery source] |
|---|---:|---|
| `wl19` | 126 / 11 | Sparse, (76,), 8 warps |
| `wl22` | 10,143 / 37 | Sparse, (1,416,), 4 warps |
| `wl29` | 13 / 2 | Tiny, (70,), 4 warps |
| `wl10` | 16,384 / 2 | Tiny, (4,160,), 4 warps |
| `wl8` | 178 / 2 | Tiny, (152,), 4 warps |
| `wl25` | 1,200 / 3 | Tiny, (396,), 4 warps |
| `wl0` | 1 / 33 | One query, (32,), 4 warps |
| `wl1` | 12,383 / 1 | Sparse reduction branch, (1,552,), 4 warps |
| `wl11` | 7,938 / 16,403 | Staged packed (1,026, 4) → (515, 4). Direct delivery (515, 4). |

- **Dense accounting example** [ESTIMATE, source parameters and BF16 width] — Both dense forms start with a 128 query-head-row × 64-key tile and 4 warps. The staged packed path starts at 2 stages and uses 33,593,344 bytes combined global K/V scratch on `wl11`. The fused delivery starts at 1 stage and has zero packed workspace. Reserve shared and tensor memory from the observed lowering, including padding and concurrent CTAs. The captures must also cover the actual short-prefix and tiled branches and any distinct specialization absent from the table.
