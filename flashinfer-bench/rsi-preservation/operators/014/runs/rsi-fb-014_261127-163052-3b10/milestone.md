# Paged causal grouped-query attention prefill milestone

## 0. Problem statement and target

- **Operator** — Batched causal grouped-query prefill over a paged KV cache. The frozen destination-passing card defines the ABI and the full benchmark group in the Worked Example.
- **Timing reference** — [MEASURED, `arch_baseline.json`, archived B200 board timing] The geometric mean of the SOL-ExecBench scoring baseline T_b is 0.8024390242047663 ms in the device window. The archive has empty `ncu` and `kernels` fields. The card's eager PyTorch definition is the correctness reference. The run records candidate timing through `eval/bench.py` and `eval/leaderboard.py`.
- **Target** — Use the existing task override in `task/task.toml`, confirmed by the governor policy row in `student/governor_ledger.jsonl`. [ESTIMATE, derived from the frozen card] The override is the rounded geometric mean of the per-workload T_SOL values. The driver compares the candidate's full-group device geomean with this threshold. Official B200 full-group coverage and SOL govern the campaign.
- **Hardware** — B200 SM100/SM100a is the target and local GB300 SM103 is the development device. Apply the B200 ceilings in `prior/HARDWARE.md` to both, including opt-in shared memory, rounded register and TMEM allocations, concurrent CTA residency, and total HBM usage including scratch and the harness. Size persistent grids, splits, and per-SM workspace from the real SM count capped by `FK_TARGET_SMS` when set. Check SM100 compilation and resource metadata on the exported source.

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

- **Interface** — `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the caller's two destinations.
- **Visibility** — In each request with Q queries and K logical KV tokens, query ordinal i has a visible prefix of length max(0, min(K, i + 1 + K − Q)). Resolve each visible token through the page table. Query head h uses KV head floor(h / (Hq / Hkv)).
- **Outputs** — For scaled visible logits sⱼ = sm_scale × dot(q, kⱼ), write the softmax-weighted sum of vⱼ to `output` and log₂(Σⱼ exp(sⱼ)) to `lse`. Empty visibility gives a zero output vector and negative-infinite LSE. Empty query intervals own no destination rows.

## 2. Decision DAG + phase order

| Phase | Construction order | Closing gate |
|---|---|---|
| M0 | D0.1 → smoke and verify the runnable foundation | M0-gate |

Use the staged `kernel.py` as the candidate starting tree. The archive supplies the timing anchor. The resource-topology anchor must come from workload-matched B200 observations of the identified architecture reference behind that timing record. Record its build identity before using any capture as a predicate source.

## 3. Decision details

### D0.1 Establish the B200 reference-backed resource topology

- **Action** — Qualify the staged Triton foundation and freeze each exercised dispatch path's resource topology against workload-matched B200 reference evidence at M0. [VERIFY: ncu-direct]
- **Purpose** — Establish complete causal coverage and verify which kernels, data paths, and resource allocations the workload actually exercises before performance tuning.
- **Trigger condition** — At the start of M0, obtain or request the matched B200 reference capture when only timing is archived. Prioritize the previously untimed cases in the Worked Example for launch attribution. Keep M0 open while the reference observations or the candidate conformance evidence are missing.
- **Cost** — One profiling pass across the selected dispatch cases, plus a same-tree candidate smoke and resource check. [ESTIMATE, staged layout] Where the packed path applies, scratch payload is two BF16 arrays of logical KV tokens × KV heads × head channels, live from gather through attention. Include scratch and staging in the B200 residency and memory budget.
- **Depends on** — None.

**M0 resource-topology contract**

| Contract item | Evidence and expected cost |
|---|---|
| Kernel split, launch geometry and ownership | For each selected workload and distinct dispatch path, record the ordered launch roles and count, grid and block dimensions, and output or intermediate owner. The staged source exercises direct indexed attention and a gather-to-packed-attention path [ESTIMATE, `prior/submission.py`]. The latter pays for a separate launch and global scratch whose layout, writes, and publication to the consumer must be covered by the contract. |
| Buffer inventory and operand consumption | Record each exchange buffer's owner, lifetime, footprint and write/read access atoms. For score-to-value MMA chains, record one ledger row per consumer with actual accumulator orientation, required operand orientation, aliasing or exchange ruling, and falsifier. For a register path, require a compiled-operand probe verdict and paired spill evidence. A shared-memory exchange needs a consumer-ledger endorsement. A path without this intermediate records none. |
| Issue order and residency | Record supply and wait order with its matching live-set segments, allowed coexisting fragments, non-accumulator live-set cap, register-residency policy, and accumulator precision. Tie the expected shared memory, register, TMEM and synchronization cost to the measured footprint. Treat stage and wait depth as starting settings subject to the policy's supply/consumer granularity rule. |
| Starting orchestration | [ESTIMATE, staged source] [SYNC: none] The starter declares no cross-role warp handoff and uses same-stream order for the packed handoff. [GATHER: serial] Page IDs feed dependent loads within the direct or packing launch, with independent CTAs providing parallelism. The packed consumer reads affine scratch offsets. [PHASE: none] The starter declares no independently scheduled consumer warpgroups. Read the actual B200 reference and candidate lowering before making these rulings binding. |

- **Evidence record** — For each case record the workload name and UUID, matching inputs and seed, B200 device and toolchain, reference build, job or capture ID and artifact path. Collect per-launch NCU footprint and applicable counters, including `kernel_count`, `grid_size`, `block_size`, `smem_static`, `smem_dynamic`, register usage and spills. Use a B200 launch trace and same-build resource metadata for fields they directly expose when NCU is unavailable. Record issue-order and operand-path observations as report evidence. GB300 smoke and SM100 compiler metadata can check the candidate within their observable scope. A missing B200 reference observation stays open.
- **Falsifier** — A mismatched launch role, footprint, operand route, schedule/live-set pair, or resource overrun rejects the corresponding predicate. Name the workload and discrepant evidence and resolve it in M0. Apply compiler allocation caps and spill checks for candidate register acceptance.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite** — Cite a passing driver probe on the delivery tree in which each delivered kernel lowers and completes its launch on real frozen card inputs. Include every exercised dispatch path and the previously untimed cases. Record launch activity after warm-up and synchronize the calls.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For each selected workload, the candidate's observed launch-role sequence and `kernel_count` must equal the matched B200 reference topology for that case. Verify candidate grid and block decomposition and shared-memory footprint against the corresponding recorded reference predicates. A workload-matched B200 NCU capture or B200 trace plus same-build resource metadata must establish the reference values [MEASURED, job or capture ID at closure]. A missing or mismatched record leaves this line open even if device timing passes.
- [ ] **Indexed feed and handoff** [VERIFY: ncu-direct] — Compare `stall_long_sb` on matching data-dependent feed launches where measured B200 NCU is available. Use the measured reference value × 1.25 as the upper bound [ESTIMATE, POLICY §9]. Where NCU is unavailable, require a matched B200 diagnostic probe that establishes index-to-payload dependency and launch order. The compiled feed form must support the D0.1 ruling.
- [ ] **Architecture conformance** — Close every applicable D0.1 contract row with measured reference and delivery evidence. Record the supporting probe verdict or direct metric for resource use and operand paths. Require the cross-kernel data-flow continuity check [VERIFY: correctness] on any split path. A timing-only archive cannot close the resource-topology contract.
- [ ] **Full-group correctness and timing coverage** [VERIFY: correctness] — Pass §5 on the delivery tree. Submit `M0-gate` as its own row after D0.1 and the passing smoke. Record the device geomean for diagnosis. M0 has no absolute latency threshold.

## 4. Known dead ends

| Evidence | Symptom | Retry precondition |
|---|---|---|
| [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`] Archived B200 seed and collection feedback | Partial timing coverage. See the Worked Example for identifiable workload failures. | Verify real launch activity in the frozen window on those workloads and obtain a fresh official full-group reading. |

## 5. Global correctness / performance gate

- Exhaust the frozen workload group through the unscoped evaluator. Require both destinations to pass the card's shape, dtype, sanity, tolerance and integrity checks independently on every workload. Use the card's frozen tolerance in the Worked Example.
- Require valid CUPTI kernel-span timing per workload under the frozen single-call, cold-L2 window. Use the card's device geomean and official SOL reporting. For a missing span, identify the workload and whether the real call launched in the timed window. Use local results for coverage and debugging and official B200 results for scoring.

## 6. Rules

- Follow the phase order and use compiler and probe self-checks in the build phase. Record build sub-steps as NEUTRAL before green. Delivery granularity is free, with a separate gate row. After green, record one measured or reused reading per delivery. Revert clear regressions outside a declared companion group. For a bundle, join decision IDs with `+`, list shared knobs and budgets, and attribute the verdict to the bundle. Freeze the destination-passing signature and topology on M0 closure.
- Mount launch-sensitive mechanisms individually and smoke each mount. If the same bundle fails the whole-machine run twice, unbundle and isolate the failing mechanism. Record any temporary form and its restoration in the driver's placeholder ledger and clear the ledger before submitting the gate.
- Attach [MEASURED] and a job or artifact to observations. Attach [ESTIMATE] and the derivation to analytic values. PASS takes a single evidence line. N/A removes a criterion only if it proves structurally inapplicable. DEFERRED requires measured reference reachability in the same envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate with a falsifier. Resolve all deferred criteria at the final structural gate. INFEASIBLE requires a metric-by-metric reference counterproof and a qualifying meta diagnosis to stop the loop.
- Use the staged `kernel.py`, the frozen `eval/` card, the supplied `prior/` inventory, and certified `hw_kb/triton/` entries. Keep `eval/`, the reference, and the timing harness frozen. Reject teacher-only oracle or recon source access and copied online code. `prior/SOURCES.json` records an unknown licence for the supplied submission, so use the workspace seed in place and require permission under the licence before importing code from a prior entry.

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined, the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen scope** — `wl0`–`wl29`, all 30 workload views in `eval/leaderboard/problem.json`, with 32 query heads, 4 KV heads, head dimension 128 and page size 1. Use the card's axes and UUIDs verbatim.
- **Frozen tolerance** — Per tensor, at least a 0.99 matching fraction under |x − y| ≤ 0.01 + 0.01|y|, with matching negative infinities permitted by the card. Source is the card and `SOL_TOLERANCE_DEFAULTS` in `eval/leaderboard.py`.

| B200 capture case | Query tokens | Indexed KV pages | Basis |
|---|---:|---:|---|
| `wl0` | 1 | 33 | Card profiling case |
| `wl27` | 5 | 1 | Card profiling case |
| `wl11` | 7,938 | 16,403 | Card profiling case |
| `wl8` | 178 | 2 | Archived missing timing activity |
| `wl25` | 1,200 | 3 | Archived missing timing activity |
| `wl6` | 13,108 | 94 | Card case for multi-request indexed attention |

- **Coverage provenance** — [MEASURED, `prior/B200_CAMPAIGN.json`] Official seed submission 106248 timed 27 of 30 workloads and has no confirmed full-group SOL. [MEASURED, `prior/baseline-b200.json`] The archived collection identifies `wl8` and `wl25` by UUID as timing-activity misses. The archived public B200 leader is 0.995919 SOL. The B200 resource predicates for the cases above are still unmeasured in this archive.
