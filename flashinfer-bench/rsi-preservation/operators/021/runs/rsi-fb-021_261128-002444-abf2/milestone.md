# RMSNorm milestone

## 0. Problem statement and target

- Normalize each hidden-state row by its root mean square and apply the shared per-column weight. The frozen workload group is in the Worked Example.
- The correctness reference is the FP32 PyTorch definition in `eval/leaderboard/problem.json`, judged by `eval/leaderboard.py`. The timed reference is official B200 `T_b` from the card and `arch_baseline.json`. Its group device geomean is 0.0076307186 ms [MEASURED, frozen board baseline]. Use the card's single-call, L2-flushed CUPTI kernel-span window.
- The B200 structural signature is unavailable. The architecture baseline supplies timings and no kernel or NCU footprint. Use the current source and the compiled launch evidence below to verify the candidate topology.
- Target B200 SM100/SM100a with 148 SMs [MEASURED, run hardware profile]. Use local GB300 SM103 for correctness, compilation and diagnostics. B200 capacities are the ceilings for both devices [ESTIMATE, supplied hardware policy]. Bound shared memory at 48 KiB default or 227 KiB opt-in per CTA and 228 KiB per SM. Bound registers at 255 per thread and 65,536 per SM, with at most 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, 8 CTAs per portable cluster and 512 TMEM columns per SM. Account for allocations at compiled granularity and for concurrent CTAs. Keep total HBM use below 180,000,000,000 bytes with runtime headroom. If SM count governs scheduling or workspace sizing, clamp `FK_TARGET_SMS` to the queried count and use the queried count when the override is absent. Use at most B200-normalized capacity of 1.0 per operation and data type.
- Official success requires full coverage and SOL at least 0.79982 [MEASURED, public B200 leader]. The strongest confirmed full result is 0.660685 [MEASURED, campaign scoreboard]. The configured device stop corresponds to 14.4781% of the frozen `T_b` geomean [ESTIMATE, configured stop divided by measured baseline].

target_ms: 0.0011047816
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` fills the supplied output. Hidden states and output are row-major BF16 matrices of shape `(B, H)`. The contiguous BF16 weight of length `H` is shared across rows.
- For row `i`, `m_i` is the mean of `hidden_states[i, j]²` over columns `j`. The result at `(i, j)` is `hidden_states[i, j] / sqrt(m_i + epsilon)` multiplied by `weight[j]`, with FP32 arithmetic and a final BF16 rounding as in the card reference.

## 2. Decision DAG + phase order

| Phase | Decision | Goal | Closing row |
|---|---|---|---|
| M0 | D0.1 | Qualify and freeze the single-launch row-local topology. | `M0-gate` |

## 3. Decision details

### M0 — qualify the row-local topology

#### D0.1 Single-launch row ownership and SM100 runtime qualification [VERIFY: correctness]

- **Action:** Freeze a single Triton kernel with nonpersistent CTAs owning disjoint full-width row tiles and writing directly to the caller's output.
- **Purpose:** Keep row data and FP32 statistics local from input through output and establish that the production dispatch lowers and launches on the target for the previously failing workloads.
- **Trigger condition:** While M0 lacks a topology certificate for the current source, check the rows marked for SM100 runtime priority in the Worked Example in fresh processes. Match the frozen card's tensors and record workload UUID, source hash, runtime device capability, Triton and driver versions, selected tile/grid/warps, full or masked path, shapes, strides, dtype and pointer alignment. Check target-specific lowering and capture the first failure stage among import, lowering, module load, launch and device synchronization. Extend the synchronized smoke to the full group, including masked tails. When the exact prior trial artifact is available in permitted inputs, replay it separately from the current source. Record SM100 compile evidence separately from execution evidence and use official B200 results to settle target coverage.
- **Cost:** The row values stay live in registers through the FP32 mean-square reduction and reciprocal square root until the weighted result is formed. A warp reduces each row locally and broadcasts the row statistic within that warp. Weight fragments may be live during reduction and can be released after the weighted result forms. The reduction consumes temporary squares and partial sums, which expire at the scalar result. Converted output remains live through the final store. Distinct rows can overlap inside a CTA, so account for their combined live set against the compiled register and residency limits in §0. There are no cross-CTA partials, intermediate-tensor ABI, global scratch, clusters, tensor MMA or TMEM. Tile and launch settings start from the Worked Example. The required checks cost targeted launches, a whole-group smoke and a full correctness evaluation.
- **Depends on:** none.

| Topology item | Contract and basis | Falsification |
|---|---|---|
| Launch and data path | [MEASURED, current source inspection] A nonempty input uses one ceiling-divided row grid. A batch divisible by the row tile uses unconditional accesses. Other batches use a path that masks activation loads and output stores by row validity. Weight coordinates are affine and shared across rows. Empty input returns without launching. | An extra or missing launch, a grid inconsistent with row-tile ownership, or a tail that accesses invalid rows. |
| Consumption ledger and shared-buffer inventory | [MEASURED, current source inspection] MMA-to-MMA consumers, shared exchange buffers and exchange access atoms are all absent. The same warp owns the row's reduction and epilogue. [ESTIMATE, candidate resource predicate] Expect zero allocated shared memory, TMEM and workspace. | Compiled shared allocation, a cross-warp exchange, or a separate intermediate or workspace allocation. |
| Issue dependencies and residency | [MEASURED, current source inspection] Activation load feeds the row reduction, the resulting statistic feeds the weight/output computation, and conversion feeds the direct store. Weight load is independent of the row statistic. The only consumer dependency is on the current row's reduction. [ESTIMATE, candidate resource predicate] Expect spill-free compilation within the B200 allocation ceilings. | A materialized or spilled intermediate, an inter-warp or inter-CTA statistics handoff, or a resource ceiling violation. |

Cross-role supply [SYNC: none]. Indirect feed [GATHER: none]. Multi-consumer phase [PHASE: none]. There is no asynchronous consumer wait or pre-warm and no SM100 MMA precision path to select. The B200 structural signature and issue-order measurements are unavailable. The ledger states source-level dependencies and candidate resource predicates.

#### M0-gate — Gate

- [ ] Whole-machine smoke certificate [VERIFY: correctness]. Before submitting the gate, require a GPU probe on the current source that lowers and completes synchronized launches at the real workload shapes. Run the priority cases first, then the full group. Record the job, source hash, device and `PROBE PASS max_diff=n/a` for the non-numerical smoke. Preserve the distinction between local SM103 launch results and SM100 target evidence.
- [ ] Full correctness [VERIFY: correctness]. Run the unscoped frozen card on the same source and require every workload to pass. Submit `M0-gate` as its own row.
- [ ] Mechanism-verification line [VERIFY: correctness]. Require a GPU probe verdict backed by launch metadata for the priority cases and the masked-tail cases. Expected footprint [ESTIMATE, current source and Worked Example] is one kernel per nonempty call, the derived grid and CTA size, the correct full or masked dispatch and zero shared-memory allocation. Check compiled metadata for spills and B200 resource fit. A same-source mismatch keeps this line open even with a numerical PASS. The available B200 control is full-group coverage from the official seed in the Worked Example. Use same-source GPU metadata for structural comparison because the control's GPU footprint is unavailable.

Gate rulings per line are `PASS` with `[MEASURED, job]` evidence, `DEFERRED` only with measured reference reachability under equivalent resources, measured local insensitivity with a mechanism explanation and a named receiving gate, or `INFEASIBLE` under §6. Correctness and topology completion are binary. A line found structurally inapplicable at runtime is removed as `N/A (workload-structural)`.

## 4. Known dead ends

- The incomplete B200 trials in the Worked Example returned runtime errors. Their reported coverage and the local candidate evidence leave the fault stage unresolved. Keep incomplete trials out of promotion.

## 5. Global correctness / performance gate

- Use `bash gpu_entry.sh correctness` for unscoped correctness and `bash gpu_entry.sh all` for the card's complete device timing. The frozen card applies its own tolerances and checks on all workloads. A workload-scoped run is a diagnostic.
- Report workload device time divided by its measured `T_b` and the group device geomean divided by the baseline in §0. Official promotion requires all workloads to pass and time on B200 and the full official SOL to improve on the confirmed best. Preserve the strongest confirmed full-coverage artifact while evaluations are pending.

## 6. Rules

- Use free delivery granularity within the phase. Substeps have no performance gate. The closing gate is its own row. Measure every eligible commit once. Build-phase NEUTRAL rows use compilation and a GPU probe. Apply the watermark ratchet outside measurement noise. For a bundle, join decision IDs with `+`, record shared budgets and knobs, and attribute the revert to the combination.
- Smoke each new high-risk mechanism independently before introducing the next. If the same multi-decision bundle FAILs twice in a row [ESTIMATE, policy trigger], unbundle and temporarily use the conservative form where needed. Record `[PLACEHOLDER: ...]` and `[RESTORED: ...]` and clear the ledger before closing the gate. Freeze the calling signature and topology at M0 closure.
- Mark observed quantities `[MEASURED]` with their source and derived quantities `[ESTIMATE]` with their basis. Preserve the frozen harness. Read the current source, card, permitted local DSL sources, `prior/` and the hardware KB. Reuse prior code only when its license permits it. Oracle bodies, listed forbidden reference source paths, equivalent off-workspace implementations and copied online code invalidate the affected delivery. Kernel implementation bodies belong outside this milestone.
- Before declaring `INFEASIBLE`, compare each failed metric with the reference at an equivalent resource envelope and explain the limiting resource. Meta may stop only through diagnosis `cause_class: INFEASIBLE` with reachability BLOCKED and an optimistic floor above 1.20 × target [ESTIMATE, policy threshold].

### Tightness rules for performance metric lines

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

- Card values [MEASURED, frozen card] are `H = 128` and epsilon `1e-6`. Current `kernel.py` dispatch values are [MEASURED, source inspection of `3bf90b26b64d776de2fb6430b7e247ba59a25d70`]. The launch has one stage [MEASURED, source inspection].

| Batch tier, first matching maximum | Rows per CTA | Warps per CTA |
|---|---:|---:|
| 512 | 1 | 1 |
| 4,096 | 8 | 4 |
| 131,072 | 16 | 2 |
| Above 131,072 | 16 | 4 |

| Workload | Rows [MEASURED, card] | B200 `T_b` ms [MEASURED, card] | CTAs [ESTIMATE, dispatch] | Tail [ESTIMATE, dispatch] |
|---|---:|---:|---:|---|
| wl0 | 192 | 0.003712 | 192 | full |
| wl1 | 24 | 0.003712 | 24 | full |
| wl2 | 32 | 0.003712 | 32 | full |
| wl3 | 4 | 0.003680 | 4 | full |
| wl4 | 1,088 | 0.0041285 | 136 | full |
| wl5 | 136 | 0.0038395 | 136 | full |
| wl6 | 2,528 | 0.0061275 | 316 | full |
| wl7 | 316 | 0.003648 | 316 | full |
| wl8 | 520,128 | 0.0956965 | 32,508 | full |
| wl9 | 65,016 | 0.024864 | 4,064 | masked |
| wl10 | 396,256 | 0.032736 | 24,766 | full |
| wl11 | 49,532 | 0.024064 | 3,096 | masked |
| wl12 | 2,048 | 0.0049765 | 256 | full |
| wl13 | 256 | 0.003648 | 256 | full |

- [MEASURED, official submission 107764] SOL 0.537541 with 11/14 workloads timed. Prioritize SM100 runtime checks for `wl3` (`e971e0cc-d914-424e-a3ea-187e9cec413f`), `wl10` (`a11c12ed-feb2-4b09-a091-5964a86b6b17`) and `wl13` (`d48fe9d2-1e43-418c-835c-0948ee76535b`). All three returned `RUNTIME_ERROR` with empty detail in `prior/B200_CAMPAIGN.json`. Check same-tier controls `wl0` and `wl8` to see whether a failure follows the dispatch tier or only a particular workload.
- [MEASURED, official submission 107784] The latest completed and strongest incomplete submission scored 0.584153 with 13/14 timed. Include its `RUNTIME_ERROR` case `wl6` (`1e5d6f59-edbc-4d45-8edf-5599001cc270`) in the targeted runtime checks, with `wl4` as its same-tier control. Check `wl9` and `wl11` for masked-tail conformance in the full smoke.
- [MEASURED, official submission 106241] The prior seed scored 0.64291 SOL with 14/14 timed [campaign record](prior/B200_CAMPAIGN.json). [MEASURED, local job 1795826116] The current D0.1 Triton source passed the full card on GB300. The iteration ledger records SM100 and SM103 cross-compilation for the full group. SM100 runtime coverage for this source is pending.
