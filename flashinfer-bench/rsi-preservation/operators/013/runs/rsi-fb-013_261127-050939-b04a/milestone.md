# rsi-fb-013 milestone

## 0. Problem statement and target

Batched grouped-query decode over an indirectly addressed KV cache. The frozen workload group and destination-passing ABI come from `eval/leaderboard/problem.json` and `window.toml`.

target_ms: 0.09834686440420982
target_window: device

- Architecture timing anchor [MEASURED] — B200 SOL-ExecBench scoring baseline, `0.11801623728505178 ms` geometric mean, `cupti_kernel_span`, from `arch_baseline.json`. The governor's configured equivalence ratio is `1.20` [ESTIMATE, ratio of the archived baseline to the configured threshold]. The eager definition supplies the correctness reference.
- The timed unit is a call to the destination-passing entry point with the card's cold-L2 protocol and preallocated outputs. Use the whole frozen group and the device-window contract on both sides.
- Use the queried capability and SM count for resource-sensitive choices. The configured local development device is GB300 (SM103, 152 SMs), and the official target is B200 (SM100, 148 SMs). Local comparisons use the card's 1500 MHz graphics and 3996 MHz memory lock. Compile at runtime for the actual device and check that the final route supports SM100. [ESTIMATE, run hardware specifications]

## 1. Problem contract (Math Spec)

- Entry point `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)` writes `output` and `lse` into the supplied buffers.
- For each sequence, the half-open interval in `kv_indptr` selects the ordered page IDs in `kv_indices`. For each query head, use the KV head that owns its contiguous query-head group. The logit for a selected token is `sm_scale × dot(q, k)`. Write the softmax-weighted sum of the selected values and the base-two log of the sum of the exponentiated logits.
- Preserve the definition's input and destination dtypes. An empty interval writes a zero attention vector and negative infinity LSE. Mask padded positions and preserve every live position regardless of page order or page reuse.

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisite | Closing gate |
|---|---|---|---|
| M0 | D0.1 Paged decode foundation | Frozen DPS definition and checked-in starting tree | M0-gate |

Reference [MEASURED] — `arch_baseline.json` has a whole-group device reading and no B200 NCU signature. Local NCU preflight job 1795756249 profiles the supplied starting tree on the card representative. It is a same-device diagnostic comparator for that route. The other routes use launch and page-remap probes for bring-up.

## 3. Decision details

### D0.1 Paged decode foundation [VERIFY: correctness]

- Action — Bring up the frozen DPS entry on the supplied Triton architecture with a direct write for short rows and a partial-write plus merge route where token splitting provides useful parallelism.
- Purpose — Establish a runnable reference-shaped foundation with bounded per-CTA work, grouped reuse of KV data, and correct base-two statistics on every dispatch route.
- Trigger condition — First delivery on the initial tree. Use shape-visible metadata for dispatch and actual device row bounds for the live token intervals.
- Cost — Split routes allocate FP32 partial vectors and log sums and issue a merge launch. Grouped routes carry padded query lanes and a compiler-managed operand conversion. Scratch capacity and launch resources scale with the chosen work partition.
- Depends on — Root decision. It takes the frozen input/output and workload contracts as inputs.

**Architecture contract**

- Reuse the checked-in `kernel.py` wherever the GPU checks confirm its contract. The supplied `prior/submission.py` matches that starting tree. Its manifest designates it as the initial kernel and records an unknown license. Use it as architectural evidence without importing new source from it.
- Keep the query fragment and FP32 online maximum, denominator, and output accumulation local to the owner of a sequence or split and query-head group. Use BF16 operands for the grouped MMA path and preserve the FP32 statistics, accumulation and merge. Use the existing head-local reduction for the tiny rows. For split routes, the only cross-kernel payload is a normalized FP32 partial vector and an FP32 base-two partial LSE per head and slot. An empty or inactive slot contributes zero mass. The merge covers exactly the row's live interval and writes both frozen destinations.
- Use cooperative CTA tiles with token and query-head ownership, compiler-chosen lane layouts, and a CTA-local attention reduction. The direct route produces one kernel activity and a split route produces a partial kernel followed by a merge [ESTIMATE, dispatch accounting from the starting tree]. The merge must observe completion of the partial writes. On a device/toolchain combination without the optional programmatic launch dependency, use ordinary same-stream launch ordering for the same partial ABI.
- [SYNC: none] The starting topology has no dedicated intra-CTA producer role. [PHASE: none] There are no independently phase-staggered consumer groups. [GATHER: prefetched] Issue order is a tile-wide page-ID batch before the dependent K/V gathers. Both operands reuse that batch. This is within-tile batching in the consumer CTA. There is no separate producer empty-buffer wait. Inspect compiled issue order as report evidence.
- Live-set and issue sequence [ESTIMATE, starting-source data dependencies] — Q and the running FP32 output and row statistics span token tiles. The feed segment owns at most the current compute tile's index/address work and current consumer K/V fragments, plus the configured compiler supply stages. In the score segment, the query-by-token score feeds the row reduction. The weight conversion ends the FP32 score/weight tile's lifetime after the denominator update. The packed weight tile and V tile feed the value MMA with the rescaled output accumulator. Keep a single live softmax tile per consumer. If spilling occurs, check for retained score/weight copies and excess operand liveness before changing the tile. The starting tree establishes these dependencies. Cross-chain overlap and register-allocation values require compiler or GPU evidence.

**Intermediate consumption-path ledger**

| Producer → consumer | Produced ownership / required A ownership | Ruling, buffer and access atoms | Basis and falsification |
|---|---|---|---|
| Grouped QK → PV, direct and split | Query rows × token columns / query rows × token reduction axis, after the softmax transform | [SOURCE: smem] Compiler-managed packed weight exchange, `STSM` → `LDSM`. The consumer MMA reads the resulting register fragment. | [MEASURED, local GB300 smoke build] The direct and chunked cubins have these access atoms and the PTX associates the matrix shared exchange with the BF16 probability conversion. This path pays for the layout conversion. Inspect the target build's operand conversion and query the shared allocation. A register-only conversion or a different exchange atom falsifies the seed transcription for that specialization. |

The tiny route and the final merge have no MMA-to-MMA payload. K and V operand staging is compiler-managed. The packed weight exchange is the sole explicit exchange budget in this ledger. The expected compute family for the grouped routes is the seed's warp MMA lowering [MEASURED, local smoke build]. The worked example lists the initial launch and tile settings.

### M0-gate — Mandatory Gate

- [ ] **Whole-machine smoke certificate.** Before submitting the separate gate row, use a passing `PROBE_REQUEST` on the delivery tree to lower and complete every dispatched kernel at real card shapes, including both parts of every split route. Synchronize each call and record the job and `max_diff=n/a`. The locked GB300 starting-tree bring-up completed the whole group [MEASURED, local smoke, 2026-11-27 UTC]. The student certificate applies to the delivered lineage.
- [ ] **Correctness and continuity** [VERIFY: correctness]. Both outputs pass the frozen card across all workloads. In the split routes, the merge output must respond to changing valid KV inputs. Use the card's per-tensor diffs to investigate constant output, and check active ranges, scratch initialization and write visibility.
- [ ] **Mechanism-verification line** [VERIFY: correctness]. In an on-device data-dependent gather probe, physically permute K and V pages and apply the inverse mapping to the page IDs in the same workload. Both output buffers must match the unpermuted call with zero difference [ESTIMATE, a bijection preserves the ordered logical KV rows]. Exercise the tiny, grouped direct and split branches. The supplied tree passed this check on the local GB300 representative cases in the worked example [MEASURED, local page-remap probe, 2026-11-27 UTC].
- [ ] **Launch conformance** [VERIFY: ncu-direct]. Check GPU launch records for the direct and split activities in D0.1, using the smoke probe's GPU launch trace when the automatic profiler is off. Check that the grouped direct representative uses the seed block and grid in the worked example, and a nonzero shared allocation consistent with the weight exchange. Investigate missing or extra launches or a resource mismatch before close. The launch counts follow from dispatch accounting [ESTIMATE] and the representative footprint comes from the local preflight [MEASURED].
- [ ] **Indirect-feed profile when collectable** [VERIFY: ncu-direct]. On the same locked GB300 representative and grouped direct specialization, check `stall_long_sb` against the worked-example preflight band. The frozen run disables automatic NCU and has no B200 NCU anchor. If the profile cannot be collected at runtime, use the page-remap mechanism probe above and record the profiling line as structurally inapplicable per the Gate ruling. Retain compiler issue order as report evidence.

**Gate ruling** — Record a clean PASS on one line with the observed job and [MEASURED] reading. When a mechanism misses, attribute the miss before closing even if the timing threshold is met. DEFERRED requires measured reference reachability within the same resource envelope, measured local non-response with explanation, and a named receiving milestone with a falsification check. Correctness and structural completion are rigid. INFEASIBLE requires the Rules evidence. N/A removes a line found structurally inapplicable at runtime. Close every deferred line at the last structural gate. M0 closes on this checklist. The global device target in §5 is the driver threshold.

## 4. Known dead ends

The run has no student trajectory rows. The first iteration exhausted at the missing milestone before any evaluation. [MEASURED, `run.log`, iteration 0]

## 5. Global correctness / performance gate

- Use the frozen card's per-output tolerances and verdict, including its negative-infinity handling for LSE. Require full group correctness.
- Use the §0 governor threshold with the complete device-window geometric mean. Verify timing coverage and `cupti_kernel_span` before comparing with the B200 scoring anchor. The supplied starting artifact's prior B200 record reports missing timing activity on part of the group. Investigate missing activities separately from correctness or unsupported compilation. [MEASURED, `prior/baseline-b200.json`]
- For the grouped direct route, inspect feed-issue order and dependent page addressing if the scoreboard diagnostic rises. If the launch footprint differs, inspect dispatch and the partial ABI before interpreting performance.

## 6. Rules

- The decision is a delivery unit. Run build self-checks locally and submit `M0-gate` alone. Build-phase decision rows can be NEUTRAL. After correctness passes, record one reading per delivery, reusing the same-tree reading where the driver allows it. Mount launch-sensitive mechanisms one at a time with a smoke after each. If a bundle fails twice consecutively, unbundle it before retrying. Track any failure-triggered substitution with `[PLACEHOLDER: ...]` and its restoration with `[RESTORED: ...]` before closing the gate.
- If delivery later bundles multiple decisions, record their joined IDs and the shared resource budgets. Attribute a bundled verdict to the bundle. Revert independent regressions outside measurement noise. Freeze the DPS signature and the stated resource topology at M0 close.
- Label measured readings [MEASURED] with source or job and analytical expectations [ESTIMATE] with their basis. A gate reading belongs to the tree that produced it.
- Read this milestone, the frozen evaluation card, the checked-in starting tree, licensed material in `prior/`, and the hardware KB. Oracle source, reference-source paths, and other runs' solution trees are forbidden to the student. External public material is for mechanism understanding. Reject copied implementation bodies and changes to the frozen judge or clock. Certify hardware-interface examples on GPU before admitting them into the KB.
- An INFEASIBLE ruling requires a metric-by-metric comparison and an optimistic reachable floor above the driver's reachability margin. Escalate it through the meta diagnosis for a stop ruling.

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

- The frozen card has 48 workloads with 32 query heads, 8 KV heads, head width 128, page size 1, BF16 Q/K/V and output, and FP32 LSE. Each KV head owns 4 query heads. The group contains batch sizes 1, 16 and 64. [MEASURED, frozen card coverage and contract]
- Starting settings below are the supplied dispatch values [ESTIMATE, `kernel.py` starting configuration]. Stages are initial compiler settings.

| Route / example | Live heads per CTA | Token tile / split or chunk | CTA warps / initial stages |
|---|---:|---|---|
| Tiny, `wl3` | 1 | Next power-of-two extent of row capacity | 1 warp |
| Grouped direct, `wl0` | 2 | Next power-of-two of index count, minimum 16, no split | 4 warps / 1 stage |
| Grouped split, `wl5` / `wl6` | 2 / 4 | 64-token tile, caps 8 / 12 splits, minimum chunks 64 / 32 | 4 warps / 2 stages |
| Chunked split, `wl16` / `wl20` / `wl32` | 4 | 64 / 32 / 64 token tiles, chunks of 64 / 128 / 256 | 4 / 2 / 4 warps, 1 / 2 / 2 stages |

- The grouped query axis is padded to 16 rows for the seed lowering. The grouped split merge owns 2 heads per CTA and the chunked merge owns 4. [ESTIMATE, starting launch configuration]
- GB300 `wl0` preflight [MEASURED, job 1795756249] — the grouped direct launch footprint was 16 CTAs with 128 threads per CTA and 40960 bytes of dynamic shared memory. The largest observed `stall_long_sb` was 4.39. A same-device diagnostic bound of 5.49 [ESTIMATE, 1.25 × 4.39, rounded] catches gross serialization while allowing preflight dispersion. It applies to the matched representative.
- Starting-tree local GB300 smoke [MEASURED] synchronized all 48 workloads under the card clock lock. The separate page-remap probe passed with exact matching outputs for `wl3`, `wl0`, `wl5`, `wl6`, `wl21`, `wl16`, `wl24` and `wl32`. These are launch and mechanism readings.
