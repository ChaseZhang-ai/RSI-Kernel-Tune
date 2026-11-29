# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- Deliver destination-passing Fused Add + RMSNorm across the official FlashInfer workload group in `eval/leaderboard/problem.json`. The frozen card supplies the correctness reference, benchmark (`eval/bench.py`), and profiler entry (`eval/ncu_run.py`).
- [MEASURED, `arch_baseline.json`] The official B200 scoring baseline `T_b` is 0.0062792266902288955 ms as a device-window geometric mean. The configured stop target in `task/task.toml` uses the geometric mean of the board's per-workload `T_SOL` values [MEASURED, frozen card].
- Measure the CUPTI kernel span within the frozen calling boundary in `window.toml`. Record host enqueue separately. Apply the B200 SM100/SM100a ceilings in `prior/HARDWARE.md` on both the target and the local GB300 SM103. Local observations establish conformance. Official B200 full-group results establish SOL.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` | BF16, contiguous rows |
| `weight` | `[H]` | BF16, contiguous, shared across rows |
| `output` | `[B, H]` | BF16, contiguous rows, supplied by the caller |

- `run(hidden_states, residual, weight, output)` writes the caller's output in place and preserves the inputs.
- For each row, add `hidden_states` and `residual` in FP32. Compute the mean square of this sum in FP32. Divide each sum element by the square root of its row's mean square plus epsilon, multiply by the column weight in FP32, and round to BF16 for the output. The fixed epsilon is in the Worked Example.

## 2. Decision DAG + phase order

- **M0 — Fused Triton foundation.** `D0.1` is the sole decision. Qualify the delivered dataflow, ownership, and reduction topology on the current first-green tree, then file the separate `M0-gate`.
- The board's scoring-reference topology is **unverified**. `arch_baseline.json` contains timings with no NCU or kernel signature. The Worked Example identifies the measured current-run topology anchor and its scope.

## 3. Decision details

### D0.1 — Fused row ownership and CTA resource-topology contract

- **Action** — Qualify the delivered single-launch Triton fusion with CTA-local FP32 row reduction, disjoint output ownership, and one CTA-local reduction scratch allocation.
- **Purpose** — Keep the FP32 add and normalization in one device invocation, spread sparse rows over the target SM budget, and reuse weights across rows in the streaming route.
- **Trigger condition** — The current D0.1 tree has a full-group correctness KEEP and is awaiting M0 topology closure.
- **Cost** — Sliced CTAs repeat input reads and the full-row statistic for each replica. Streaming CTAs keep several independent row fragments live. The contract costs a shared FP32 partials allocation and two CTA rendezvous [MEASURED, cubins in Worked Example]. The launch and register budgets are recorded there.
- **Depends on** — None.

- **Ownership** [VERIFY: ncu-direct] — A sliced CTA reduces the complete row but owns only its designated output columns. Cap total replica work using the queried SM count clamped by `FK_TARGET_SMS` when supplied. A whole-row or streaming CTA owns a complete row or a contiguous row tile. Mask the input and output rows beyond the batch. The grids are nonpersistent.
- **Rulings** [SYNC: none] [GATHER: none] [PHASE: none] — One CTA thread team performs each reduction. Its intra-CTA rendezvous protect current-tile statistics. Addresses are affine within each slice or row, with no index feed or separate consumer warpgroups. MMA-to-MMA consumption ledger is N/A. The CTA-local intermediates are ruled below.

| Producer → consumer | Residence and buffer endorsement | Store atom | Load atom | Basis and falsifier |
|---|---|---|---|---|
| FP32 row add → sum of squares and output normalization | Lane registers. The owned FP32 add fragment remains live for normalization. | N/A | N/A | Falsified by an additional shared or global add-fragment exchange, or by a BF16 rounding boundary before normalization. |
| Warp sums → CTA merge | [SOURCE: smem] CTA-owned FP32 partials scratch, disjoint slots per row. Lifetime starts at warp-partial publication. | Predicated scalar `STS` [MEASURED, current D0.1 cubins] | Predicated scalar `LDS` [MEASURED, current D0.1 cubins] | The first CTA rendezvous orders partial publication before the merge. A read before publication or a second reduction buffer falsifies the ruling. |
| Merged row totals → lane-local inverse RMS | [SOURCE: smem] Reuse the first partial slot in each row. Scratch lifetime ends at the final statistic read. | Predicated scalar `STS` [MEASURED, current D0.1 cubins] | Scalar broadcast `LDS` [MEASURED, current D0.1 cubins] | The second CTA rendezvous orders the current tile's merged totals before the broadcast. A misplaced wait, additional scratch, or cross-CTA handoff falsifies the ruling. |
| Inverse RMS and weighted result → output store | Lane registers through final BF16 conversion, then caller-owned output. | N/A | N/A | The conversion ends the upstream FP32 output live range. A materialized FP32 output or retained FP32 copy after conversion falsifies the contract. |

| Segment | Issue order and wait target [MEASURED, current D0.1 cubins] | Allowed coexisting live sets |
|---|---|---|
| Load and local reduction, through first rendezvous | Issue the weight loads before warp-partial publication, during the local reduction sequence. Publish all current-tile row partials and rendezvous before the merge reads them. | Input and owned FP32 add fragments, weight fragments, addresses and predicates, lane and warp reduction temporaries. Retire input-only values after the add and square-only values after local accumulation. |
| CTA merge, through second rendezvous | Read the current tile's partials, merge via warp shuffles, then publish the totals into reused slots and rendezvous before the broadcast reads them. | Retain owned add values, weights and output addressing. Merge temporaries die after publication. |
| Broadcast, scale and store | Read merged totals, form inverse RMS and apply it with the weights. Convert to BF16 and store. Both waits serve this tile. There is no previous tile, prewarm, or asynchronous MMA chain. | Owned add and weight values, scales, output addresses and predicates, and conversion temporaries. Retire the FP32 result as it is converted. |

- **Live-set caps and spill response** — Use the measured per-segment live GPR maxima in the Worked Example as conservative upper bounds on the non-accumulator working set for the evidenced variants. If a cap is missed or spill appears, shorten addressing and predicate lifetimes, then release weight and conversion temporaries as soon as their consumers retire while preserving the handoff order. A persistent miss falsifies the topology and returns to meta before closure.
- **Candidate rulings** — Accept fused lane-local FP32 add, statistics and normalization with one CTA scratch allocation for row-statistic exchange. Reject a register-only inter-warp handoff for this compiled topology because both evidenced consumers read the CTA scratch. Reject global intermediate storage and a split reduction/normalization launch because the first-green tree satisfies the output contract with one launch and no cross-CTA exchange. Reject a BF16 add intermediate before the statistic because the frozen math requires FP32. These rulings describe the current M0 tree. The board-reference topology is unverified.

### M0-gate — Gate checklist

- [ ] **Entry prerequisite — whole-machine smoke.** Record one synchronized launch for every official workload on the delivered source. A same-source scoped card probe can supply the certificate.
- [ ] **Correctness** [VERIFY: correctness] — Record the frozen card's full-group PASS. File `M0-gate` separately from D0.1. Record the device-window geomean against §0 as a reading. M0 has no absolute latency threshold.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Compare each route against the current-run measured signature in the Worked Example. Require one device kernel per call, the route's block/grid and static/dynamic scratch footprint, and `spill_ld_sectors = 0` and `spill_st_sectors = 0`. Apply the register ceilings in the Worked Example [ESTIMATE, B200 occupancy budget]. Use workload-scoped NCU where available. For unprofiled routes, a same-source synchronized launch certificate plus compiled geometry, shared-memory metadata, and a zero stack/local allocation probe can supply the footprint evidence. Cross-check the compiled SM100 resources. An extra launch, unexpected scratch, incorrect ownership geometry or spills blocks closure even after a correctness PASS.
- [ ] **Topology probe verdict** — Attach the same-source compiled-artifact reading for both scalar access legs, current-tile wait targets and the paired segment bill. Require both scratch edges in the stated order, no unendorsed scratch and no live-set cap miss. Report disassembly as probe evidence. Tensor-pipe overlap is N/A for this FP32 reduction.

| Gate ruling | Required record |
|---|---|
| PASS | One line per check with the measured result and job or probe artifact. |
| DEFERRED | A deferrable metric requires measured same-envelope reference reachability, measured unresponsive local levers with a mechanism explanation, a named receiving milestone, and a falsification test there. Correctness and topology completion are rigid. Resolve every outstanding item at the final gate. |
| INFEASIBLE | Record measured reachability, resource evidence, and the falsified predicate per §6. Give each outstanding item its final ruling and stop if an applicable item is infeasible. |
| N/A | Record the runtime evidence of structural inapplicability. |

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] The previous official runtime errors map to the workloads recorded in the Worked Example. Their grader records identify the failed cases with no diagnostic detail.

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Correctness | Every frozen workload passes the card's shape, dtype, sanity and numeric checks. Use workload tolerances and the frozen harness defaults [MEASURED, `eval/leaderboard.py`]. |
| Topology | Smoke, correctness, the one-launch scratch/spill signature and the paired order/live-set probe are required at M0. If inspecting smem traffic, high bank conflicts point to access layout. High wavefront volume with low conflicts points to redundant scalar landing or staging. |
| Timing | Use full-group geometric mean on §0's device window and compare like windows. Judge speed on full-coverage official B200 SOL. |

## 6. Rules

- Deliver dependencies in order and file each gate separately. During build, compile and probe each step. After first green, measure every code-changing delivery. A notes-only gate can reuse a qualifying same-tree reading. For a bundle, join decision IDs with `+` and record the shared knobs and resources.
- Smoke-test newly mounted high-risk mechanisms individually. If the same bundle fails twice in a row, unbundle it before retrying. Use the required `[PLACEHOLDER: <id> → <real form>]` and `[RESTORED: <id>]` ledger markers for any temporary form and restore it before gate closure.
- Use [ESTIMATE, template A.6] ±1% as timing noise for like-for-like readings. Revert clear measured regressions. Identify the job or artifact behind each `[MEASURED]` number and the basis behind each `[ESTIMATE]`. Freeze the entry signature and resource topology at M0 PASS.
- Work from the frozen card, the workspace implementation and allowed prior material and KB entries. Preserve source license terms. Oracle and teacher-only reference source access is prohibited. Public references may inform original work. Keep online code and optimized kernel bodies out of milestone, KB and probe material as required by their respective disclosure rules.
- Rule reachability metric by metric. Diagnosis may stop through `cause_class: INFEASIBLE` when reachability is BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, template A.6]. A measured same-envelope reference meeting the metric supports repair or evidenced deferral. The final structural milestone must close or declare INFEASIBLE for all remaining deferred checks.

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

- Frozen parameters are `H = 2048` and `epsilon = 1e-6` [MEASURED, frozen card]. The launch table describes `424674d22a87361867831638e71b25f557734541` with `FK_TARGET_SMS=148`. The compiler stage setting is 1 [MEASURED, SM103 metadata]. It is a starting value.
- [MEASURED, job 1795808060] This GB300 tree passed all seven workloads on the frozen card at a device-window geomean of 0.0057 ms, SM 1500 MHz and memory 3996 MHz. Job 1795808219 profiled the representative `wl0` with one kernel per call, 48 CTAs of 128 threads, 0 static and 16 dynamic shared bytes, zero shared bank conflicts and zero spill sectors.
- The expected grids and block sizes below are derived from the delivered launch policy [ESTIMATE, source and workload axes]. The dynamic scratch column comes from the SM103 JIT metadata [MEASURED, job 1795808060 cubins]. The current run has full-group execution evidence, representative NCU, and compiled artifacts across the routes.

| Workload | Batch rows | B200 `T_b`, ms [MEASURED, card] | Route | Rows per CTA | Replicas per row | Grid CTAs | Threads per CTA | Dynamic shared bytes per CTA |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| wl0 | 6 | 0.003280 | Sliced | 1 | 8 | 48 | 128 | 16 |
| wl1 | 1 | 0.003264 | Sliced | 1 | 16 | 16 | 128 | 16 |
| wl2 | 34 | 0.0031995 | Sliced | 1 | 2 | 68 | 128 | 16 |
| wl3 | 79 | 0.003072 | Whole row | 1 | 1 | 79 | 128 | 16 |
| wl4 | 16254 | 0.0385445 | Streaming, two valid tail rows | 4 | 1 | 4064 | 256 | 128 |
| wl5 | 12383 | 0.0318875 | Streaming, three valid tail rows | 4 | 1 | 3096 | 256 | 128 |
| wl6 | 64 | 0.002976 | Whole row | 1 | 1 | 64 | 128 | 16 |

| Route | GB300 load and local reduction | GB300 CTA merge | GB300 broadcast and store | Offline SM100 load and local reduction | Offline SM100 CTA merge | Offline SM100 broadcast and store |
|---|---:|---:|---:|---:|---:|---:|
| Sliced, maximum across replicas | 29 | 22 | 22 | 29 | 22 | 22 |
| Whole row | 35 | 33 | 34 | 35 | 33 | 34 |
| Streaming | 54 | 48 | 51 | 53 | 47 | 51 |

- [MEASURED, job 1795808060 SM103 JIT artifacts and offline SM100 builds] The segment table uses `nvdisasm -lrm count` maxima of total live lane GPRs per thread, partitioned at the two compiled CTA rendezvous. The 16-byte scratch holds four warp partials for one row. The 128-byte scratch holds eight warp partials per row for four rows. On each target, both consumer legs use scalar `STS` and `LDS`. All inspected cubins have zero stack/local allocation and Triton metadata reports zero TMEM. Raw artifacts are in `/tmp/rsi-fb-001-192905-topology.LhhBOd` under `current-sm103/` and `*.sm100.*`. The SM100 build validates compilation. Official execution of this tree is unverified.
- [ESTIMATE, B200 limits in `prior/HARDWARE.md`] Apply `regs_per_thread <= 32` for sliced, `<= 48` for whole-row, and `<= 64` for streaming CTAs. A residency budget of 16 sliced CTAs, 8 whole-row CTAs, or 4 streaming CTAs per SM uses at most 65,536, 49,152, or 65,536 registers respectively, accounting for 64, 32, or 32 warps and 256, 128, or 512 dynamic shared bytes before allocation rounding. The caps assume no cluster, TMEM, or native workspace. The largest BF16 input/output footprint is 199,733,248 bytes [ESTIMATE, `2 × (3BH + H)`]. The card's B200 memory cap includes framework allocations.
- [MEASURED, `prior/B200_CAMPAIGN.json`] Official submission 107456 timed six workloads and reported a runtime error on `wl3` (`7fd454c3-9611-4376-a920-3d1c30639790`). The earlier official submission 106670 failed at `wl6` (`1602b8db-16e2-4d3f-b63d-68d4ee32e2cc`). Both take the current whole-row path and pass locally on the new tree. The best confirmed full-coverage B200 seed is submission 106232 at SOL 0.615563 against the recorded leader at 0.721444. The pending replication trial is a separate artifact.
