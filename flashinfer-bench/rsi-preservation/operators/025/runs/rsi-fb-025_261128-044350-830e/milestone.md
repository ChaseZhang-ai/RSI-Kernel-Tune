# RMSNorm milestone

## 0. Problem statement and target

- Compute destination-passing RMS normalization for the complete workload group in `eval/leaderboard/problem.json`. Shape values are in Worked Example.
- [MEASURED] The architecture timing reference is the official B200 scoring baseline T_b in `arch_baseline.json`. Its workload geomean is 0.014883222483670928 ms in the `cupti_kernel_span` device window. The card’s eager definition is the correctness reference. The B200 timing reference has an empty NCU signature and kernel list.
- The run uses the device target configured by `../../task/task.toml`. The card times a single call with cold L2 and measures the CUPTI kernel span. Official candidate comparisons use B200 SOL and full coverage.
- B200 (SM100) defines the resource envelope in `prior/HARDWARE.md`. GB300 (SM103) supplies local correctness and diagnostics. Resource and throughput models use the B200-normalized ceiling for the actual instruction path.

target_ms: 0.0020090193
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states` | B × H | BF16, rows indexed by the supplied strides |
| `weight` | H | BF16, shared across rows and indexed by its supplied stride |
| `output` | B × H | BF16, caller-allocated, with the supplied output strides |

For each row, compute the mean of the squares over all H columns. The result at each column is the input times the reciprocal square root of (that mean + epsilon), times its channel weight. Promote inputs to FP32 for the square, sum, scaling and weight multiply. The BF16 cast is at the output. The frozen entry point is `run(hidden_states, weight, output)`.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate |
|---|---|---|
| M0 | D0.1 — establish the fused resource topology and reproduce the failed dispatch | M0-gate |

D0.1 is the sole DAG node and has no predecessors. M0 fixes the API and resource topology. The B200 baseline measures timing only. The seed supplies the starting architecture and the campaign failure supplies the validation case.

## 3. Decision details

### D0.1 Fused row reduction with bounded CTA replication [VERIFY: correctness]

- **Action**: Fuse each full-width FP32 row reduction with normalization and BF16 writeback in one Triton launch, with independently computed row statistics for CTAs that own disjoint output partitions.
- **Purpose**: For small grids, use otherwise idle SMs to increase output parallelism. For larger grids, use whole-row ownership to avoid rereading the activation for replicated reductions.
- **Trigger condition**: Deliver in M0. Use partitioned ownership when the seed’s batch regime qualifies, the partition divides H, all addressing requirements for the chosen specialization hold, and B × P fits the effective SM count. Otherwise use the stride-aware whole-row path. Validate the exact failed-workload dispatch in Worked Example before closing M0.
- **Cost**: [ESTIMATE] Each partitioned row does P full activation reads and reductions, with a single output writer for each column. The full input row stays live through the reduction at CTA scope. Budget registers and reduction scratch for all simultaneously resident CTAs.
- **Depends on**: none (DAG root).

**Resource-topology contract**

- **Algorithm and ownership**: A nonempty call launches a single GPU kernel with B × P CTAs, each responsible for one full row reduction and one contiguous logical H/P output interval. P is one for whole-row ownership. There is no inter-CTA statistic exchange, intermediate tensor ABI or global workspace. Addresses are affine in row, column and tensor strides. Handle an empty batch without launching. [ESTIMATE] The topology follows the seed matching official submission 107711 in `prior/B200_CAMPAIGN.json`. Its full official score is [MEASURED] 0.720692.
- **Warp roles and allocation**: All warps in a CTA cooperate on the row reduction and output. Use the seed’s regime values in Worked Example. Resolve the SM count from the device at runtime and clamp `FK_TARGET_SMS` to the device count when set. Size the replicated grid using that count. Use the supplied B200 limits for the CTA, concurrent registers, shared memory, warps, threads and HBM, with allocation rounding and the strictest residency limit. Use no cluster or tensor memory. Confirm SM100 compilation for the exported artifact and record actual launch dimensions, shared bytes, registers and spills by dispatch.
- **Intermediate consumption-path ledger**: No MMA-produced operands feed another MMA. The planned shared exchange buffer inventory is empty. Account separately for compiler-generated intra-CTA reduction scratch, whose logical payload is warp partials and the final scalar. There is no staged tile, explicit exchange access atom or cross-role handoff. [SYNC: none] [GATHER: none] [PHASE: none].
- **Issue order and live set**: [ESTIMATE] During reduction, allow the distributed FP32 activation tile and intra-CTA partials to coexist. The logical activation budget is H FP32 words per CTA, distributed across the CTA threads, with up to one scalar partial per warp and one final row scalar. Across the reduction-to-output boundary, retain the activation fragment and one row inverse RMS scalar. Weight and output fragments are scoped to owned columns, including any weights issued early in the partitioned path. End partial live ranges at the completed reduction and retire the FP32 output fragment at BF16 conversion. Use compiler resource metadata to check the physical live-set budget. On spill, shorten temporary lifetimes and remeasure within the same topology. Persistent spilling or a launch outside the B200 envelope falsifies the proposed resource fit.
- **Unverified reference mechanisms** [VERIFY: none]: The B200 reference has no per-kernel NCU signature. Its launch footprint, shared-memory access atoms and scratch footprint, register residency and spills, operand issue order and overlap, stall attribution, and cache/DRAM behavior are unverified. The source-derived candidate topology and SM103 diagnostics do not establish these B200 reference mechanisms. Use a direct candidate launch trace and resource report for the gate below.
- **Regression evidence**: [MEASURED] Official B200 submission 107859 reported 0.678736 SOL, timed 13 of 14 workloads, and returned `RUNTIME_ERROR` on the workload identified in Worked Example. The grader supplied no error detail. Compare the seed and candidate dispatch and record the first failing stage (compile, load, launch, synchronization or comparison), along with grid, CTA size, resource metadata, dtype, strides and pointer alignment. Local GB300 job 1795841369 passed the card’s correctness check on the current candidate, including the affected workload [MEASURED]. Official submission 107938 was pending in the supplied feedback.

### M0-gate — Gate

- **Entry prerequisite — whole-machine smoke certificate**: Run every delivery kernel through lowering and a completed, synchronized launch on the real card shapes. For the failed-workload case, require an SM100 GPU launch that completes on the exact candidate. Cite the official B200 per-workload result or an SM100 smoke job for that artifact. SM100 cross-compilation and SM103 smoke are separate prechecks.
- **Correctness** [VERIFY: correctness]: Use the frozen card comparator on the complete group. Require an SM100 correctness pass for the same failed-workload case on the exported candidate. An official B200 result timing that workload is evidence when the grader has passed its correctness check. Keep M0 open while this evidence is pending.
- **Mechanism-verification line** [VERIFY: correctness]: A launch/ownership probe must record one GPU kernel launch for a nonempty call, the expected B × P grid and CTA size for its regime, complete disjoint ownership of the output and zero unowned or multiply-owned elements [ESTIMATE] from the row/partition contract. Exercise both partitioned and whole-row dispatch, including the case in Worked Example. Check the SM100 compiler resource report against the B200 envelope. Unexpected launch count or geometry, invalid ownership or out-of-budget resources falsify the topology even if output correctness passes. This line checks the candidate directly because the reference has no launch/resource signature.
- **Rulings**: Record PASS with a measured job or official submission ID. DEFERRED requires same-resource measured reference reachability, measured nonresponse of local levers with a mechanism explanation, and a named receiving gate with a falsification test. M0 owns these checks and closes them here. INFEASIBLE requires the ref comparison in §6. N/A removes a line only when runtime evidence establishes structural inapplicability. A missing SM100 verdict leaves the required launch and correctness lines open.

## 4. Known dead ends

| Decision | Symptom | Evidence | Retry precondition |
|---|---|---|---|
| D0.1 | Official SM100 runtime error on the Worked Example case despite earlier successful cross-compilation | [MEASURED] `prior/B200_CAMPAIGN.json`, submission 107859 | Collect candidate SM100 launch and card correctness evidence for the exact workload. Attribute any repeat failure before another retry. |

## 5. Global correctness / performance gate

- Keep `eval/leaderboard/problem.json`, `eval/leaderboard.py`, and the window contract intact. Use the official comparator, inputs, tolerance, workload coverage and timing. Confirm the selected SM100 path and the resource envelope for all official dispatches.
- M0 closes on smoke, correctness and topology conformance. Use the §0 board timing reference for device latency reporting and official full-coverage B200 SOL for candidate ranking. Reported SOL from an incomplete trial serves as workload failure evidence. The public leader is [MEASURED] 0.90406 in the supplied feedback.

## 6. Rules

- Delivery granularity is free. Build-phase substeps use compile and local GPU self-check evidence. After green, measure each delivery once and record the source. Submit each closing gate as a separate row. For a multi-decision delivery, join the IDs with `+` and record shared resource budgets. Rule and revert the delivery as a unit.
- Mount high-risk mechanisms one at a time with one smoke per mount. If the same whole-machine bundle FAILs twice in a row, unbundle it and record any temporary conservative replacement with the required placeholder marker. Clear the placeholder ledger before closing the gate.
- Mark observations `[MEASURED]` with their source and derived expectations `[ESTIMATE]` with their basis. After M0 closes, its API and topology are frozen. Use `prior/HARDWARE.md` for hardware bounds in every local diagnostic and B200 candidate.
- Allowed reading includes the card, run inputs, `prior/` and `hw_kb/triton/`. Reference implementation bodies outside the allowed inputs are forbidden. Reuse prior source only with a permitting license. Public material may inform mechanism descriptions. Reject copied online code or an implementation body transcribed from an oracle into the milestone.
- INFEASIBLE requires a metric-by-metric comparison to the reference at the same resources and evidence of a limiting mechanism. Only meta’s INFEASIBLE diagnosis stops the loop on this ground.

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

- Card scope from `eval/leaderboard/problem.json` (fixed dimensions and types). H = 4096, epsilon = 1e-5, and the official rows per workload from wl0 through wl13 are 7, 1, 34, 170, 14418, 11832, 64, 16, 10827, 8804, 63, 79, 14509 and 15.
- [ESTIMATE] Starting parameters from the verified B200 seed in `prior/submission.py` (matching the source hash of submission 107711). The supplied B200 SM budget is 148. P is the nominal output partition count before applying the dispatch predicates. Start with one Triton stage for the single row tile, with no producer pipeline.

| Rows B | P | Warps/CTA | Rows per CTA |
|---|---:|---:|---:|
| 1–16 | 8 | 16 | 1 |
| 17–64 | 2 | 16 | 1 |
| 65–256 | 1 | 16 | 1 |
| Above 256 | 1 | 4 | 1 |

- [ESTIMATE] Mandatory SM100 reproduction is wl13, UUID `9d403d2b-7859-4dab-aaf4-12e53c555001`, with 15 × 4096 BF16 activations and output and 4096 BF16 weights. The card constructs contiguous tensors. Record the observed strides and pointer alignment at launch. On the 148-SM budget, the seed dispatch is grid (8, 15, 1) with 120 CTAs of 512 threads. Each CTA reduces all 4096 columns and owns a 512-column output interval. A failed dispatch predicate selects a 15-CTA whole-row grid. Record the actual dispatch before the synchronized launch and comparison.
- [ESTIMATE] At 512 threads, one CTA must fit within the B200 register-file limit of 65,536 words, giving a ceiling of 128 registers per thread before allocation rounding. The corresponding ceiling for the 128-thread streaming CTA is the hardware per-thread limit of 255 before rounding. Respect the 48 KiB default shared-memory budget per CTA for reduction scratch. Verify resident CTAs using rounded resource usage and the minimum of the register, shared-memory, warp, thread and CTA limits in `prior/HARDWARE.md`.
- [MEASURED] The official B200 timing baseline for wl13 is 0.0075845 ms (T_b, from the card). Submission 107859’s workload failure is the reason for the explicit SM100 check.
