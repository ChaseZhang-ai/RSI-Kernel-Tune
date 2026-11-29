# rsi-fb-025 milestone

## 0. Problem statement and target

- Fused, destination-passing RMS normalization over independent rows. The workload group and input contract come from `eval/leaderboard/problem.json`.
- Target hardware is NVIDIA B200 (SM100). GB300 (SM103) is used for correctness, compatibility and diagnostic profiling. Use the B200 envelope in `prior/HARDWARE.md` for every candidate, including local launches. Official full-coverage B200 SOL determines ranking and promotion.
- [MEASURED, B200 SOL-ExecBench scoring baseline, `arch_baseline.json`] The group geometric mean of `T_b` is 0.014883222483670928 ms in the device window (`cupti_kernel_span`).
- [MEASURED, B200 board `T_SOL`, `eval/leaderboard/problem.json`] The configured stop threshold in `task.toml` is the rounded geometric mean of the card's per-workload `T_SOL`. Equivalence requires the group to meet this same-window threshold and pass card correctness.

target_ms: 0.0020090193
target_window: device

## 1. Problem contract (Math Spec)

- Interface — `run(hidden_states, weight, output)` writes the caller's output. Input and output are BF16 matrices with the same logical dimensions. The BF16 weight vector spans the row width. Honor the tensor strides.
- For row $r$ of width $H$, let $q_r = H^{-1}\sum_j x_{rj}^2$ and $s_r = (q_r + \epsilon)^{-1/2}$. Store $y_{rj} = (x_{rj} s_r) w_j$ in BF16. Convert both inputs to FP32 for arithmetic, including the full-row reduction and scaling. The card supplies the fixed epsilon.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate | Goal |
|---|---|---|---|
| M0 | D0.1 (root) | M0-gate | Deliver and verify the fused row topology before any M1 optimization. |

- B200 reference architecture signature — **unavailable**. `arch_baseline.json` supplies board timing with an empty NCU payload and kernel list. Reference launch dimensions, register and shared-memory usage, and schedule signatures have no measured entries. Use the topology-derived launch predicates below and keep candidate observations attached to their own device, workload and tree.
- [MEASURED, official B200 submissions, `prior/B200_CAMPAIGN.json`] Use 107711 (0.720692 SOL, 14/14 timed) as the full-coverage seed. 107795 (0.693335 SOL, 14/14 timed) motivates comparing per-workload dispatch, launch integrity and timing of the seed's whole-row and partition paths with the trial's added row-pair path. These aggregate scores establish the comparison order. Per-workload evidence is required to attribute the difference.

## 3. Decision details

### D0.1 Fused row topology [VERIFY: ncu-direct]

- **Action** — Freeze a single fused launch for a nonempty input with independent whole-row CTAs as the streaming regime and optional disjoint output partitions with a replicated full-row reduction for underfilled grids.
- **Purpose** — Keep normalization state CTA-local, eliminate global intermediate storage and use output partitioning to expose more parallel work when the row grid leaves SMs idle.
- **Trigger condition** — Use a partitioned grid only when it is underfilled by rows, the chosen partition count evenly divides the width, its expanded grid fits the effective SM cap and its stride, alignment and compiled resource requirements hold. Use whole-row dispatch for streaming grids and whenever partitioning is ineligible. Select from input properties and query the real device SM count. Clamp it with `FK_TARGET_SMS` when set. Start SM100 launch checks with the work items in Worked Example, then cover the full card.
- **Cost** — Partitioning multiplies the logical input reads and sum-of-squares work by the partition count. Each CTA owns only its slice of the output and associated weight elements. Whole-row CTAs carry a larger row fragment and may use a compiler-managed intra-CTA reduction exchange. Bound registers and shared memory with compiled metadata and the B200 resource envelope. An SM100 resource overflow, a launch failure, or a wrong ownership or numerical result falsifies the affected configuration.
- **Depends on** — None. This is the root.

| Contract item | Topology and verification basis |
|---|---|
| Kernel split and ownership | [ESTIMATE, from the row and partition ownership rules] Each call issues one kernel. Whole-row grid size equals the row count. Partitioned grid size equals row count times partition count, with one unique owner per output element. The reduction still sees the complete row in every partition. |
| Intermediate consumption-path ledger | None. The FP32 row statistic is produced by a scalar reduction and consumed by the fused epilogue. The inter-kernel ABI and explicit shared-memory exchange buffer inventory are empty. Any compiler-managed CTA reduction scratch belongs to that CTA and lives only across the reduction. Its access atoms and allocation are candidate evidence. |
| Issue sequence and segmented live set | [ESTIMATE, from the data dependencies] Affine row loads feed the FP32 sum of squares. The whole-row path retains the row values across the reduction. The partition path retains the owned fragment across the reduction and releases other fragments after their contributions. After the CTA-local reduction, the live set is the owned values, weight fragment, inverse RMS and address temporaries. The BF16 store ends the FP32 output live range. There is no asynchronous MMA phase. |
| Resource envelope | [ESTIMATE, from `prior/HARDWARE.md`] Use the stricter bound across registers, warps, threads, CTAs and total shared memory after allocation rounding. Check compiler-reported registers, spills and static plus dynamic shared memory for every distinct SM100 specialization. TMEM and device scratch for normalization are unused. |
| Orchestration | [SYNC: none] No cross-role supply handoff. [GATHER: none] Addresses are affine in row and column strides. [PHASE: none] CTAs reduce and write independently. |

#### M0-gate

- [ ] **Whole-machine smoke certificate (entry prerequisite)** — For the exact tree, lower and launch every selected kernel on every card workload at its real shape, then synchronize after each call and record the UUID and result. Cross-compile the selected SM100 specializations with the card's dtype, strides and alignment classes and record their launch parameters and resource metadata. Use the GB300 smoke for local closure and the official SM100 runtime check below for B200 coverage.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Compare actual per-call kernel count, grid and block from a launch trace or GPU probe with the dispatch contract. [ESTIMATE, from tile ownership] Expect one launch with one CTA per row on the whole-row path or one CTA per row and partition on the partition path. Block threads equal the selected warp count times the target warp size. A single-workload trace covers only its own dispatch regime.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — Use a GPU probe to verify full-row dependence and slice ownership. Change input outside an owned slice while keeping the slice fixed and verify its output against the card's oracle for both inputs. Check that the traced partition ownership covers every output element exactly once. [ESTIMATE, from full-row normalization] Expect zero missing or duplicate destinations and an output change in the unchanged slice for a perturbation large enough to survive BF16 rounding. This probe is the observable substitute for the unavailable B200 reference signature.
- [ ] **Whole-card correctness** [VERIFY: correctness] — Pass the card judge and its integrity checks on every workload. Close M0 only when both correctness and the applicable topology checks pass.
- [ ] **Official B200 coverage check** — Require a timed, correct official result for every workload before promotion. Verify the actual SM100 whole-row launch for the priority case from 107765 in Worked Example, including completion on the grader. A runtime failure blocks promotion and calls for workload-level diagnosis of selected grid/block, resource usage, alignment and runtime prerequisites.

Gate rulings apply per line. **PASS** records the observation and its measured source. **N/A** removes a structurally inapplicable line discovered at runtime. **DEFERRED** requires measured reference reachability in the same envelope, measured local non-response with a mechanism explanation, and a named receiving decision with a falsification test. **INFEASIBLE** requires the reference comparison in §6. Correctness and structural completion are rigid. Resolve every deferred line at the last structural gate as PASS or INFEASIBLE.

## 4. Known dead ends

| Decision | Symptom | Evidence | Retry precondition |
|---|---|---|---|
| D0.1 | Incomplete B200 coverage in the prior row-pair trial | [MEASURED, official 107765] One workload returned `RUNTIME_ERROR`. See Worked Example for the repro case. | Reproduce on the exact workload, verify the whole-row path on SM100 and isolate the failing specialization before attributing the error. |

## 5. Global correctness / performance gate

- Correctness follows the card's SOL judge in `eval/leaderboard.py`. [MEASURED, card judge configuration] Every workload requires a finite BF16 output with at least 0.99 of its elements within absolute error `0.01 + 0.01 × abs(reference)`, plus the card's sanity and integrity checks.
- The loop's performance reading is the geometric mean of the full card's per-workload device spans in the window of §0. M0 closes on correctness and architecture. Official B200 scores supply the ranking, together with full workload coverage. [MEASURED, official B200 campaign] The full-coverage seed is 0.720692 SOL (107711) and the public leader is 0.90406 SOL.

## 6. Rules

- Delivery granularity is free within the phase and dependency order. Build sub-steps compile and use local contract probes. Record every evaluated commit once with its source and keep build-phase NEUTRAL checkpoints per policy. File gate rows separately from delivery rows. Record the shared resource budgets and all decision IDs for bundled commits.
- Mount launch-sensitive mechanisms individually with a smoke check after each mount. If the same multi-decision bundle fails twice in a row, unbundle it. Record any failure-triggered temporary substitution and its restoration per policy before gate closure.
- Mark observations `[MEASURED]` with their source and predictions `[ESTIMATE]` with their basis. Refine a clear independent regression before freezing.
- L0 and anti-plagiarism — The student may read the card, its harness, `prior/`, the Triton hardware KB and public documentation. Reuse local code only where its license permits. External implementation bodies, private oracle or reference sources and restricted `ref_source_paths` are forbidden to the student. Reject copied online code in the milestone, KB or probes and reject deliveries that alter benchmark inputs, integrity checks or timing.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. Send a supported stopping case through meta diagnosis under POLICY §3. Close or rule every deferred line at the last structural gate.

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

- [MEASURED, card definition] Width is 4,096 and epsilon is 1e-5. The card contains 14 workloads with row counts 7, 1, 34, 170, 14,418, 11,832, 64, 16, 10,827, 8,804, 63, 79, 14,509 and 15 in card order.
- [ESTIMATE, launch starting values from current D0.1 and seed] For up to 16 rows, start with 8 output partitions and 4 warps. For 17–64 rows, start with 2 partitions and 8 warps. In both cases require the expanded grid to fit the effective SM count. For the whole-row regime, start with 16 warps through 256 rows and 4 warps above it. Use one compiler stage as a starting value. These are candidate settings to certify per workload, with the launch structure defined above.
- [MEASURED, official 107765 and card wl5] First reproduce the 11,832-row case `cfddc087-69e0-4acb-a945-8cc6dff8afcf`, which returned `RUNTIME_ERROR` in a 13/14 timed trial. [ESTIMATE, whole-row ownership and seed parameters] Expect an SM100 grid of 11,832 CTAs, each with 4 warps. Confirm the actual dispatch, compile and launch resources, and synchronized completion. Compare the result with the full-coverage 107711 seed.
- [MEASURED, latest official 107805 and card] The same wl5 case also failed in 107805. Check its other failed cases next, wl2 (`f7c3b329-5d22-491c-9635-5b5906f0f4b1`, 34 rows) and wl8 (`d1337dc1-e869-4174-9dcc-0f68950d3fef`, 10,827 rows). Compare the actual launch regime and runtime outcome with 107711 and 107795 on those workloads, then complete the smoke and coverage checks across the full group.
