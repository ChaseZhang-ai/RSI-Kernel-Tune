# 005_gemm_n256_k7168 milestone

## 0. Problem statement and target

| Item | Contract or evidence |
|---|---|
| Operator | Half-precision matrix product with the weight stored as `[N, K]`. The benchmark shapes are in Worked Example. |
| Timing reference | SOL-ExecBench board `T_b`, **0.014949060133160351 ms** geometric mean in the device window [MEASURED, `arch_baseline.json`]. |
| Correctness reference | The definition's PyTorch matrix product in `eval/leaderboard/problem.json`. Use `eval/bench.py` for the gate and `eval/ncu_run.py` for scoped NCU collection. |
| Hardware | NVIDIA B200, SM100 [MEASURED, job 1796479640]. Nominal dense FP16 peak used in the diagnosis is 2.25 PFLOP/s [ESTIMATE, diagnosis]. |
| Target basis | Task-configured geometric mean of the board's `T_SOL` values, about 9.46% of the board reference [MEASURED, timed-window ledger and `task.toml`; ratio calculated]. |

target_ms: 0.0014135234
target_window: device

The window covers the first through last device kernel of one `run` call, with the destination allocated before the call. Use the existing board clock and timing configuration.

## 1. Problem contract (Math Spec)

| Positional argument | Shape | Type and ownership |
|---|---|---|
| A | `[M, K]` | FP16 activation input |
| B | `[N, K]` | FP16 weight input, one row per output column |
| C | `[M, N]` | FP16 destination owned by the caller |

- For every valid `m,n`, compute $C_{m,n} = \sum_{k=0}^{K-1} A_{m,k} B_{n,k}$ in the destination dtype's representation.
- The module-level interface is `run(A, B, C)`. Write the complete result into `C` and return nothing. Preserve input contents, argument order and the existing stride and alignment coverage.

## 2. Decision DAG + phase order

| Phase | Dependency order | Deliverable |
|---|---|---|
| M0 | D0.1 → D0.2 → M0-gate | Qualify the checked-in warm start as the first evaluated foundation. Certify the public interface before accepting its fused device launch topology. |

- The current workspace seed matches the hash in Worked Example. The archive records **17/17 passing at 0.007564 ms** on B200 [MEASURED, SOL-ExecBench result 106581, `prior/B200_CAMPAIGN.json`]. The current lineage requires its own gate reading.
- The board timing baseline has empty NCU and kernel ledgers. Job 1796479640 supplies a scoped launch observation for the checked-in seed, the architecture reference for M0. It supplies no cross-kernel stall or bandwidth comparison with the board.

## 3. Decision details

### M0 — Qualify the existing fused foundation

#### D0.1 Qualify the destination-passing entry [VERIFY: correctness]

- **Action** — Start iteration zero with a `PROBE_REQUEST` for a whole-machine smoke of the existing workspace `run` on every real card workload. Verify the starting kernel hash against Worked Example, allocate the real inputs and destination, invoke the positional entry and synchronize after each workload. Record the covered workload IDs and the driver smoke verdict. Include the existing strided or unaligned route in launch coverage if the card allocations do not exercise it.
- **Purpose** — Establish that all selected implementations load and finish execution through the frozen interface before numeric evaluation.
- **Trigger condition** — The checked-in seed is present and the current lineage has no passing whole-machine smoke for that tree.
- **Cost** — One launch-only GPU probe covering the group, including cold lowering. The probe can also collect the launch counts for D0.2 after warm-up. A successful smoke prints `PROBE PASS max_diff=n/a`.
- **Depends on** — None.

#### D0.2 Certify fused reduction and direct writeback [VERIFY: ncu-direct]

- **Action** — Qualify the seed's one-launch-per-call dispatch as the M0 architecture. Keep each output tile's reduction and final FP16 writeback inside that launch, with FP32 accumulation and any partial sums reduced within the owning CTA or cluster. The large tiled path keeps the output accumulator resident across its reduction. Preserve the checked-in dispatch domains and tile ownership in Worked Example.
- **Purpose** — Keep partials on chip and remove the device-wide workspace and extra reduction launch that a separate reduction kernel would require.
- **Trigger condition** — D0.1 smoke passes for the candidate tree. Count actual device kernel activities per warmed `run` call for each card workload. Allocate and warm up outside the capture. Use a CUPTI activity probe or scoped NCU with the launch count divided by the number of captured calls.
- **Cost** — FP32 accumulator fragments, CTA-local partial storage or cluster-local exchange where the seed already uses it, and compiler-managed operand staging on the tiled paths. One device launch per call is the architectural contract [ESTIMATE, seed dispatch across the group; scoped measurement below].
- **Depends on** — ⇐ D0.1.

| Topology contract item | Ownership and lifetime |
|---|---|
| Operand feed | Affine A and B tiles. [GATHER: none] |
| Handoff | [SYNC: none] for cross-role streaming supply. Reduction peers exchange partials at the end of their work, and the tiled Triton path retains compiler-managed operand staging. |
| Consumer timing | [PHASE: none]. The seed uses no staggered same-role consumer warpgroup schedule. |
| Intermediate consumption-path ledger | None. The product's partial accumulators feed the in-launch sum and output, with no second MMA consuming them. The CTA and cluster partial storage serve that sum only. |

### M0 Gate — submit as `M0-gate`

- [ ] **Entry prerequisite.** The exact candidate tree holds a fresh whole-machine smoke `PROBE PASS` covering every real workload. Record the job and workload coverage.
- [ ] **Correctness** [VERIFY: correctness]. The official group evaluation passes every workload under §5 and writes into the caller's destination.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. Require exactly one device kernel launch per nonempty card call in the recorded warmed activity trace [ESTIMATE, seed dispatch contract]. The same-window architecture check at the smallest workload is parity with the seed's one launch per call [MEASURED, job 1796479640, eight captured launches across eight calls]. A second launch fails the fused-topology check even if latency improves. A grouped count of distinct kernel names alone cannot establish the per-call count.
- [ ] **Record the baseline comparison.** Use the gate's device geometric mean over the whole group and report its ratio to board `T_b` [MEASURED, gate job and `arch_baseline.json`]. M0 acceptance uses completeness, correctness and the launch mechanism. The device target in §0 governs the run.

| Ruling | Requirement |
|---|---|
| PASS | Record one line with the value or verdict and its [MEASURED, job] citation. |
| DEFERRED | Requires a measured reference that meets the line within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Correctness and topology completion are rigid. M0 is the last declared gate and has no receiver. Any carried line must close here or receive a final INFEASIBLE ruling with the evidence in §6. |
| INFEASIBLE | Record the attempted levers and metric-by-metric reference evidence under §6. |
| N/A | Remove an individual line only for structural inapplicability discovered at runtime. |

## 4. Known dead ends

- Empty. Iteration zero stopped before evaluation, so there are no decision-level dead ends.

## 5. Global correctness / performance gate

- Use the official SOL-ExecBench judge on the full group. The card uses the default combined absolute and relative error bound, matched fraction and finite-output checks in Worked Example. A zero result against a nonzero reference fails. Fix incomplete writeback, B orientation, or M-tail coverage before considering latency.
- Report the geometric mean of device timings from the same eval window as the board baseline. Treat archived timings as evidence about their exact tree and recorded window.
- The launch activity count verifies the fused path. If it is above the line, inspect dispatch, layout materialization and reduction launches. A missing count needs a scoped activity trace on the gate tree.

## 6. Rules

- Build sub-steps use a compile and local probe self-check. Build-phase sub-step rows are NEUTRAL. Once green, evaluate each changed tree once. Delivery granularity is free within the DAG. Submit the closing gate as its own row. When qualifying code already on the tree, record the decision and probe evidence without a gratuitous code edit. The first gate requires an official evaluation for the current lineage.
- Mount high-risk mechanisms one at a time and smoke each mount. If the same bundle FAILs whole-machine twice in a row, unbundle it. A temporary conservative form is allowed as a failure response with a `[PLACEHOLDER: decision → real form]` record. Restore the affected decisions individually and clear each record with `[RESTORED: decision]` before closing the gate.
- Apply the post-green watermark beyond the measurement noise. A bundled delivery names its shared budgets, joins its decision IDs with `+` and records an outcome for the bundle. After failure, retry an unbundled member or establish a changed precondition. The signature and resource topology freeze at M0. Future tuning requires a decision in the DAG.
- Mark numbers [MEASURED] with their source or [ESTIMATE] with their basis. A passing latency reading cannot close a missing or failed mechanism line.
- Read the current workspace kernel, read-only evaluator and local run metadata, the licensed prior manifest and its listed prior files, and the run's Triton SM100 KB. The checked-in seed is the in-place starting tree. The manifest lists the separate prior copy as unknown licence. Code incorporation requires a licence that permits it. Online material may inform decisions in your own words, with GPU certification per KB rules for a probe or KB mechanism. Keep oracle bodies, equivalent transcriptions, sealed sources and other branches outside the student read set. Reject copied online code or unauthorized prior code in the milestone, probes, KB or submission. Use Triton JIT for new kernel work.
- An INFEASIBLE ruling requires a metric-by-metric comparison after measured attempts. A reference that meets the metric with the same resources is no basis for that ruling. The stopping condition is meta diagnosis `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it
within this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- The group fixes `N=256` and `K=7168`. Workloads in `wl0` through `wl16` order have `M = 1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53` [MEASURED, card inventory in `prior.md`].
- The official defaults are `max_atol = 0.01`, `max_rtol = 0.01` and `required_matched_ratio = 0.99` [MEASURED, evaluator configuration in `eval/leaderboard.py`]. The match bound is `max_atol + max_rtol × |reference|`.
- The starting `kernel.py` SHA-256 is `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51` [MEASURED, local digest and archived seed record].
- The launch observation is for `wl0` only. Its aligned seed route uses a 128-CTA grid and 448 threads per CTA [MEASURED, job 1796479640]. Use fresh launch observations for the other workloads.

| Seed route on in-scope shapes | Output-tile ownership and launch organization [ESTIMATE, transcribed from checked-in seed dispatch; only the scoped footprint above has NCU evidence] |
|---|---|
| Strided or unaligned tensors | One CTA per output tile, 32 × 32 with reduction tile 64 and 4 warps. Starting stage count 3. |
| Aligned, `M = 1` | Direct row–weight products with 2 output columns per CTA and a CTA-local sum. |
| Aligned, `M = 4` | Cluster owns an 8 × 16 output tile, 7 ranks and 8 warps per rank. |
| Aligned, `14 ≤ M ≤ 16` | Cluster owns a 16 × 8 output tile, 7 ranks and 8 warps per rank. |
| Aligned, `M = 32` | Cluster owns a 16 × 16 output tile, 7 ranks and 8 warps per rank. |
| Aligned, `53 ≤ M ≤ 63` | Cluster owns a 32 × 16 output tile, 7 ranks and 8 warps per rank. |
| Aligned, `M = 80` | Cluster owns a 32 × 32 output tile, 8 ranks and 7 warps per rank. |
| Aligned, `M = 901` | One CTA per 32 × 64 output tile, reduction tile 128 and 4 warps. Starting stage count 4. |
| Aligned, `M = 11948 or 14104` | Persistent CTAs own 128 × 256 output tiles, reduction tile 64 and 4 warps. The worker count is bounded by tile count and the device SM count. Starting stage count 4. |
