# rsi-fb-026 milestone

## 0. Problem statement and target

- Operator and scope — BF16 RMS normalization of row-major activations with a shared BF16 weight vector. The workload group is declared in `eval/leaderboard/problem.json` and listed in the Worked Example. The card has no configured oracle. The card’s eager definition supplies the native correctness judge.
- Single timing reference — [MEASURED, `arch_baseline.json` and `loop.toml`] The public B200 SOL-ExecBench scoring baseline `T_b = 0.02049079642723441 ms` is the geometric mean of the group’s CUPTI device windows. The reference has no recorded NCU signature.
- RSI threshold — configured by `task.toml` and confirmed by `student/governor_ledger.jsonl` in the device window below. The board measures single-call kernel spans under its original cold-L2 protocol. Local RSI readings are diagnostic. Official full-coverage B200 SOL ranks and promotes candidates.

target_ms: 0.001858118
target_window: device

- B200 objective — [MEASURED, supplied public B200 v1.1 leaderboard] Match or exceed first-place submission #61796 at 0.876000 SOL. Retain the campaign’s best full-coverage artifact, #106095 at 0.788612 SOL. [MEASURED, `prior/baseline-b200.json`]
- Hardware envelope — `prior/HARDWARE.md` and the run hardware policy set the [ESTIMATE, specification bounds] SM100 budget of 148 SMs, 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Shared memory is 48 KiB per CTA by default, 227 KiB per CTA with opt-in and 228 KiB per SM. TMEM is capped at 512 columns per SM. The HBM budget is 180,000,000,000 bytes including native and framework allocations. Account for allocation granularity and concurrent CTAs. For scheduling budgets, clamp `FK_TARGET_SMS` to the queried SM count when set. Use the queried count when it is absent.
- Live-run status — Start from the original seed. Run actual correctness, CUPTI timing, and mechanism probes on shared B200 (SM100). SSH and official dispatch authorization are pending. All GPU gate lines are open pending evidence.

## 1. Problem contract (Math Spec)

- Interface — `run(hidden_states, weight, output)` writes the preallocated BF16 output in place. Row-major activation and output tensors have shape `(B, H)` and weight has shape `(H,)`, with `H = 7168`. Handle the full workloads and arbitrary valid activations and weights.
- Math — For each row, form the FP32 mean of squared input values over all valid columns, add `1e-6`, and take its reciprocal square root. Multiply the input by that row scale and the corresponding column weight in FP32, then convert once to BF16 at the output. The math contract comes from `eval/leaderboard/problem.json`.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate | Goal |
| --- | --- | --- | --- |
| M0 | D0.1 | M0-gate | Certify the exact seed on all eight workloads and measure seed timing variability. |
| M1 | D1.1 ⇐ D0.1 | M1-gate | Isolate the effect of higher weight-load eviction priority on the two large batches. |

## 3. Decision details

### D0.1 Establish the verified seed and coverage

- **Action** — Verify that the checked-in `kernel.py` is the exact allowlisted #106239 seed and run it unmodified on shared B200. Certify its native dispatch and correctness on the complete card. [VERIFY: correctness] [VERIFY: ncu-direct]
- **Purpose** — Establish full seed coverage and per-workload timing variability, and exercise the small-batch case that returned a runtime error in an official variant.
- **Trigger condition** — Start of the run with no current-lineage smoke or correctness verdict. [MEASURED, `prior/baseline-b200.json`] #106239 scored 0.778375 SOL with 8/8 workloads timed. [MEASURED, `prior/B200_CAMPAIGN.json`] #107657 scored 0.685127 SOL and reported the batch 7 runtime error listed in the Worked Example. The archive leaves its cause undetermined.
- **Cost** — The low-row-count dispatch replicates row-statistic work across disjoint output owners to increase CTA parallelism. The medium and large paths compute one statistic per row. The large-batch CTA holds activations through a CTA-local FP32 reduction, which costs registers.
- **Depends on** — Root.

**Topology contract** — [ESTIMATE, checked-in seed] Each call launches a single fused kernel. The small regime replicates the full-row statistic per output slice with disjoint output writes. The medium and large regimes assign each row to a single CTA. The large regime keeps BF16 activations live across the seven-segment FP32 reduction and consumes weight in the epilogue. The consumption-path ledger is empty for inter-kernel and MMA-to-MMA intermediates. Shared-memory inventory has no explicit staging buffers. Any compiler-generated reduction scratch is CTA-local and counts toward the shared-memory budget. [SYNC: none] [GATHER: none] [PHASE: none]

#### M0-gate

- [ ] Whole-machine smoke certificate — Require a recorded GPU `PROBE PASS` on the delivery tree after real card inputs launch and synchronize successfully on every workload in the Worked Example. Run the reported batch 7 failure case first and record its layout, alignment, dtype, and launch outcome.
- [ ] Correctness [VERIFY: correctness] — The unmodified native card judge passes all eight workloads and all configured rounds under §5 on shared B200.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — Record actual launch count, grid and block dimensions on shared B200 using a CUDA activity trace and launch metadata. [ESTIMATE, seed dispatch] Expect one kernel per call and the CTA counts and block sizes in the Worked Example. A footprint mismatch requires checking dispatch before closing the gate.
- [ ] Performance — Run repeated exact-seed CUPTI measurements on shared B200 in native card order under §5. Require valid timings for all eight workloads and record per-workload variability. Incomplete or unstable readings leave the gate open.

### D1.1 Raise large-batch weight-load eviction priority

- **Action** — Starting independently from exact #106239, trial one change on a separate commit. Request the `evict_last` cache policy for weight loads in the existing large-batch epilogue. Keep the weight issue point, seven 1024-column segments, one row per CTA, four warps per CTA, activation and store cache policies, arithmetic, and other dispatch paths fixed.
- **Purpose** — [ESTIMATE] Higher eviction priority may retain weight data for reuse across CTAs within a call and shorten the kernel span for batches 11949 and 14521 without increasing activation traffic.
- **Trigger condition** — M0-gate closes with full correctness and complete, stable timings. The two target batches had the lowest archived workload scores in #106095. [MEASURED, `prior/baseline-b200.json`] Their scores prioritize the trial. Fresh runs of #106239 supply the A/B comparator.
- **Cost** — [ESTIMATE] Higher weight retention can compete with activation traffic for cache capacity. Check allocated registers, spill traffic, shared-memory use, and effective residency against the seed. The four-warp, 128-thread CTA has a warp- and thread-limited ceiling of 16 CTAs per SM. Actual residency is limited by allocations as described in the Worked Example.
- **Depends on** — ⇐ D0.1.

#### M1-gate

- [ ] Correctness — Require full-card PASS under §5 on shared B200, including batch 7. Reject any correctness failure, runtime error, or missing workload timing.
- [ ] Mechanism-verification line — Require a recorded GPU `PROBE PASS` for the launched specializations on both target batches. Confirm that the emitted weight loads carry the requested policy, the launch geometry and resource-limited residency match the seed, and spills do not increase. In separate B200 diagnostic runs, collect weight-load cache behavior and activation traffic. Reject if the policy is unchanged, the diagnostics fail to support greater weight reuse, activation traffic increases, residency drops, or spills increase. Keep diagnostic profiling separate from timed CUPTI runs.
- [ ] Performance — Compare repeated seed and candidate measurements under the same full-card device protocol. Require kernel-span improvement beyond measured seed variability on both target batches and reject a repeatable regression on any other workload. The early B200 health line requires candidate group time at or below `T_b` from `arch_baseline.json`. It catches a gross group regression while allowing a missed RSI target. Report local timing as diagnostic evidence. Send a correct, resource-safe candidate that meets these criteria for authorized official full 8/8 B200 evaluation. Record the official result and promote only on a better full-coverage B200 SOL than the retained best.

## 4. Known dead ends

- The current student ledger has zero measured decision rows. The archive records a weight-load advance, a whole-row large-batch rewrite, row pairing, XOR tiling, and split accumulators. D1.1 keeps the seed’s weight issue point, reduction, and CTA geometry. The archive does not establish the cause of the reported runtime errors. [`prior/B200_CAMPAIGN.json`]
- Deferred independent hypothesis for batch 539 — Start from #106239 and reduce the medium path from eight to four warps while keeping one CTA per row, the masked 8192-element extent, the full-row FP32 reduction expression, and the weight and output expressions. Test whether the changed lowering reduces cross-warp work and synchronization stalls while preserving room for four CTAs per SM. Pending GPU evidence.
- Deferred independent hypothesis for batch 18 — Start from #106239 and increase the small path from four to eight output slices per row for batch 18 alone. Preserve circular indexing, the 16-warp launch, the replicated full-row FP32 statistic, and disjoint output ownership. Check slice and wrap coverage, SM participation, and added activation traffic. Pending GPU evidence.

## 5. Global correctness / performance gate

- Correctness — Require PASS on the full group and all configured rounds, with the card’s shape, dtype, finite-value, nonzero-output, and integrity checks intact. [ESTIMATE, fixed judge thresholds from `eval/leaderboard.py`] Each workload uses its configured tolerance. The defaults require a matched ratio of at least 0.99 under absolute and relative tolerances of 0.01 in the bound `abs(error) <= atol + rtol * abs(reference)`.
- Timing — Require complete, valid device readings on shared B200 using cold-L2 single-call CUPTI kernel spans, 10 warmups and 50 samples, and locked SM/MEM clocks of 1500/3996 MHz. Compare the workload-group geometric mean with the configured device threshold in §0. Use repeated per-workload results to diagnose changes and official B200 SOL to rank candidates. Check register allocation, spilling, and effective residency alongside the cache diagnostics.
- Gate ruling — Report a clean PASS as one line with [MEASURED, job] evidence. Remove a structurally inapplicable metric with N/A. DEFERRED requires same-envelope reference reachability, measured evidence of local nonresponse, and a named later lever with a falsification test. Correctness and structural completion are binary. Resolve all deferred lines at the final gate. INFEASIBLE requires the comparison and authorization in §6.

## 6. Rules

- Follow the phase order and freeze the M0 interface and topology after its gate. Use any commit granularity within a phase. File each gate as a separate acceptance row.
- Record one evaluation per commit after first green. Record build-phase substeps as NEUTRAL and use compile and layout-probe checks. Mount any high-risk launch mechanism individually with a smoke probe. If the same bundle FAILs twice in a row, unbundle before retrying. Record a composite decision ID and shared budgets for any bundle, and attribute its result to the bundle until an independent reading exists.
- Preserve the best full-coverage official B200 artifact and avoid promoting a clear regression. Record [MEASURED, source] outcomes and [ESTIMATE] analytic expectations with the derivation. Exact card parameters and policy limits carry their input provenance.
- Allowed implementation inputs are the current workspace seed, card and read-only infrastructure, this milestone, permitted `prior/` inputs, and the hardware KB. Public materials may inform mechanism descriptions in your own words. Certify those mechanisms on the GPU under the KB rules. Oracle code, alternate reference branches, and copying online code into the milestone, KB, or probes are prohibited. Reject deliveries containing copied implementation bodies from a forbidden source or code without a permitting license. The supplied seed is already checked in and carries an Apache-2.0 SPDX header.
- INFEASIBLE requires a metric-by-metric reference comparison in the same resource envelope and a reachability counter-proof. Use the driver’s diagnosis channel for the stop ruling.

### B. Tightness rules for performance metric lines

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

- Card constants from `eval/leaderboard/problem.json` are `H = 7168` and `epsilon = 1e-6`. [MEASURED, official #106239, `prior/baseline-b200.json`] All eight card workloads timed. [MEASURED, official #107657, `prior/B200_CAMPAIGN.json`] Batch 7 (`wl0`) returned `RUNTIME_ERROR`. Smoke-test it first using the card’s actual tensor layout and buffer alignment. Run the full native group in card order **7, 1, 32, 18, 539, 14521, 11949, 64**.

| Card workloads | Batch sizes from the card | M0 expected footprint [ESTIMATE, seed source] |
| --- | --- | --- |
| wl0, wl1, wl2, wl3, wl7 | 7, 1, 32, 18, 64 | CTAs per row respectively 7, 14, 4, 4, 2. Each CTA has 16 warps and 512 threads. |
| wl4 | 539 | One CTA per row, 8 warps and 256 threads per CTA. |
| wl5, wl6 | 14521, 11949 | One CTA per row, 4 warps and 128 threads per CTA. |

- D1.1 priority — [MEASURED, official #106095, `prior/baseline-b200.json`] Batch 11949 scored 0.727877 and batch 14521 scored 0.738449. These are the only card batches in the seed’s large regime, which starts at batch size 1024 in `kernel.py`. Apply the same epilogue weight-load policy trial to both.
- D1.1 lowering evidence — [MEASURED, supplied offline Triton 3.6.0 compiler artifacts] The exact seed and the optional one-line variant each compiled six specializations. The large-path variant PTX contains 14 `evict_last` qualifiers versus zero in the seed, with 16 shared bytes in both. This evidence establishes offline lowering only. Native correctness, the loaded specialization, cache behavior, resource use, and performance remain open pending shared B200 evidence.
- D1.1 residency budget — [ESTIMATE, `prior/HARDWARE.md`] At four warps and 128 threads per CTA, the 64-warp and 2,048-thread limits each allow at most 16 CTAs per SM. Reaching 16 would require at most 32 registers per thread before allocation rounding. Use actual rounded register and shared-memory allocations, including compiler scratch, to determine the seed and candidate ceilings. Preserve the seed’s resource-limited residency and check for new spills. The algorithm requires no TMEM or operator workspace.
