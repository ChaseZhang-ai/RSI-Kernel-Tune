# rsi-fb-026 milestone

## 0. Problem statement and target

- Operator and scope — BF16 RMS normalization of row-major activations with a shared BF16 weight vector. The workload group is declared in `eval/leaderboard/problem.json` and listed in the Worked Example.
- Single timing reference — [MEASURED, `arch_baseline.json` and `loop.toml`] official B200 SOL-ExecBench scoring baseline `T_b = 0.02049079642723441 ms`, geometric mean of the group's CUPTI device windows. The reference has no recorded NCU signature. The card's eager definition supplies the correctness judge.
- RSI threshold — configured by `task.toml` and confirmed by `student/governor_ledger.jsonl` in the device window below. The board measures per-call activity spans with its original cold-cache protocol. The local RSI reading is diagnostic. Official full-coverage B200 SOL ranks and promotes candidates.

target_ms: 0.001858118
target_window: device

- B200 objective — [MEASURED, `prior/baseline-b200.json`] match or exceed public leader #104798 at 0.937995 SOL. Retain the best full B200 artifact, #106095 at 0.788612 SOL.
- Hardware envelope — `prior/HARDWARE.md` and the run hardware policy set the [ESTIMATE, specification bounds] SM100 budget of 148 SMs, 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Shared memory is 48 KiB per CTA by default, 227 KiB per CTA with opt-in and 228 KiB per SM. TMEM is capped at 512 columns per SM. The HBM budget is 180,000,000,000 bytes including native and framework allocations. Account for allocation granularity and concurrent CTAs. For scheduling budgets, clamp `FK_TARGET_SMS` to the queried SM count when set. Use the queried count when it is absent. Build and diagnose locally on SM103, cross-check the exported Triton path for SM100, and bound per-operation capacity by B200.

## 1. Problem contract (Math Spec)

- Interface — `run(hidden_states, weight, output)` writes the preallocated BF16 output in place. Activation and output have shape `(B, H)` and weight has shape `(H,)`.
- Math — for each row, form the mean of squared input values over all valid columns, add the card's epsilon, and take its reciprocal square root. Multiply the input by that row scale and the corresponding column weight. Compute the statistic and both multiplications in FP32, then round once to BF16 at the output. Source is the definition in `eval/leaderboard/problem.json`.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate | Goal |
| --- | --- | --- | --- |
| M0 | D0.1 | M0-gate | Establish the supplied seed's launch topology and full-workload correctness. |
| M1 | D1.1 ⇐ D0.1 | M1-gate | Isolate a single reduction-segment-width trial within the large-batch topology. |

## 3. Decision details

### D0.1 Establish the verified seed and coverage

- **Action** — Use the checked-in `kernel.py` as the runnable seed and certify its dispatch on the complete card. [VERIFY: correctness] [VERIFY: ncu-direct]
- **Purpose** — Establish a covered baseline and exercise the small-batch path that failed in an official variant before tuning large batches.
- **Trigger condition** — Start of the run with no current-lineage smoke or correctness verdict. [MEASURED, `prior/baseline-b200.json`] #106239 scored 0.778375 SOL with full coverage. [MEASURED, `prior/B200_CAMPAIGN.json`] #107657 scored 0.685127 SOL with the runtime error identified in the Worked Example.
- **Cost** — The low-row-count dispatch replicates row-statistic work across disjoint output owners to increase CTA parallelism. Higher-row-count paths avoid redundant row statistics. The large-batch CTA holds activations through the reduction, which costs registers and requires a CTA-local FP32 reduction.
- **Depends on** — Root.

**Topology contract** — [ESTIMATE, checked-in seed source] Each call launches a single fused kernel. The small regime replicates the full-row statistic per output slice with disjoint output writes. The medium and large regimes assign each row to a single CTA. In the large regime, BF16 activations stay live across the FP32 reduction and weight is consumed in the epilogue. The segmented FP32 accumulator and resident activations can coexist until the row statistic is ready. The large-regime segment width is a tunable intra-CTA lever. The consumption-path ledger is empty for inter-kernel and MMA-to-MMA intermediates. Shared-memory inventory has no explicit staging buffers. Any compiler-generated reduction scratch is CTA-local and counts toward the shared-memory budget. [SYNC: none] [GATHER: none] [PHASE: none]

#### M0-gate

- [ ] Whole-machine smoke certificate — require a recorded `PROBE PASS` on the delivery tree after the real card inputs launch and synchronize successfully on every workload in the Worked Example. Run the reported failure case first and record its layout, alignment, dtype, and launch outcome.
- [ ] Correctness [VERIFY: correctness] — the unmodified card's full-group judge passes every workload under §5.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — record actual launch count, grid and block dimensions in the GPU smoke job using a CUDA activity trace and launch metadata in place of NCU. [ESTIMATE, seed dispatch] Expect one kernel per call, a grid with one CTA per row and output slice in the replicated regime, and one CTA per row elsewhere. Check the Worked Example's expected CTA counts and block sizes. A footprint mismatch falsifies seed conformance and requires checking dispatch before proceeding.

### D1.1 Widen the large-batch reduction segment

- **Action** — Trial the wider reduction segment in the large-batch regime on a separate commit, holding one row per CTA, launch width, input and output precision, weight schedule, and load/store policy fixed. Preserve the seed dispatch for the other regimes.
- **Purpose** — [ESTIMATE] Fewer segments can reduce the depth of lane-local accumulation and improve large-row throughput. Official #106095's weakest workload scores motivate the trial, with the cases listed in the Worked Example.
- **Trigger condition** — M0-gate closes with full correctness. [MEASURED, `prior/B200_CAMPAIGN.json`] Latest full result #107810 scored 0.756158 SOL after changing weight issue order, and the whole-row variant #107754 scored 0.755797. The wider-segment trial keeps the segmented reduction and tests a distinct lever.
- **Cost** — [ESTIMATE] A wider accumulator and the final partial segment can increase register pressure and predication. Keep the B200 resource envelope from §0. Check compiled spill and effective residency against the Worked Example's budget before timing. Reject the throughput hypothesis if official B200 results show no improvement on the targeted workloads versus the seed, or if the wider live set spills or falls below the stated residency budget.
- **Depends on** — ⇐ D0.1.

#### M1-gate

- [ ] Correctness — full-card PASS under §5, including the widened tail and the small-batch failure case.
- [ ] Mechanism-verification line — require a recorded GPU `PROBE PASS` on the affected workloads with the compiled Triton reduction tile and coverage recorded from the launched specialization. [ESTIMATE, segment accounting in Worked Example] Expect twice the seed segment width with fewer segments, complete valid-column coverage, and the seed's CTA grid and block size. A timing pass with the seed-width specialization requires tracing dispatch before closing.
- [ ] Performance — use the card's full-group device window and the [MEASURED, `arch_baseline.json`] B200 `T_b` in §0. The early B200 health line is candidate group time at or below `T_b`. It catches a gross regression while allowing a missed RSI target. Report local time as a diagnostic and send the correct, resource-safe experiment for official evaluation. Record the official result when available and promote only on a better full-coverage B200 SOL than the retained best.

## 4. Known dead ends

- The current student ledger has zero measured decision rows. The official runtime failure and prior full-score variants above guide coverage and experiment selection.

## 5. Global correctness / performance gate

- Correctness — require PASS on the full group and all configured rounds, with the card's shape, dtype, finite-value, nonzero-output, and integrity checks intact. [ESTIMATE, fixed judge thresholds from `eval/leaderboard.py`] Each workload uses its configured tolerance. The defaults require a matched ratio of at least 0.99 under absolute and relative tolerances of 0.01 in the bound `abs(error) <= atol + rtol * abs(reference)`.
- Timing — require complete, valid device readings using the card protocol. Compare the workload-group geometric mean with the configured device threshold in §0. Use per-workload results to diagnose changes and official B200 SOL to rank candidates. Check elevated register allocation, spilling, and loss of effective residency if the wider segment costs throughput.
- Gate ruling — report a clean PASS as one line with [MEASURED, job] evidence. Remove a structurally inapplicable metric with N/A. DEFERRED requires same-envelope reference reachability, measured evidence of local nonresponse, and a named later lever with a falsification test. Correctness and structural completion are binary. Resolve all deferred lines at the final gate. INFEASIBLE requires the comparison and authorization in §6.

## 6. Rules

- Follow the phase order and freeze the M0 interface and topology after its gate. Use any commit granularity within a phase. File each gate as a separate acceptance row.
- Record one evaluation per commit after first green. Record build-phase substeps as NEUTRAL and use compile and layout-probe checks. Mount any high-risk launch mechanism individually with a smoke probe. If the same bundle FAILs twice in a row, unbundle before retrying. Record a composite decision ID and shared budgets for any bundle, and attribute its result to the bundle until an independent reading exists.
- Preserve the best full-coverage official B200 artifact and avoid promoting a clear regression. Record [MEASURED, source] outcomes and [ESTIMATE] analytic expectations with the derivation. Exact card parameters and policy limits carry their input provenance.
- Allowed sources are the current workspace seed, card and read-only infrastructure, this milestone, permitted `prior/` inputs, and the hardware KB. Oracle code, alternate reference branches, and online code copying are prohibited. Reject deliveries containing copied implementation bodies from a forbidden source or code without a permitting license. The supplied seed is already checked in and carries an Apache-2.0 SPDX header.
- INFEASIBLE requires a metric-by-metric reference comparison in the same resource envelope and a reachability counter-proof. Use the driver's diagnosis channel for the stop ruling.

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

- Card constants from `eval/leaderboard/problem.json` — `H = 7168`, `epsilon = 1e-6`. [MEASURED, official B200 #106239] All eight card workloads timed. [MEASURED, B200 #107657] Reproduce the failed batch `7` first (`wl0`, UUID `98773f58-2d55-497d-a79d-df0bca20e369`, `RUNTIME_ERROR`) with the card's actual tensor layout and buffer alignment.

| Card workloads | Batch sizes from the card | M0 expected footprint [ESTIMATE, seed source] |
| --- | --- | --- |
| wl0, wl1, wl2, wl3, wl7 | 7, 1, 32, 18, 64 | CTAs per row respectively 7, 14, 4, 4, 2. Each CTA has 16 warps and 512 threads. |
| wl4 | 539 | One CTA per row, 8 warps and 256 threads per CTA. |
| wl5, wl6 | 14521, 11949 | One CTA per row, 4 warps and 128 threads per CTA. |

- D1.1 priority — [MEASURED, B200 #106095, `prior/baseline-b200.json`] batch 11949 scored 0.727877 and batch 14521 scored 0.738449. These are the only card batches in the seed's large regime (`B >= 1024`, from `kernel.py`). Test the same change on both.
- D1.1 width — [ESTIMATE, from seed width and `ceil(H / width)`] go from 1024 columns over 7 segments to 2048 columns over 4 segments. The final segment has 1024 valid columns. Exclude invalid lanes from all reads and stores and give them zero contribution to the FP32 statistic. Keep the one-row, four-warp launch.
- D1.1 residency budget — [ESTIMATE, B200 specification] aim for at least four CTAs per SM with zero spills. At 128 threads per CTA, the register ceiling for this occupancy is 128 registers per thread before allocation rounding (`65536 / (4 × 128)`). Use the stricter compiled allocation limit, including compiler reduction scratch. The default 48 KiB per CTA shared-memory ceiling allows four CTAs to occupy at most 192 KiB per SM. The algorithm needs no TMEM or operator workspace. Check the actual metadata and card allocations against §0.
