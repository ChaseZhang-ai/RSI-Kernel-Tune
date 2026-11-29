# RMSNorm milestone

## 0. Problem statement and target

- Compute row-wise RMS normalization and apply the shared feature weight. The timed scope is the official workload group in the Worked Example.
- Use the eager PyTorch definition in `eval/leaderboard/problem.json` as the correctness reference. Run the card through `eval/bench.py` under the device-window contract in `window.toml`. The board's SOL-ExecBench scoring baseline `T_b` has a device-time geomean of 0.01593172598755206 ms [MEASURED, `arch_baseline.json`, `cupti_kernel_span`]. The baseline has no NCU signature and `loop.toml` records NCU as unavailable for this run.
- Reach the official B200 leader's SOL of 0.929768 [MEASURED, submission 104773, `prior/baseline-b200.json`]. The driver sets the device-time threshold below for the same workload geomean. It is approximately the measured `T_b` divided by 15.52665 [ESTIMATE, calculated baseline-to-target ratio].
- Grade on B200 SM100/SM100a and use local GB300 SM103 for compilation, launch and correctness checks. Grade speed using official B200 evidence. See B200 hardware and resource limits in the Worked Example.

target_ms: 0.0010260893
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes the supplied output on the caller's stream. `hidden_states` and `output` have logical shape `[B, H]`. `weight` has shape `[H]` and is shared across rows. All three tensors are BF16. The contiguous layout is row-major. Honor the seed's supported strided views as well.
- For each row \(i\), let \(m_i=\sum_{j=0}^{H-1}x_{ij}^2/H\). Produce \(y_{ij}=\operatorname{BF16}((x_{ij}/\sqrt{m_i+\varepsilon})w_j)\). Widen inputs to FP32 and perform the normalization and weight multiplication in FP32 before rounding the output. The card fixes \(H\) and \(\varepsilon\) in the Worked Example.

## 2. Decision DAG + phase order

- **M0** — Fix the fused row-reduction and dispatch contract and deliver its runnable candidate. `D0.1 → M0-gate`. D0.1 is the root.
- **M1** — Measure the middle-batch dispatch tradeoff against the seed on the candidate delivered by M0. `D0.1 → D1.1 → M1-gate`.
- Control for paired checks is the existing `kernel.py`, byte-matched to `prior/submission.py` and official submission 106230. The control scored 0.829062 with full coverage [MEASURED, `prior/B200_CAMPAIGN.json`, `prior/baseline-b200.json`]. Submission 106708 scored 0.813159 with full coverage [MEASURED, `prior/B200_CAMPAIGN.json`]. These aggregate results establish the control and give no workload-level regression attribution.

## 3. Decision details

### D0.1 Fused row reduction and batch-size dispatch

- **Action:** Retain the seed's fused FP32 row reduction, normalization and BF16 writeback, and dispatch the aligned middle-batch interval to one full-row CTA per row while preserving the seed's dispatch elsewhere.
- **Purpose:** Use the confirmed seed as the control. The middle path repeats the full-row input load and sum of squares in both CTAs that write the row. Give one CTA sole ownership of the row to eliminate the duplicated input and reduction work [ESTIMATE, derived from the two ownership maps in the Worked Example].
- **Trigger condition:** Use the new path when the contiguous, aligned inputs and preallocated output satisfy the middle-batch predicate in the Worked Example. Keep the seed's layout guard and tail coverage on every path. The dispatch hypothesis applies to the supplied workload group.
- **Cost:** A wider block and more participating warps per row reduce the grid and trade duplicate reduction work for a wider CTA-local collective. Keep the activation values and FP32 row statistic local through writeback, with only CTA-local scratch for the reduction and no global intermediate, cluster exchange or persistent workspace. Check compiled register and shared-memory usage against the Worked Example and record any spills. A shape-matched probe falsifies dispatch conformance if the recorded launch differs from the expected footprint. Full-coverage official B200 SOL at or below the control falsifies the speed hypothesis.
- **Depends on:** None.

[VERIFY: correctness] The card judge covers row coverage, normalization and output precision. Use the GPU launch probe in M0-gate for the dispatch contract.

Resource topology. The intermediate MMA consumption ledger is empty. Each CTA consumes its own FP32 statistics, and the only shared data within a CTA are partials for its local row collective where required. [SYNC: none] for cross-role supply. [GATHER: none] for input addressing. [PHASE: none] for consumer warpgroups.

### M0-gate

- [ ] **Whole-machine smoke certificate.** Run each dispatched kernel at its real workload shape and synchronize to confirm it completes. Record the passing smoke job before submitting the gate.
- [ ] **Correctness [VERIFY: correctness].** Require the unchanged card judge and integrity checks to pass for all eight workloads, with a complete timed group in the gate job. Attach per-workload outcomes and the group reading.
- [ ] **Mechanism-verification line.** Require a passing GPU probe of actual kernel launches for the full group. Capture the launched kernel identity, grid and block dimensions for the control and candidate, using the same card inputs on the same GPU. Assert one fused output launch per call and match each path's footprint in the Worked Example. In the middle batch the seed trace must resolve to the paired-row path and the candidate trace to the full-row path. The other workloads must match their seed path and launch footprint. Attach the measured trace and probe verdict to the gate.
- [ ] **B200 resource conformance.** Check the selected launch attributes and compiled resource metadata against the Worked Example. Check SM100 source coverage and the supported local compilation path.

Record the device geomean against the measured \(T_b\) baseline in §0. M0 closes on correctness, resource and mechanism evidence. If timing improves while the mechanism check misses, inspect the trace and re-attribute the result before closure.

### D1.1 Middle-batch dispatch comparison

- **Action:** Deliver a paired GPU dispatch and resource record for the confirmed seed and the existing D0.1 full-row candidate on the same aligned middle-batch workload.
- **Purpose:** Supersede D0.1's duplicated-reduction and smaller-grid estimates with the measured comparison in the Worked Example. The paired-row seed gives each active row subgroup its own full-width reduction. The candidate gives each row its own CTA-wide reduction. Both perform one logical activation read and one full-width sum of squares per row [ESTIMATE, from the ownership maps].
- **Trigger condition:** Apply the comparison to the official workload in the middle-batch interval in the Worked Example. Use the exact seed and candidate source identities and identical card inputs under the locked runner. Repeat the paired capture if either source changes.
- **Cost:** Account for the seed's row-scoped collectives, cluster placement and shared-memory reservation, and the candidate's CTA-wide synchronization and greater number of smaller CTAs. Report compiled registers, static and dynamic shared memory, and spill evidence for both. [ESTIMATE, B200 residency model in the Worked Example] The candidate can raise the resident-warp ceiling by removing the seed's shared-memory reservation. Additional CTA scheduling and changed cluster placement can offset that gain. If a measured price supports a future reopen, use that resource tradeoff as the candidate rationale for D0.1. Use local evidence to verify the mechanism and official full-coverage B200 SOL to judge the speed hypothesis.
- **Depends on:** ⇐ D0.1.

### M1-gate

- [ ] **Correctness [VERIFY: correctness].** Require the unchanged card judge and integrity checks to pass over the full timed group for the candidate.
- [ ] **Mechanism-verification line.** Attach a passing paired GPU launch probe. Verify the two kernel identities and grid and block footprints in the Worked Example, with one fused launch for each entry point. Record both resource reports and check the selected paths against the B200 limits. Use compiled allocations to account for B200 residency and report any spill loads or stores. A mismatched launch falsifies the dispatch comparison.
- [ ] **Device timing and official selection.** Report the workload and full-group `cupti_kernel_span` readings against their card \(T_b\) baselines. Use the official score of the exact candidate source with full coverage to judge improvement against the confirmed seed in §2. Record per-workload B200 timing if available for both sources. A full-coverage score at or below the seed falsifies the speed hypothesis.

## 4. Known dead ends

None established at decision level. The prior aggregate official scores do not assign a regression to any single path.

## 5. Global correctness / performance gate

- For every card workload use the SOL-ExecBench definition reference and workload tolerance from `eval/leaderboard.py`. Enforce the card's output shape, dtype, sanity and integrity checks. The Worked Example records the numeric tolerance. A correctness or structural miss blocks the gate.
- Preserve the card's cold-L2 per-call timing and input/output protocol. Report each workload and the device-time geomean on the `cupti_kernel_span` basis against §0. Use official B200 SOL with full workload coverage to select a faster artifact and assess the leader target.
- **PASS** — Record the satisfied predicate and its [MEASURED, job] evidence on one line.
- **N/A (workload-structural)** — Remove a line only when runtime evidence shows it is structurally inapplicable.
- **DEFERRED** — For a missed performance line, require measured same-envelope ref reachability, measured nonresponse to this phase's levers with a mechanism explanation, and a named planned receiving gate and structural change. Renew the evidence at every hop. A receiving gate that falsifies the mechanism must rule on the line directly. D0.1 has no receiving gate. Correctness, structural completion and lines owned by the current phase must close in that phase.
- **INFEASIBLE** — Apply the ref comparison and reachability rule in §6. Give a final ruling for every applicable line.

## 6. Rules

- Choose commit granularity within the DAG. Submit the gate as its own row. During build, record each sub-step's compile and local probe as a NEUTRAL checkpoint. After green, measure each delivery once and apply the watermark ratchet beyond measurement noise. For a bundled delivery, join the decision IDs and record the shared budgets and knobs. Attribute a revert to that bundle and unbundle before retrying unless its failure precondition has changed.
- Smoke-test each newly mounted high-risk runtime mechanism before adding another. If the same multi-decision bundle fails whole-machine twice in a row, unbundle and use a conservative form for the failing mechanisms. Record the required `[PLACEHOLDER: <id> → <real form>]` and `[RESTORED: <id>]` entries if used. Gate entry requires a clear placeholder ledger.
- Freeze the signature and M0 topology at closure. Mark readings [MEASURED] with provenance and predictions [ESTIMATE] with their derivation.
- Allowed reads include the card's contract, `prior/`, and `hw_kb/triton/sm100/` under the harness. Sealed ref source and teacher-only paths in the run policy are forbidden. Preserve licenses and attribution for reused local code. Reject prohibited reads, copied online implementation code and kernel bodies in the milestone.
- For INFEASIBLE, give a metric-by-metric, same-envelope ref comparison and route a proven block through the meta diagnosis. The driver requires BLOCKED reachability and an optimistic floor above its configured infeasibility margin.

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

- [ESTIMATE, exact inputs and limits prescribed by the card] `H = 1536`, `epsilon = 1e-6`. The SOL judge requires at least 0.99 of elements within `|out − ref| ≤ 1e-2 + 1e-2 × |ref|`, with finite values and the unchanged nonzero-reference sanity check. Source: `eval/leaderboard/problem.json`, `eval/leaderboard.py`.
- [ESTIMATE, dispatch derived from `prior/submission.py` and D0.1] Require contiguous, 16-byte-aligned `hidden_states`, `weight` and `output` for the table routes. The strided or misaligned path uses the seed's one-row padded reduction with 128 threads per CTA and a masked feature tail. Empty batch returns without a launch. The middle-batch predicate is `128 < B ≤ 1024`. For the remaining aligned cases, retain the seed's launch policy, including the single-row special cases. The large path uses two independent rows per CTA with an incomplete-row-group guard.
- Launch grid and block columns are one-dimensional. The wl4 launch pair is [MEASURED, paired GB300 probe below]. The other launch rows are [ESTIMATE, source-derived for the control and calculated from D0.1 for the candidate]. Batch sizes are prescribed by the card, and the `T_b` column is [MEASURED, the card's SOL board readings].

| Workload | Batch | B200 `T_b` (ms) | Control path | Control grid × block | D0.1 path | D0.1 grid × block |
|---|---:|---:|---|---:|---|---:|
| wl0 | 7 | 0.0099045 | replicated row, half writes | 14 × 96 | same | 14 × 96 |
| wl1 | 1 | 0.00992 | replicated row, half writes | 2 × 96 | same | 2 × 96 |
| wl2 | 32 | 0.009968 | full-row CTA | 32 × 192 | same | 32 × 192 |
| wl3 | 18 | 0.009984 | replicated row, half writes | 36 × 96 | same | 36 × 96 |
| wl4 | 539 | 0.014192 | paired rows | 270 × 384 | full-row CTA | 539 × 192 |
| wl5 | 14521 | 0.059472 | paired rows | 7261 × 64 | same | 7261 × 64 |
| wl6 | 11949 | 0.050369 | paired rows | 5975 × 64 | same | 5975 × 64 |
| wl7 | 64 | 0.0099845 | replicated row, half writes | 128 × 96 | same | 128 × 96 |

- [MEASURED, paired GB300 NCU probe via `gpu_entry.sh cmd` on 2026-11-27, profiler PID 1482596, seed submission 106230 source and candidate commit `5c25538`] At wl4 the seed launched `rmsnorm_pair` with 32 registers per thread and 768 static plus 49,152 dynamic shared-memory bytes per CTA. The candidate launched `_full_row` with 28 registers per thread and 32 static plus zero dynamic bytes per CTA. Both launches recorded zero local load and store sectors. These allocations are observations for the named sources.
- [ESTIMATE, dispatch and reduction accounting from the two sources] At wl4 the seed schedules `ceil(B / 2) = 270` CTAs with two independent six-warp row subgroups and a guarded final subgroup. The candidate schedules `B = 539` six-warp CTAs with one row per CTA. Each path computes 539 row statistics and accounts for 1,655,808 logical activation bytes (`B × H × 2 bytes`). The seed uses a subgroup rendezvous per active row and clusters of two CTAs. The candidate uses a CTA-wide rendezvous and a regular stream-ordered launch with cluster width one.
- [ESTIMATE, B200 residency from the measured allocations and the hardware limits below] The seed requires shared-memory opt-in and is bounded above by four CTAs per SM from shared memory, compared with five from thread and warp limits. The candidate is bounded above by ten CTAs per SM from thread and warp limits. These bounds correspond to 48 and 60 resident warps before allocation granularity and cluster placement. Check the effective limits on the selected binaries.
- [ESTIMATE, resource envelope from `prior/HARDWARE.md` and the B200 target profile] Apply the B200 ceilings to any local launch. Use the 148-SM scheduling ceiling for persistent grids, splits or per-SM workspaces via `FK_TARGET_SMS` clamped to the queried device count, and use the queried count when unset. The bandwidth ceiling is 8 TB/s. A CTA is limited to 1,024 threads and 48 KiB shared memory by default or 227 KiB with opt-in. A B200 SM is limited to 228 KiB shared memory, 65,536 registers, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs. Apply the tightest limit using compiled register and shared-memory allocations. Use clusters up to eight CTAs portably. The seed's 16-CTA placement at `B = 64` requires explicit SM100 support and nonportable opt-in. Check support on the device that actually launches it. Total memory, including harness and native allocations, stays below 180,000,000,000 bytes. Tensor-memory allocation for D0.1 is zero.
