# RMSNorm milestone

## 0. Problem statement and target

- Operator: row-wise RMS normalization with a shared per-column weight vector. The fixed workload group is listed in Worked Example.
- Golden reference: the card's eager PyTorch definition in `eval/leaderboard/problem.json`. Run the full card with `python3 eval/bench.py --mode all` through the existing GPU runner. The NCU entry is `eval/ncu_run.py`. This run has NCU disabled in `loop.toml`, and `arch_baseline.json` contains timing only.
- Hardware: NVIDIA B200, CC 10.0, SM100, 148 SMs [MEASURED] per the board profile, with 8 TB/s peak HBM bandwidth and 5 dense FP8 PFLOP/s [ESTIMATE, nominal ceilings in the repository B200 profile]. M0 uses ordinary CUDA cores for the reduction. Use the locked local GB300 runner for correctness, compilation and mechanism checks. Select performance hypotheses and official trials using B200 specifications and official B200 evidence.
- Objective: maximize official FlashInfer-track SOL over the full workload group. [MEASURED, `arch_baseline.json`] The timing-only SOL-ExecBench B200 scoring baseline $T_b$ has a group geomean of 0.02049079642723441 ms on the `cupti_kernel_span` device window. [ESTIMATE] The configured stop threshold is about 9.07% of that reference time, using the target from `student/governor_ledger.jsonl`.

target_ms: 0.001858118
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing entry `run(hidden_states, weight, output)`. Let $B$ be the row count and $H$ the hidden width. The card supplies packed row-major BF16 `hidden_states[B,H]`, a contiguous BF16 `weight[H]`, and preallocated packed row-major BF16 `output[B,H]`. Inputs are read-only.
- For each row $b$, $m_b=\frac{1}{H}\sum_{j=0}^{H-1}X_{bj}^2$ and $Y_{bj}=\operatorname{BF16}(X_{bj}(m_b+\epsilon)^{-1/2}W_j)$. The card defines $\epsilon$ in Worked Example. The eager reference uses FP32 for the mean square, inverse RMS and products, followed by the BF16 output conversion. The mean uses the full hidden width and the weight broadcasts over rows.

## 2. Decision DAG + phase order

- M0: D0.1 (fused row contract) → D0.2 (dispatch and CTA ownership) → D0.3 (issue order and segmented live-set contract) → D0.4 (fused topology evidence) → whole-machine smoke certificate → M0-gate. This is the only scheduled phase.
- Architecture seed: the staged `kernel.py` matches `prior/submission.py` byte for byte. Credit the supplied prior. Certify the seed on the evaluator before changing any source that already satisfies the decision. Record the decision and its build self-check in the ledger.
- Reference anchor: the verified seed's banked, workload-matched GPU signature in Worked Example supplies the M0 architecture and mechanism anchor. The paired eager traces provide the unfused launch-count comparison. `arch_baseline.json` supplies the timing-only B200 $T_b$ scoring baseline in §0.

## 3. Decision details

### M0 — fused row normalization

#### D0.1 Lock the fused data flow and precision

- **Action:** Fuse each call into a single GPU launch that computes the FP32 full-row statistic and weighted epilogue within the owning CTA and writes the supplied BF16 destination.
- **Purpose:** Eliminate global intermediates and kernel boundaries between normalization and output production.
- **Trigger condition:** First M0 delivery, for every batch regime.
- **Cost:** The activation values and reduction state have overlapping CTA-local lifetimes. Retain the activation values through the epilogue, then end their live ranges at output writeback. The inverse RMS is CTA-local. Global intermediate and TMEM allocations are zero [ESTIMATE, seed design].
- **Depends on:** None.
- [VERIFY: correctness] Use the card's numerical verdict for the destination-passing ABI and precision. The M0 launch trace verifies fusion.

#### D0.2 Assign CTA ownership by runtime batch regime

- **Action:** Dispatch by runtime row count using the seed's replicated, whole-row, and segmented regimes and their parameters in Worked Example.
- **Purpose:** For small batches, use disjoint output slices to supply more independent CTAs, each using the full row statistic. For the middle regime, map one CTA to a padded row and mask inactive columns. For large batches, map one CTA to a row, reduce across contiguous segments and retain the activation segments through the epilogue.
- **Trigger condition:** Once the fused row contract is in place, use the seed's runtime dispatch predicates for all card workloads.
- **Cost:** If the small-batch row has $P$ output owners, logical activation reads and row-statistic work grow by $P$ [ESTIMATE, from seed mapping]. Whole-row padding consumes execution slots. Segment retention adds register pressure. Compiled allocation determines residency and must fit the B200 bounds in §5.
- **Depends on:** ⇐ D0.1.
- [VERIFY: ncu-direct] Verify physical launch count, grid and block dimensions via the CUDA activity probe specified below.
- [SYNC: none] [GATHER: none] [PHASE: none]. The only collective is an intra-CTA row reduction. Activation, weight and output addresses are affine within each segment or wrapped row interval. Output owners have disjoint destination slices.
- Resource topology: CTA-private activation values feed the weighted epilogue. The CTA-local FP32 row statistic feeds the same CTA's output owners. These are scalar reduction and elementwise paths. Shared memory is limited to compiler-managed reduction scratch, with its resource usage checked from compiled metadata where available. There is no explicit exchange buffer, global workspace, persistent grid or MMA consumer.

#### D0.3 Fix the issue order and live-set contract by dispatch regime

- **Action:** Use the regime-specific ordering and fragment lifetimes below within the fused CTA, with the per-thread working-set budgets in Worked Example.
- **Purpose:** Preserve activation reuse through the row reduction and bound the register pressure from overlapping reduction and epilogue fragments.
- **Trigger condition:** Certify each compiled dispatch specialization after the fused data flow and CTA ownership are established.
- **Cost:** Activation fragments needed by the epilogue occupy registers across the reduction. Charge addressing temporaries and the inverse RMS scalar to the non-accumulator working set. Each segment's measured total live GPR peak conservatively bounds the non-accumulator subset.
- **Depends on:** ⇐ D0.1, D0.2.
- **Replicated [MEASURED, seed cubin inspection in Worked Example].** The full-row activation loads feed the reduction. The owned-slice weight load issues during the warp reduction, before the cross-warp handoff. Live reduction fragments are the activation fragments still feeding FP32 square partials, the partials, the retained owned activations, and the early weight fragment. The epilogue holds the owned activation and weight fragments, the inverse RMS, and the FP32 product through the BF16 conversion. Reduction-only activations are dead by the epilogue.
- **Whole-row [MEASURED, seed cubin inspection in Worked Example].** Masked activation loads and the FP32 square reduction precede inverse RMS and weight issue. The valid activation fragments survive the reduction alongside the FP32 partials and the validity/addressing state. The epilogue holds the remaining activation fragments, inverse RMS or scaled activations, weight fragments, and FP32 products or packed BF16 results awaiting their masked stores.
- **Segmented [MEASURED, seed cubin inspection in Worked Example].** Activation segments are read ahead of the CTA reduction. Loaded activation fragments and their live FP32 representations coexist with the FP32 square partials during accumulation, and the epilogue activation values survive the final reduction. The first weight fragment issues during inverse RMS setup, after the final reduction scratch read. The epilogue can hold the remaining scaled activation fragments alongside the current weight, FP32 product and packed BF16 output. Each store retires its segment's output fragment before the next weight fragment issues.
- **Lifetime and spill response.** The CTA reduction folds the FP32 partials into the row statistic. The BF16 output conversion ends the FP32 product's lifetime. On spill or budget overflow, shorten index and mask lifetimes first, then shorten conversion and product lifetimes and eliminate redundant activation copies within the segment. If the budget still misses, report the failing regime and segment for attribution.
- **MMA latency hiding: N/A.** The observed cubins use scalar and vector arithmetic with a CTA reduction. The intermediate MMA consumption-path ledger is empty, and MMA wait targets, pre-warm beats and a tensor-utilization floor are N/A.
- [VERIFY: ncu-direct] Extend the existing launch probe to record allocated registers and per-thread local memory for every specialization. Record the compiled issue order and segment live ranges as report evidence. Use the gate's allocation and spill predicates for acceptance.

#### D0.4 Match the fused topology to the verified seed

- **Action:** Compare the candidate's per-call launch footprint and resource readings with the banked seed signature for each card workload in Worked Example.
- **Purpose:** Ground the fused topology from D0.1 in observed launches and CTA resources, with a paired eager trace for the launch reduction.
- **Trigger condition:** After the fused path and its CTA resource contract are build-ready, use the candidate-lineage whole-machine smoke probe to collect the evidence for M0-gate.
- **Cost:** Capture warmed calls and read compiled launch metadata outside the scoring window. The probe adds zero launches to the timed call [ESTIMATE, capture performed separately].
- **Depends on:** ⇐ D0.1, D0.3.
- [VERIFY: ncu-direct] Use CUDA activity for per-call kernel counts and the paired Triton launch record for resolved geometry, shared memory, registers and spills. Apply the M0-gate predicates to the candidate readings.

#### M0-gate

- [ ] Whole-machine smoke prerequisite. On the candidate lineage use `PROBE_REQUEST` with the card's input and output allocation helpers. Call the staged entry, including JIT lowering, and synchronize after a call at every real workload in Worked Example. Record per-workload launch completion and a passing `PROBE PASS max_diff=n/a` certificate before submitting `M0-gate`. Numerical comparison belongs to the full evaluation.
- [ ] Correctness [VERIFY: correctness]. Obtain the full benchmark PASS on every workload under §5. Submit `M0-gate` as a standalone row.
- [ ] Mechanism-verification line [VERIFY: ncu-direct]. Use the harness's CUDA activity profiler path in `eval/leaderboard.py` for a non-numerical probe. Warm up the candidate and eager reference before capture. Profile one synchronized call at a time on identical card inputs, with input setup and DPS allocation outside capture. Count only CUDA kernel activities. For each workload, require the candidate `kernel_count` to match the banked seed count and be lower than the paired eager count. The expected counts and reduction are recorded in Worked Example [MEASURED, job 1795797937]. Report both counts and any discrepancy from the banked eager count. Missing traces or failed count predicates leave this line open.
- [ ] Launch conformance [VERIFY: ncu-direct]. Require the candidate's resolved grid and block dimensions to match the banked seed signature for each workload [MEASURED, job 1795797937]. Read the dimensions from CUDA activity launch metadata or pair the observed device kernel with the resolved grid and compiled warp count from Triton's launch record. Report the observed geometry, compiled registers and shared memory where exposed, and check the allocations against §5. Geometry mismatches or resource limit breaches falsify the contract.
- [ ] D0.3 live-set conformance [VERIFY: ncu-direct]. For each workload's compiled kernel, require `regs_per_thread` at or below the regime ceiling in Worked Example and zero spill loads and stores [MEASURED, zero stack and local allocation in the seed cubins]. With NCU disabled, use the launch probe's compiled `n_regs` and require `n_spills = 0` (Triton's local-memory word count). Report the observed values by specialization. A ceiling breach or spill falsifies the budget.
- [ ] Record the workload-group device geomean and its ratio to the [MEASURED] board reference in §0. M0 closes on smoke, correctness and mechanism conformance. The global device-time target is evaluated independently of M0 closure.

Gate ruling:

- **PASS** records the observed value with `[MEASURED, job …]` on one line. A timing pass with a mechanism miss leaves M0 open for attribution.
- **DEFERRED** requires a measured reference meeting the line within the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate and mechanism that can falsify the hypothesis. M0 has no later receiver and must close every applicable line or reach the INFEASIBLE ruling.
- **INFEASIBLE** requires measured attempts and a metric-by-metric comparison under §6. The final ruling comes through meta diagnosis.
- **N/A** removes a line found structurally inapplicable at runtime. Missing evidence for an applicable line keeps it open.

## 4. Known dead ends

- No evaluated student trajectory entries. Iteration 0 ended before evaluation, with no measured kernel dead end (`student/status.jsonl` and the run log).

## 5. Global correctness / performance gate

- Use the card's full SOL-ExecBench check and its fresh-input rounds on every workload. The card defaults are `max_atol = 1e-2`, `max_rtol = 1e-2`, and `required_matched_ratio = 0.99` [ESTIMATE, fixed harness parameters in `eval/leaderboard.py`]. The match bound is absolute error ≤ `max_atol + max_rtol * abs(reference)`. Preserve the shape, dtype and tensor sanity checks. If the check fails, inspect full-width reduction coverage, duplicate or missing output ownership, and the FP32-to-BF16 conversion boundary.
- Preserve the original device timing protocol and coverage. Compare like timing windows, record the timing basis, and use the geomean over the complete group. Official B200 SOL and device time are distinct readings. A local GB300 result is directional, with official B200 evaluation required for the target comparison.
- Enforce the B200 resource ceilings during local development [ESTIMATE, hardware bounds from `prior/HARDWARE.md`]. Shared memory is at most 48 KiB per CTA by default or 227 KiB with opt-in, and 228 KiB across resident CTAs per SM. Respect 65,536 32-bit registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. Use the strictest limit after compiled register and shared-memory allocation granularity, including reduction scratch. Keep the total HBM footprint within 180,000,000,000 bytes, including harness and native allocations and runtime headroom. M0 uses no clusters, tensor-memory allocations, or per-SM workspaces.
- Derive the architecture at runtime. Keep the SM100 path portable across the full workload group and use SM103 for local builds. For any SM-sized scheduling, split-count sizing or workspace calculation, use the queried SM count capped by `FK_TARGET_SMS` when present, with 148 locally [ESTIMATE, harness setting]. M0's grids enumerate actual row and slice work.

## 6. Rules

- Follow the phase order and the dependency edge. Substeps have build self-checks. The M0 gate is a separate delivery row with the whole-machine acceptance readings. Freeze the signature and M0 topology at gate closure. Subsequent tuning requires a planned milestone decision.
- Measure each commit once after green and mark its source. The driver records build rows as NEUTRAL and uses local probes for self-checks. Reuse an eligible unchanged tree's measured reading per the driver. Apply the performance ratchet above measurement noise. When bundling decisions, record their joined IDs, shared resource budgets and knobs. A revert or dead-end entry applies to the composite bundle. Unbundle by default on retry, and require a changed precondition before repeating a reverted bundle.
- Mount high-risk runtime mechanisms individually with a smoke after each mount. If the same multi-decision bundle FAILs whole-machine twice in a row, unbundle it before retrying. Any temporary conservative form must carry the driver's placeholder record and be cleared before gate submission.
- Use `[MEASURED]` with job or archive provenance for observations and `[ESTIMATE]` with a source or derivation for predicted values and static seed settings.
- Allowed sources: the current workspace's `kernel.py`, `prior/`, `milestone.md`, the read-only harness and card definition, the supplied KB and installed DSL sources allowed in the student prompt. Forbidden sources: other branches, oracle/reference implementation trees outside the approved card inputs, and external copies of the target implementation. Use the staged seed and retain its attribution. Online code cannot enter the milestone, a probe or the KB. Reject a submission that violates the L0 boundary or the card's integrity checks.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A metric the reference meets within the same resources does not justify INFEASIBLE. Only a meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold] stops the driver.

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

- [ESTIMATE, exact card constants from `eval/leaderboard/problem.json`] $H=7168$ and $\epsilon=10^{-6}$. The inputs and destination use BF16.
- [ESTIMATE, source-inspected launch parameters from `kernel.py` and `prior/submission.py`] Use the replicated regime for $B\le64$: $P=14$ for $B=1$, $P=7$ for $1<B\le7$, $P=4$ for $7<B\le32$, and $P=2$ otherwise in this regime. The grid is $(B,P)$, each CTA has 16 warps and owns $H/P$ outputs, and the cyclic full-row tile has width 8192. Use the whole-row regime for $64<B<1024$, grid $(B,)$, 8 warps, and masked width 8192. Use the segmented regime for $B\ge1024$, grid $(B,)$, 4 warps and 7 segments of width 1024.
- [ESTIMATE, derived] At 32 threads per warp, the respective blocks are 512, 256 and 128 threads. The warp-only residency upper bounds are 4, 8 and 16 CTAs per SM respectively. Lower these bounds using actual compiled register and shared-memory requirements.

**D0.4 banked seed signature.** [MEASURED, locked GB300 job 1795797937, `.jobs/1795797937/log.txt`] The probe recorded `PROBE PASS max_diff=n/a` on the staged seed identified by `prior/SOURCES.json`. CUDA activity counted kernels per warmed, synchronized call on identical card inputs. Triton's matching launch record supplied the resolved geometry and compiled resource readings. Every workload measured eight fewer seed launches per call than eager. [MEASURED, GB300 job 1795797990] The same seed passed full card correctness on every workload.

| Workload | Batch | Seed launches/call | Eager launches/call | Seed grid | Seed block | Seed regs/thread | Seed shared B/CTA | Seed `n_spills` |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| wl0 | 7 | 1 | 9 | (7, 7, 1) | (512, 1, 1) | 28 | 64 | 0 |
| wl1 | 1 | 1 | 9 | (1, 14, 1) | (512, 1, 1) | 28 | 64 | 0 |
| wl2 | 32 | 1 | 9 | (32, 4, 1) | (512, 1, 1) | 28 | 64 | 0 |
| wl3 | 18 | 1 | 9 | (18, 4, 1) | (512, 1, 1) | 28 | 64 | 0 |
| wl4 | 539 | 1 | 9 | (539, 1, 1) | (256, 1, 1) | 52 | 32 | 0 |
| wl5 | 14521 | 1 | 9 | (14521, 1, 1) | (128, 1, 1) | 72 | 16 | 0 |
| wl6 | 11949 | 1 | 9 | (11949, 1, 1) | (128, 1, 1) | 72 | 16 | 0 |
| wl7 | 64 | 1 | 9 | (64, 2, 1) | (512, 1, 1) | 28 | 64 | 0 |

The register and shared-memory columns are observed allocations. Apply the existing §5 resource bounds and D0.3 spill and register-ceiling checks at the gate. [MEASURED, GB300 NCU job 1795799055, wl0 only] The sampled kernel had zero local load/store sectors, zero shared-memory load/store bank conflicts and 0% tensor-pipe activity. The NCU sample provides diagnostic evidence for wl0.

**D0.3 live-set readings and budgets.** [MEASURED] The seed's SM103 and SM100 cubins, compiled offline from the attributed `kernel.py` with the launch specializations above, gave the same `nvdisasm` live GPR peaks and zero stack and local allocation in `cuobjdump`. The reduction window runs through the final read from reduction scratch. The epilogue window runs from there through the final output store. The replicated row covers every slice specialization. Archived GB300 job 1795758492 measured the allocated counts via CUDA activity. Its smoke and launch trace recorded one seed launch versus nine eager launches per workload [MEASURED, job 1795758492]. Use the candidate-lineage probe in M0-gate for current acceptance evidence. The ceilings are [ESTIMATE], in 32-bit GPR words per thread, with headroom above the measured peaks. They bound both the non-accumulator working set and the full compiled GPR allocation.

| Regime | Reduction peak [MEASURED] | Epilogue peak [MEASURED] | GB300 allocated [MEASURED] | GPR ceiling [ESTIMATE] |
| --- | ---: | ---: | ---: | ---: |
| Replicated | 23 | 22 | 28 | 32 |
| Whole-row | 43 | 48 | 52 | 56 |
| Segmented | 66 | 68 | 72 | 80 |

- [ESTIMATE, B200 resource arithmetic] The ceilings budget at most 16,384, 14,336 and 10,240 registers per CTA for the replicated, whole-row and segmented regimes respectively. At those ceilings the register file can accommodate 4, 4 and 6 CTAs per SM respectively. Actual residency also obeys the warp and shared-memory limits in §5.

- [MEASURED, archived official B200 results in `prior/baseline-b200.json`] The seed-hash standalone submission was correct for all eight workloads and scored 0.778375 SOL. The recorded public leader scored 0.937995 SOL. These are score anchors. The current lineage's timing and comparison to the configured device threshold are pending evaluation.
