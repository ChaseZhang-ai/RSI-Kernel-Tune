# RMSNorm milestone

## 0. Problem statement and target

- **Operator and scope** — Destination-passing RMSNorm on contiguous BF16 rows with one shared feature-weight vector. The frozen card and Worked Example define the full official workload group.
- **Reference** — The run's sole timing anchor is the official B200 board `T_b` group geomean, 0.0059959335 ms [MEASURED, `arch_baseline.json`]. The correctness golden model is the card's eager definition. `eval/bench.py` runs the frozen protocol and `eval/ncu_run.py` is the card's profiling target. The board timing reference has no NCU signature in this run.
- **Starting artifact and official objective** — The active `kernel.py` matches the recorded source digest of submission #106855. The seed achieved SOL 0.495198 with all eight workloads timed and zero reported failures. The public B200 leader is 0.818143 [MEASURED, `prior/B200_CAMPAIGN.json`]. Official per-workload timings for this seed are absent from that campaign record.
- **Target** — The driver's stop is the full-group device-time geomean in the frozen timing window. The configured threshold implies about 8.2315× the board reference geomean [ESTIMATE, reference geomean divided by the driver target].

target_ms: 0.0007284171
target_window: device

- **Hardware envelope** — Target B200 SM100/SM100a, CC 10.0, 148 SMs, 8 TB/s advertised HBM and board clocks of 1500 MHz SM / 3996 MHz memory (target hardware profile and card). The local GB300 uses CC 10.3 with 152 observed SMs (run hardware policy). This operator uses FP32 scalar arithmetic and a row reciprocal square root, with zero tensor-core work [ESTIMATE, seed and math contract]. The HBM ceiling prices the bulk hypothesis. Use an official B200 reading to price the scalar and reduction path.
- **Resource limits for every variant and sweep** — B200 permits 48 KiB default shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM. Count static, dynamic, padding and buffers in the sum. Bound residency by 65,536 registers per SM, 255 registers per thread, 64 warps per SM, 2,048 threads per SM, 32 CTAs per SM and 1,024 threads per CTA. The portable cluster ceiling is 8 CTAs. A ceiling of 16 requires explicit SM100 support and opt-in. Count all resident TMEM against 512 columns (256 KiB per SM) and the allocation granularity. Use the run's 180,000,000,000-byte HBM budget for inputs, outputs, the harness, PyTorch and native workspaces together. Leave runtime headroom. Resource numbers are hardware or run-policy limits.
- **Portability** — Build locally for SM103 and cross-check the exported source for SM100. For SM-sized schedules or workspaces, use the smaller of a supplied `FK_TARGET_SMS` and the runtime device count. With the override absent, use the runtime count. The seed grid derives from workload size.

## 1. Problem contract (Math Spec)

| Tensor | Layout | Type |
|---|---|---|
| `hidden_states` | Contiguous row-major `[B,H]` | BF16 |
| `weight` | Contiguous `[H]`, shared by all rows | BF16 |
| `output` | Caller-allocated contiguous row-major `[B,H]` | BF16 |

- **Interface** — `run(hidden_states, weight, output)`. Inputs are read-only. Each output element depends on its own row and the supplied feature weight.
- **Math** — Let `x` and `w` be the FP32 values of the BF16 inputs. For each row `r`, let `m[r] = sum_j(x[r,j]^2) / H` and `s[r] = rsqrt(m[r] + epsilon)`. The output at `(r,j)` is the BF16 conversion of the FP32 expression `(x[r,j] * s[r]) * w[j]`. The Worked Example gives the card's fixed epsilon.
- **Precision** — Keep the sum of squares, normalization and weight product in FP32 and convert at the output. Protect invalid rows in partial tiles. An empty batch requires no writes.

## 2. Decision DAG + phase order

| Phase | Decisions | Dependency and goal |
|---|---|---|
| M0 | D0.1 → D0.2 → D0.3 → M0-gate | Initialize the exact confirmed seed's numeric contract, fused data flow and launch regimes. The real-shape smoke and full-card correctness make this tree usable for isolated comparisons. |
| M1 | D1.1 and D1.2 → M1-gate. D1.3 → D1.4 is the independent seed audit and contract proposal. | D1.1, D1.2 and D1.3 derive from D0.3. Test the small-batch and bulk paths independently on the same accepted M0 tree. Each candidate has its own commit and full-card correctness reading. |

The priority for official evaluation is the small-batch reduction trial, followed by the bulk weight-traffic trial. The first targets the larger set of workloads with too few row CTAs to fill B200. The second targets repeated load requests beside the compulsory bulk input and output transfers. Start the bulk trial while the small-batch trial is queued. Check the campaign's pending trials and recent variants when those fields are populated. Preserve the seed and the strongest full-coverage official result. The coordinator can submit each distinct correct candidate while its independent comparison proceeds. Treat local timing as mechanism evidence and apply the driver rules to local milestone acceptance. Use official B200 evidence for candidate ranking and selection.

## 3. Decision details

### M0 — Full-coverage fused seed

#### D0.1 Destination and precision contract

- **Action** — Adopt the active seed's destination-passing interface and FP32 row statistics and epilogue. [VERIFY: correctness]
- **Purpose** — Preserve the card's output and its tolerance on every batch regime.
- **Trigger condition** — Every invocation of the frozen card.
- **Cost** — FP32 working values and one final BF16 conversion per output. External FP32 intermediates would require an extra storage contract and are excluded.
- **Depends on** — None.

#### D0.2 Fused row ownership and live values

- **Action** — Use a single fused Triton launch for each nonempty call, with exclusive CTA ownership of complete rows and a CTA-local reduction. [VERIFY: ncu-direct] [SYNC: none] [GATHER: none] [PHASE: none]
- **Purpose** — Keep row statistics and activation fragments local until writeback. The affine feature path and same-role threads need no cross-role supply protocol.
- **Trigger condition** — Every nonempty workload in the card. The owning CTA computes and consumes each row statistic within the same launch.
- **Cost** — MMA consumption-path ledger and inter-kernel intermediate ledger are empty. The only allowed shared allocation is compiler-owned scratch for the intra-CTA row collective, live during that collective. Its partials are produced and consumed by the threads reducing the same row. The preflight observed the scratch size in the Worked Example. There is no explicit shared tile, TMEM or native workspace.
- **Depends on** — ⇐ D0.1.

| Segment | Issue and live-set contract | Falsification |
|---|---|---|
| Row statistics | Activation fragments remain thread-resident for reuse. The squares and FP32 partials live through the CTA-local reduction. Only partials may use its compiler scratch. | Re-reading activation after the collective, staging a full row or spilling fragments would falsify the live-set hypothesis. |
| Output | The FP32 row scale is ready before normalization. The activation, applicable weight fragment and scale may overlap until the FP32 result is converted. The conversion ends the FP32 result's live range. | Positive spill counts or another kernel launch require inspecting the compiled resource report and live ranges. |

The live-set cap is the register budget of the selected B200 residency after allocation rounding. Inspect compiled registers, spill counts and shared memory. Shorten the live range of scale and weight fragments if the budget is exceeded. Escalate a remaining resource mismatch with the measured compiler or launch report.

#### D0.3 Seed work partition and bounded tuning domain

- **Action** — Establish the seed's row-tile regimes, with full-feature coverage per owned row and masked final partial tiles. [VERIFY: ncu-direct]
- **Purpose** — Make each launch regime observable while preserving inner feature contiguity and independent row ownership.
- **Trigger condition** — Dispatch by batch regime as mapped in the Worked Example. Empty batches return without launching. Start each independent trial from the accepted M0 seed and preserve the seed specialization selected for the protected workload in the Worked Example.
- **Cost** — A CTA has one row group and the row collective's bounded scratch. Freeze CTA ownership, regime partition, row tiling and the fused memory path. The within-CTA small-batch reduction width and register reuse of row-invariant weights are leaf levers on that topology. The collective uses scratch only when the selected width needs it. Record the seed stage count as its starting value. A challenger needs an official B200 result for its exact submitted source digest with every card workload timed and passing before promotion. Retain the confirmed seed while a challenger is pending or has incomplete coverage. Use local GB300 correctness, smoke and SM100 cross-compilation as development evidence.
- **Depends on** — ⇐ D0.2.

### M0-gate

- [ ] **Whole-kernel smoke certificate** — A GPU `PROBE PASS` for successful lowering and completed launch of each delivery specialization at every real card shape, including tail cases, before submitting the gate. Use the smoke job's launch-only verdict.
- [ ] **Full-card correctness** [VERIFY: correctness] — Every workload passes the unmodified SOL harness with the tolerances and integrity checks in §5. Obtain a whole-machine reading on the accepted tree and record full-group device time.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — One kernel launch per nonempty call [ESTIMATE, fused ownership contract] with the block and grid dimensions derived from the seed table in the Worked Example. On the representative workload, total collective scratch stays at or below the GB300 seed's preflight allocation [MEASURED, job 1795804624]. Use a GPU launch trace and compiler metadata when the loop has automatic NCU disabled. A second launch, a different block/grid footprint or excess scratch falsifies the M0 form. Record timing against board `T_b` as a reading.

### M1 — Independent reduction-latency and weight-traffic trials

#### D1.1 Warp-local reduction for small batches

- **Action** — Tune the small-batch reduction to one warp per row CTA using the standard Triton path, keeping the same independent CTA count and FP32 reduction semantics.
- **Purpose** — Remove the cross-warp collective from the latency path on B200 when the batch launches fewer CTAs than available target SMs. Keeping the CTA count preserves the available row parallelism.
- **Trigger condition** — Apply the candidate only to the small-batch regime. Compare the same input shapes and launch grid with the exact M0 seed. Confirm the seed's scratch use and the candidate's scratch-free reduction with an on-GPU probe.
- **Cost** — More elements per lane and potentially a longer local reduction chain. The candidate uses neither a cross-CTA exchange nor explicit shared storage. Check the compiled registers, spills and SM100 support before evaluation. Missing scratch removal, new spills, incomplete coverage or a flat/worse official B200 small-batch reading falsifies the hypothesis.
- **Depends on** — ⇐ D0.3.

#### D1.2 Register reuse of weights for bulk rows

- **Action** — Reuse each lane-owned feature-weight fragment across the bulk rows that consume it, leaving the seed's CTA row count and activation/output mapping intact.
- **Purpose** — Reduce duplicate global weight-load demand and associated LSU/cache pressure during bulk streaming.
- **Trigger condition** — The bulk regime only. First compare weight loads with the M0 specialization. Test explicit register reuse where the lowered seed repeats loads of a feature fragment for rows sharing lane ownership.
- **Cost** — Weight fragments stay live longer. Keep shared scratch within the seed's collective contract, with zero spill and at least the seed's effective bulk residency on B200. There is no new workspace or cross-warp weight exchange. Identical weight-load demand, new spills, lost residency or flat/worse official B200 bulk timings falsify this candidate. Cache hits may absorb repeated requests, so the change in requested bytes alone leaves HBM savings open.
- **Depends on** — ⇐ D0.3.

#### D1.3 Complete the D0.2 seed live-set ledger

- **Action** — Attach the Worked Example's per-specialization non-accumulator working-set caps to D0.2's Row statistics and Output segments.
- **Purpose** — Bound simultaneous register lifetimes by segment and account separately for the rounded register allocation used to check B200 residency.
- **Trigger condition** — Audit the accepted M0 seed at each dispatch and masking specialization. Use the measured segment peaks as candidate caps for a reproduced seed [ESTIMATE, same specialization and toolchain].
- **Cost** — Count the peak live general-purpose register words per thread from kernel entry through the last row-scale production for Row statistics, and from the first row-scale production through the last output store for Output. Charge transient FP32 reduction partials to the working set because there is no separate resident accumulator allocation. Record the compiled-seed probe verdict in a notes-only delivery. A peak above its matched cap falsifies the candidate budget for that segment. Apply D0.2's spill response if the resource check fails.
- **Depends on** — ⇐ D0.3.

#### D1.4 Candidate M0 fragment and live-GPR contract

- **Action** — Record a candidate D0.2 contract [ESTIMATE, adoption on a priced reopen] pairing each exact-seed specialization's measured live-GPR caps with the fragments that may coexist in its Row statistics and Output segments.
- **Purpose** — Give the foundation a per-segment budget for simultaneous live values, with rounded register allocation accounted for separately in the B200 residency check.
- **Trigger condition** — Use D1.3's exact-seed probe evidence at each dispatch and masking specialization. Match both segment windows to the corresponding Worked Example row [MEASURED, job 1795806888]. Record the paired ledger as a notes-only delivery. Adoption into the M0 contract requires a priced reopen.
- **Cost** — Count all live GPR words per thread in each window, including transient FP32 partials and addressing temporaries. A peak above the matching cap or any spill falsifies the candidate contract for that specialization. Use the compiled-seed probe verdict for verification and record the disassembly as evidence. Apply D0.2's spill response to a resource mismatch.
- **Depends on** — ⇐ D1.3.

| Segment | Fragments allowed to coexist | Exact-seed cap [MEASURED, job 1795806888] |
|---|---|---|
| Row statistics | Retained activation and any already-issued feature-weight fragments, FP32 squares and reduction partials, produced scales in the overlap window, and GPR addressing temporaries. Only the collective partials may use its compiler scratch. | Peak from entry through the last row-scale production ≤ the matched Row statistics cap in the Worked Example. |
| Output | Retained activation, applicable feature weights and ready FP32 scales, any remaining reduction partials during the overlap window, FP32 epilogue values and packed output fragments, and GPR addressing temporaries. Conversion ends the FP32 result's live range. | Peak from the first row-scale production through the last output store ≤ the matched Output cap in the Worked Example. |

### M1-gate

- [ ] **Coverage and timing** [VERIFY: correctness] — The closing tree passes all card checks and yields all timed workloads. Its full-group `device_median_ms` geomean meets §0's driver target, anchored to board `T_b` [MEASURED, `arch_baseline.json`]. Record official SOL separately when returned and compare with the confirmed seed and the public leader in §0.
- [ ] **Mechanism-verification line** — For each retained change, record a paired GPU probe verdict against M0. The small-batch candidate removes the preflight-observed collective scratch while leaving the grid unchanged [ESTIMATE, single-warp collective]. The bulk candidate lowers weight requests by at least one repeated lane-owned fragment per affected full tile relative to M0 [ESTIMATE, one reused fragment replaces a duplicate load]. For the bulk check, compare weight-address loads, lane coverage and widths in the compiled specializations in the GPU probe job, then verify equivalent output on a real bulk tile and its tail. Use per-workload global load counters when available for traffic attribution. Keep compiled instruction details as probe evidence.
- [ ] **Attribution** — Record each independent trial's evidence. At least one intended mechanism must be verified on the closing tree. A timing pass with a missing mechanism reading requires re-attribution before closure.

## 4. Known dead ends

- The current student trajectory is empty. The run log records iteration zero exhausting its work because the milestone file was absent.
- Historical official coverage caution, separate from this trajectory. Submission #106231 had runtime errors on the small-batch workloads in the Worked Example. The next partial source timed six of eight workloads with no failed-workload IDs in the campaign summary. The confirmed seed subsequently timed all eight [MEASURED, `prior/baseline-b200.json` and `prior/B200_CAMPAIGN.json`]. Keep full-card coverage when evaluating either variant and use per-workload verdicts to localize any recurrence.

| Decision and source | Official B200 symptom | Retry precondition |
|---|---|---|
| D1.1 blanket one-warp dispatch, submission #107480, source SHA-256 `b9923c129da69da50c11f82e6518919276c078162a5f9bde6ca1ccfe685692b3` | The protected workload reported `RUNTIME_ERROR` with no detail, leaving 7 of 8 workloads timed [MEASURED, `prior/B200_CAMPAIGN.json`]. GB300 correctness and SM100 cross-compilation passed for this source [MEASURED, prior D1.1 reading]. The B200 failure mechanism is unresolved. | Keep the protected seed specialization and isolate the reduction-width trial to the eligible workloads in the Worked Example. Pending submission #107618 layers bulk weight reuse over the same small-batch dispatch. Evaluate independent bulk trials from the confirmed seed to isolate weight reuse. |

## 5. Global correctness / performance gate

- The current card uses `max_atol = 0.01`, `max_rtol = 0.01` and `required_matched_ratio = 0.99` (configured defaults in `eval/leaderboard.py` with no workload overrides in the card). In every required check, the fraction of elements satisfying `abs(got - ref) <= max_atol + max_rtol * abs(ref)` must meet the matched ratio, and the harness's sanity and integrity checks must pass. Keep randomized inputs, buffer handling and timing unmodified.
- Use the complete group and its device-window geomean for the RSI target. Use the original DPS boundary and cold-L2 timing protocol. Board `T_b` is archived. There is no same-job timing ratio against it. M0 closes on smoke, correctness and the launch mechanism with timing recorded. M1 closes at the configured target with the observed mechanism.
- **Advisory attribution** — Inspect compiled registers, shared bytes, spills and CTA residency for each variant. For a small-batch miss, compare collective scratch/traffic and report barrier and scoreboard stalls if collected. A conflict spike suggests checking the collective's layout. Increased shared wavefronts with clear conflicts suggest checking repeated staging or exchange. For a bulk miss, compare requests attributed to the weight and compulsory activation/output streams, then check residency, spill sectors and DRAM bytes where available. A drop in weight requests with unchanged DRAM bytes is consistent with hits in the cache hierarchy.

## 6. Rules

- **Delivery** — Decisions are build steps. Use a separate gate row (`M0-gate`, `M1-gate`) for acceptance. In the build phase, intermediate commits compile and use local probes and record NEUTRAL until the first full gate. After correctness PASS, measure each changed tree once and record its source. Preserve the local timing watermark outside noise under the driver rule. Keep independently correct official candidates available to the coordinator regardless of local timing order. Use `+` for bundled decision IDs and record the budgets and knobs shared by the bundle. A bundle verdict applies at that granularity. Retrying a member alone supplies its own evidence.
- **Build failure path** — Mount each new high-risk launch mechanism separately and smoke it before mounting another. If the same bundle fails the whole-machine check twice in a row, unbundle it and allow a temporary conservative form for first green. Prefix the affected change with `[PLACEHOLDER: D<x>.<y> → <real form>]`, restore independent mechanisms individually, and record `[RESTORED: D<x>.<y>]` on each restoration. Clear the placeholder ledger before gate closure.
- **Evidence and four-state ruling** — A clean `PASS` records mechanism, measurement and job on one line. `N/A` removes a line shown structurally inapplicable at runtime. `DEFERRED` needs measured reachability on the reference within the resource envelope, measured local non-response with an explanation and a named later gate with a receiving mechanism and falsification condition. `INFEASIBLE` requires a metric-by-metric reference comparison and a reachability counter-proof before the meta diagnosis may stop the driver. The final gate resolves every deferred line with PASS or INFEASIBLE. Correctness and topology completion are rigid. Label observed values [MEASURED] with provenance and analytic projections [ESTIMATE] with the derivation.
- **Source and integrity** — Read the card's `kernel.py`, `eval/`, `window.toml`, run records, `prior/` and the relevant `hw_kb/triton/sm100/` entries. The active `kernel.py` is the seed. The provenance manifest lists unknown prior-source licensing. Use prior material to identify decisions and values and confirm the license before taking source code from another implementation. Use public material for mechanisms in your own words. Certify new hardware-interface claims on a GPU before using them as KB evidence. Oracle bodies, hidden optimized reference source and copied online code are forbidden in the milestone and probes. Reject deliveries that change harness integrity, workload coverage, timing boundaries, or reuse timed data from other calls.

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
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Card constants** — Feature width `H = 512`, `epsilon = 1e-6`, BF16 input, weight and output (`eval/leaderboard/problem.json`).
- **M0 settings from active seed source** — Small batches up to 64 use 1 row per CTA. Intermediate batches up to 1024 use 4. Larger batches use 8. All start at 4 warps and 1 stage. Small tiles use 1 feature segment and the grouped tiles use 2. Grid size is the ceiling of batch size divided by rows per CTA. Tail masking is enabled when that division has a remainder. The configured CTA width is 128 threads.
- **Preflight observation** — The representative wl0 seed launch had a grid of 7, 128 threads per CTA, 16 bytes dynamic shared, 0 bytes static shared and 0 local load/store sectors [MEASURED, GB300 job 1795804624]. This job establishes a feasible local launch and scratch footprint on the seed.

| Workload | Batch rows (card) | M0 grid [ESTIMATE, seed launch formula] | Partial tile | B200 board T_b [MEASURED, card] | B200 board T_SOL [MEASURED, card] |
|---|---:|---:|---|---:|---:|
| wl0 | 7 | 7 | no | 0.003712 ms | 0.000400 ms |
| wl1 | 1 | 1 | no | 0.0040635 ms | 0.000400 ms |
| wl2 | 32 | 32 | no | 0.003696 ms | 0.000400 ms |
| wl3 | 18 | 18 | no | 0.003680 ms | 0.000400 ms |
| wl4 | 539 | 135 | yes | 0.003920 ms | 0.000500 ms |
| wl5 | 14521 | 1816 | yes | 0.025248 ms | 0.004300 ms |
| wl6 | 11949 | 1494 | yes | 0.021248 ms | 0.003600 ms |
| wl7 | 64 | 64 | no | 0.003872 ms | 0.000400 ms |

- **D0.3 protected workload** — Keep the confirmed seed specialization on wl2 (UUID `0315f2ba-9254-4de4-854e-7aafe6460edc`, 32 rows) in all independent trials. The seed settings are 1 row per CTA, 4 warps, 1 stage and no tail mask (`kernel.py`), yielding a 32-CTA grid [ESTIMATE, seed launch formula]. Submission #106855 timed the full card, including this workload [MEASURED, `prior/B200_CAMPAIGN.json`].
- **D1.1 bounds and price** — Test 1 warp and 32 threads per CTA against the seed's 4 warps and 128 threads, with the original grid, a single local row, and zero compiler collective shared memory in the candidate [ESTIMATE, warp-local ownership]. Apply to wl0, wl1, wl3 and wl7, with wl2 using the D0.3 protected launch. At the largest small launch, 64 CTAs can reach at most 64 of 148 B200 SMs [ESTIMATE, one CTA per active SM at best]. The proposed exchange savings must offset more FP32 work per lane. Check the footprint at wl1 and wl7 and use their official readings together with the other small batches.
- **D1.2 bounds and price** — Apply to wl5 and wl6 with 8 rows, 4 warps and 1 stage per CTA (seed settings). Read the allocated registers and shared bytes per CTA from the compiled kernel, using the rounded values to cap occupancy. The effective B200 CTA limit is the minimum of the CTA cap and the floor of each SM resource budget divided by the CTA's usage of that resource, accounting for register partition constraints. At four warps, 16 CTAs per SM is the warp-only ceiling [ESTIMATE, `64 / 4`]. Use the seed's actual effective residency and zero spill as bounds on the candidate.
- **Bulk traffic scale** — Ideal compulsory traffic per cold call is `2 * H * (2 * B + 1)` bytes for one BF16 input read, one output write and one weight-vector read [ESTIMATE]. That is 29,740,032 bytes for wl5 and 24,472,576 bytes for wl6. At 8 TB/s, the corresponding ideal HBM times are 0.003718 ms and 0.003059 ms [ESTIMATE, bytes divided by peak bandwidth]. These are hardware-envelope estimates. The anticipated improvement in D1.2 is fewer weight requests, whose actual timing contribution still requires paired official B200 results.

- **D1.3 live-range evidence for D0.2** — [MEASURED, job 1795806888, green M0 source `481b12b306c1`] The caps below are peaks from `nvdisasm` live-GPR counts, in 32-bit words per thread. The probe aligns those counts with the row-scale production and output stores. SM103 cubins launched on GB300 and SM100 cross-compiled cubins gave the same segment peaks. The full card and both grouped divisible-batch specializations launched with zero compiler-reported spills on GB300. Board `T_b` supplies timing.

| M0 seed specialization | Row statistics cap (words/thread) | Output cap (words/thread) |
|---|---:|---:|
| Small, wl0–wl3 and wl7 | ≤ 14 | ≤ 13 |
| Intermediate, masked (wl4) | ≤ 30 | ≤ 30 |
| Bulk, masked (wl5–wl6) | ≤ 53 | ≤ 53 |
| Intermediate, divisible batch | ≤ 30 | ≤ 30 |
| Bulk, divisible batch | ≤ 52 | ≤ 50 |
