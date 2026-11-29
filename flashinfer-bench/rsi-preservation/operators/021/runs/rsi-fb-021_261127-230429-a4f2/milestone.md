# RMSNorm milestone

## 0. Problem statement and target

- Normalize each hidden-state row by its root mean square and apply a shared per-column weight. The frozen workload group and seed parameters are in the Worked Example.
- The golden reference is the FP32 PyTorch definition embedded in `eval/leaderboard/problem.json`. `eval/leaderboard.py` judges it through the card runner. The timed reference is the frozen official B200 scoring baseline `T_b` in `arch_baseline.json` and the card, with a group device geomean of 0.0076307186 ms [MEASURED]. The configured device window is a single call with pre-call L2 flush and CUPTI kernel span.
- Official target is B200 SM100/SM100a, 148 SMs [MEASURED, run hardware profile]. Local SM103 on GB300 is for launch, correctness and diagnostics. For B200 throughput estimates use the published ceilings of 8 TB/s HBM and 4.5 PFLOP/s BF16 tensor throughput per GPU [ESTIMATE, vendor peaks used as ceilings]. The seed is a scalar/vector reduction with zero tensor MMA work [ESTIMATE, seed source]. [NVIDIA HGX components](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory-h100-h200-b200/latest/components.html) and [NVIDIA HGX specifications](https://www.nvidia.com/en-us/data-center/hgx/#specifications)
- Use the B200 limits for both targets [ESTIMATE, policy ceilings] of 48 KiB default and 227 KiB opt-in smem per CTA, 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, 8 CTAs per portable cluster and 512 TMEM columns per SM. Count concurrent CTA resources using compiled allocation metadata and the strictest effective limit. Use 180,000,000,000 bytes total HBM including native, PyTorch and harness allocations, with runtime headroom. Where an SM count governs grid or workspace sizing, use `FK_TARGET_SMS` clamped to the queried count, and use the queried count when the override is absent. Read `prior/HARDWARE.md` for the complete resource policy.
- Official success is full workload coverage and SOL at least 0.79982 [MEASURED, public leader 104768]. Campaign best is 0.660685 [MEASURED, 106090]. The separate configured RSI stop is 14.4781% of the device reference [ESTIMATE, ratio of the configured stop and the measured `T_b` geomean].

target_ms: 0.0011047816
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes to the caller-provided output. Hidden states and output are row-major BF16 matrices of shape `(B, H)`, and weight is a contiguous BF16 vector of length `H` shared across rows. The card fixes `H` and epsilon as listed in the Worked Example.
- For row `i`, let `m_i` be the mean over columns of the squares of `hidden_states[i, j]`. The output at `(i, j)` is `hidden_states[i, j] / sqrt(m_i + epsilon)` multiplied by `weight[j]`. The golden reference uses FP32 inputs to the arithmetic and rounds the result to BF16.

## 2. Decision DAG + phase order

| Phase | Decision | Goal | Closing row |
|---|---|---|---|
| M0 | D0.1 | Qualify the exact official seed launch and freeze its single-kernel topology. | `M0-gate` |
| M1 | D1.1 ⇐ D0.1 | Isolate large full-tile weight traffic as the first official performance trial. | `M1-gate` |
| M2 | D2.1 ⇐ D0.1 | Isolate small-grid CTA coverage as the next official performance trial. | `M2-gate` |
| M3 | D3.1 ⇐ D0.1 | Complete the seed's row-local issue-order and register live-set evidence. | `M3-gate` |
| M3 | D3.2 ⇐ D3.1 | Evaluate the proposed M0 conformance check against the compiled-seed evidence. | `M3-gate` |

Phase order is M0 → M1 → M2 → M3. Start each performance trial from the qualified seed as a separate candidate and retain the seed artifact throughout. Prepare the next independent candidate once the preceding candidate has its local gate reading. The coordinator can evaluate the candidates in parallel on B200 and record official promotion when the results arrive. Check `pending_or_in_flight_trials` and `recent_rsi_variants` in `prior/B200_CAMPAIGN.json` before handing off either trial. Use the frozen device reference from §0 and official workload comparisons from the Worked Example. This run has no usable NCU baseline, so the mechanism lines use job probe verdicts and launch metadata.

## 3. Decision details

### M0 — qualify the official seed

#### D0.1 Exact-source seed qualification [VERIFY: correctness]

- **Action:** Qualify the installed standalone seed by source hash and synchronized launches, then record the single-launch row-normalization architecture as the foundation.
- **Purpose:** Establish a runnable full-coverage control before changing the dispatch, and localize any replay failure to import, lowering, launch or synchronization.
- **Trigger condition:** Iteration entry has no current-tree PASS. Start with the previously failed cases in the Worked Example in fresh processes, using the card tensors and production entry point. Hash the submission source before launch, record runtime architecture and toolchain, and record the selected row tile, grid, warps, vector width and tail mode. Capture the first error and its stage if one occurs. Extend the synchronized smoke to the entire group. After a reproduced launch fault, use the student's sanitizer probe on the smallest reproducer. Keep the B200 failure cause open unless matching-source evidence isolates it.
- **Cost:** One targeted smoke sequence and group smoke plus the full gate. The seed topology has one direct row-tiled kernel launch per nonempty input, affine global reads, row-local FP32 reduction and weight broadcast, and a direct BF16 output store. Live data are the local row values, the reduction scalar and weight fragment. The algorithm has no cross-CTA partials, intermediate ABI, explicit shared staging, TMEM, clusters or extra global workspace. The compiler chooses register and intra-CTA reduction resources within §0. The seed settings in the Worked Example fix the M0 launch; row tile and lane mapping are trial parameters inside the frozen topology.
- **Depends on:** none.

Topology rulings are [SYNC: none] for cross-role supply, [GATHER: none] for affine input addresses and [PHASE: none] for consumer timing. Intermediate consumption-path ledger and algorithm-managed shared-buffer inventory are both empty. The installed `kernel.py` is the seed under test. The two distinct official outcomes and their source identities are in the Worked Example. Replay the failed source separately only if its exact bytes are available in the permitted inputs. Its historical local PASS and later B200 failure leave the runtime cause unresolved.

#### M0-gate — Gate

- [ ] Entry smoke certificate [VERIFY: correctness]. On the hash-matched current seed, the targeted cases launch and synchronize first, followed by the entire group at its real shapes. Record job, hash, workload and `PROBE PASS max_diff=n/a` for completed non-numerical checks.
- [ ] Full correctness [VERIFY: correctness]. Submit `M0-gate` as its own row. Require the unscoped card's full-group correctness PASS for the same source.
- [ ] Mechanism-verification line [VERIFY: correctness]. The GPU job's launch trace or launch metadata must show the single grid and correct full-versus-masked dispatch for the targeted cases, with counts matching the seed in the Worked Example [ESTIMATE, derived from hash-matched source]. A second kernel, missing launch or wrong tail path falsifies the seed-qualification mechanism even if values pass. The official coverage anchor is 14/14 timed [MEASURED, 106241].

### M1 — reduce repeated weight demand in the large full-tile regime

#### D1.1 Increase the rows sharing a CTA's weight fragment

- **Action:** Increase the row tile in the high-volume full-tile regime to amortize the weight load, keeping the seed's lane mapping and warp count for the paired comparison.
- **Purpose:** Test whether fewer CTAs requesting the same weight reduces global request pressure and B200 device time on the large case with headroom. The activation read and output write still dominate compulsory bytes [ESTIMATE].
- **Trigger condition:** M0 has a full-group PASS and the high-volume target has an official latency gap versus the board baseline in the Worked Example. Select the regime by input extent and divisibility. Check the neighboring large workload under the same candidate. Prepare a distinct candidate for official evaluation after full-group correctness.
- **Cost:** More live rows per CTA can raise register pressure or cause spills and reduce residency. Bound the trial as in the Worked Example, check zero spill and resource fit from compiled metadata, and preserve single-launch, workspace-free execution. Smaller grids and fewer logical weight requests are the predicted mechanism. The real HBM change depends on cache reuse.
- **Depends on:** ⇐ D0.1.

#### M1-gate — Gate

- [ ] Full-group card correctness and a complete device reading. Record `T_device / T_b` for the group and targeted case using the frozen board baseline, and package the distinct correct candidate for official B200 evaluation.
- [ ] Mechanism-verification line. A paired GPU launch probe must observe the target grid reduction in the Worked Example and confirm weight reuse across the enlarged row tile in the compiled path [ESTIMATE, seed launch geometry and candidate tile]. Use launch metadata for grid counts and the compiled weight-load path to check reuse. Extra weight loads that erase the expected reduction falsify the mechanism. If counters are available, compare global load requests for the target against the same-job seed.
- [ ] Official promotion criterion. Require a full timed group, lower target latency than the paired official seed control at the same window, and improved full-group SOL over that control. Report the target's result against its measured `T_b` and the group's result against the campaign best. A local probe or timing reading leaves official promotion pending.

### M2 — raise SM coverage in the small partial-wave regime

#### D2.1 Reduce rows per CTA for underfilled grids

- **Action:** Use smaller row tiles and a correspondingly smaller CTA where the seed grid underfills the target and the input contains enough rows to fill it.
- **Purpose:** Test whether distributing independent rows across more B200 SMs lowers short-call device time and improves full-group SOL.
- **Trigger condition:** M0 has a full-group PASS, and the first independent trial has its local gate reading. In the small seed tier, apply the candidate where the seed grid is below the effective SM count and the row count can supply that count. Test the seed and candidate at the target and nearby shapes. The SM count is derived as in §0.
- **Cost:** A larger grid raises scheduling overhead and repeated weight requests. Try the coarsest candidate tile in the Worked Example that reaches the target SM count, with the specified one-warp lane mappings. Confirm register and smem limits and absence of spills from compiled metadata. Use ordinary nonpersistent CTAs, no additional scratch or cluster, and the seed's valid-row handling.
- **Depends on:** ⇐ D0.1.

#### M2-gate — Gate

- [ ] Full-group card correctness and a complete device reading. Record `T_device / T_b` for the group and targeted case using the frozen board baseline, and package the separate correct candidate for official B200 evaluation.
- [ ] Mechanism-verification line. A paired GPU launch probe must observe the target grid moving from below to at least the effective B200 SM count in the Worked Example [ESTIMATE, seed and candidate launch geometry]. Verify the observed grid and CTA size. Failure to cover that count falsifies the planned dispatch change.
- [ ] Official promotion criterion. Require a full timed group, lower target latency than the paired official seed control at the same window, and improved full-group SOL over that control. Report the target's result against its measured `T_b` and the group's result against the campaign best. A local probe or timing reading leaves official promotion pending.

### M3 — certify the seed's row-local register lifetimes

#### D3.1 Row-local issue order and segmented live-set budget [VERIFY: correctness]

- **Action:** Certify the qualified seed's row-local dependency order and the non-accumulator GPR budget for each load, reduction, and writeback segment.
- **Purpose:** Complete the evidence for D0.1's resource topology. [ESTIMATE] The paired order and live-set contract is a candidate for a future priced D0.1 amendment to preserve overlap across rows and bound the working set on the seed specializations.
- **Trigger condition:** D0.1 is qualified, M2 has closed, and the compiled-seed certificate has yet to be recorded on the lineage. Use the retained seed through the card entry point, match its source hash, and identify each covered specialization by the compiled artifact. Reproduce the Worked Example witness on GB300 and cross-build for SM100.
- **Cost:** A compiled-artifact probe over the seed specializations, with per-thread non-accumulator GPR caps in the Worked Example. The conservative caps charge every live GPR in each window, including reduction accumulators when present. On excess pressure, check conversion last uses, then the lifetimes of address and mask materialization. An over-cap segment or a spill falsifies the candidate.
- **Depends on:** ⇐ D0.1.

| Segment | Row-local issue order [MEASURED, compiled-seed witness below] | Coexisting fragments |
|---|---|---|
| Load | Form input addresses and any tail predicates, then issue the row's activation load before its first square. Issue weights before their first weighted use. Later-row activation loads or remaining weights can issue while an earlier row is reducing or writing back, as shown by the specialization records below. | Packed activation and weight fragments, address and mask state, and in the overlap window the widened activations, reduction values or output fragments of rows already in flight. |
| Reduction | Widen the row's activation, form the FP32 sum of squares with a lane-local fold and shuffle reduction, and produce the inverse RMS before that row's scaling. Keep the activation fragment live through its scaling use. | Packed activation words awaiting their last unpack, widened activation and held weight fragments, FP32 partial sums and shuffle temporaries, and address or predicate state. Earlier rows can already have inverse RMS values or output fragments live. |
| Writeback | Use the row's inverse RMS and weights, round and pack the output to BF16, then store the packed fragment under the destination row predicate where applicable. Packing ends the corresponding FP32 output live range. | Inverse RMS, remaining activation and weight fragments, FP32 output values awaiting pack, packed BF16 results awaiting store, and destination address or predicate state. Later-row reduction fragments can coexist on the masked path. |

#### D3.2 Evaluate the proposed M0 issue-order and live-set check [VERIFY: correctness]

- **Action:** Evaluate an [ESTIMATE] candidate for a future priced amendment that puts D3.1's paired dependency order and segmented live-set contract in D0.1 and requires `M0-gate` to verify both before M1 begins.
- **Purpose:** Determine what the candidate would catch beyond the existing launch and correctness checks. Official B200 trial 106726 timed 11 of 14 workloads with three `RUNTIME_ERROR` results [MEASURED, campaign record]. Start with the corresponding seed cases in the Worked Example and record specialization-level evidence independently of the unresolved trial failure cause.
- **Trigger condition:** When the D3.1 probe has recorded its compiled artifacts, test the proposed predicate against that evidence and the Worked Example witness. For each covered specialization on the local GPU and the B200 cross-build, bind the launch or build record to the exact seed source hash, target, toolchain and cubin fingerprint. Report whether the current M0 checks passed and whether the proposed predicate would pass on the same evidence.
- **Cost:** Reuse the D3.1 probe artifacts. The proposed predicate requires full specialization coverage, the row-local dependency chain and the witness's specialization-specific overlap, the coexisting fragments and conversion last uses in each segment, peaks at or below each corresponding non-accumulator cap [ESTIMATE, Worked Example], and zero spills [ESTIMATE, seed resource requirement]. Charge every live GPR in an overlapping segment, including reduction words. Missing or mismatched evidence, a missing overlap or fragment relation, an over-cap segment or a spill leaves the proposed check open. Attach the static order and live-range transcription to the probe verdict with job provenance.
- **Depends on:** ⇐ D3.1.

#### M3-gate — Gate

- [ ] Record full-group card correctness and the device-window `T_device / T_b` for the gate tree under §5.
- [ ] Mechanism-verification line [VERIFY: correctness]. Record the hash-matched compiled-seed probe verdict with workload, specialization, target, toolchain and cubin fingerprint. PASS requires coverage of the Worked Example specializations, the row-local dependency and conversion last uses, and all segment peaks within their corresponding caps with zero spills. Attach the static order and live-range transcription as probe evidence.

#### Gate rulings

- `PASS` records one line with the mechanism, measured value and `[MEASURED, job N]` provenance. Correctness and structural completion are binary. A mechanism miss keeps the gate open for attribution even with an end-to-end pass.
- `DEFERRED` requires a measured reference that meets the line in the same resource envelope, measured local nonresponse with an explanation, and a named later gate whose lever can falsify the explanation. The last structural gate must resolve every deferral as PASS or INFEASIBLE.
- `INFEASIBLE` requires metric-by-metric comparison and the §6 reachability ruling. `N/A (workload-structural)` removes a line whose structural inapplicability first appears at runtime.

## 4. Known dead ends

- Current iteration zero stopped before GPU evaluation because the decision graph was missing. There is no measured local dead-end decision in this run. [Run log](../../run.log)
- The exact trial identified as 106726 timed 11/14 on B200 [MEASURED, campaign feedback] and therefore cannot serve as the qualified seed. Do not repeat its lookup plus explicit `num_stages=3` combination [MEASURED, historical source observation] as a performance trial. The per-workload launch errors contain no causal detail. [Campaign record](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- Use `bash gpu_entry.sh correctness` for the unscoped correctness check and the standard `all` task for timing. Use the frozen per-workload judge and tolerances embedded in `eval/leaderboard/problem.json` and applied by `eval/leaderboard.py`. Every case must pass and time, including tails, with the frozen destination-passing signature and card inputs. `FK_LB_WORKLOAD_SCOPE` is for targeted diagnostics only.
- Record the locked-card, single-call, L2-flushed CUPTI device geomean over the full group and each workload's device time against its frozen `T_b`. Official B200 SOL with full coverage governs candidate selection and promotion. Use local B300 readings for correctness, resource fit and mechanism evidence. Preserve the strongest confirmed official artifact while trials run.

## 6. Rules

- Use free delivery granularity within a phase. Substeps have no performance gate. Each closing gate is its own row. Measure each eligible commit once and record source and window. Build-phase NEUTRAL rows use compile and GPU probe self-checks. Follow the driver's watermark ratchet and treat differences near measurement noise as noise. For a bundle, join decision IDs with `+`, record shared budgets and knobs, and attribute a revert to the combination. A retry after a bundle revert isolates members unless the retry precondition has changed.
- Smoke all real launches before the gate. Mount any high-risk runtime mechanism individually and smoke the whole machine after each mount. If the same multi-decision bundle FAILs twice in a row [ESTIMATE, policy trigger], unbundle and temporarily use a conservative form for its high-risk mechanisms if needed. Use the driver's `[PLACEHOLDER: ...]` and `[RESTORED: ...]` ledger tags and clear the ledger before closure. Keep the M0 signature and resource topology frozen after PASS.
- Label measured readings with their job, source or official submission, and analytical values or proposed bounds with `[ESTIMATE]`. Keep stage and instruction changes out of an unrelated trial. Use measured local metadata to check the B200 ceilings and inspect the exported SM100 path before handing off a candidate.
- Read the current workspace's `kernel.py`, card, milestone, `prior/` records, local DSL package sources and the hardware KB. Use supplied prior code only as its license permits. Reading the oracle, listed reference source locations, off-workspace equivalents, or other branches is forbidden. Public technical material may guide decisions in the student's own words. Copied online code, prohibited source access, kernel bodies in the milestone and changes to the frozen harness void the affected delivery.
- A proof of INFEASIBLE compares each failed metric with the reference under an equivalent resource envelope and explains the limiting resource. Meta may stop through diagnosis `cause_class: INFEASIBLE` only with reachability BLOCKED and an optimistic floor above 1.20 × target [ESTIMATE, policy threshold].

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

- Frozen card values [MEASURED, card record] are `H = 128` and epsilon `1e-6`. The rows and `T_b` values below come from the frozen card [MEASURED]. `CTAs` and tail mode are derived from the seed tile [ESTIMATE].

| Workload | Rows | Seed CTAs | Seed tail mode | Board `T_b` (ms) |
|---|---:|---:|---|---:|
| wl0 | 192 | 48 | full | 0.003712 |
| wl1 | 24 | 6 | full | 0.003712 |
| wl2 | 32 | 8 | full | 0.003712 |
| wl3 | 4 | 1 | full | 0.003680 |
| wl4 | 1,088 | 136 | full | 0.0041285 |
| wl5 | 136 | 34 | full | 0.0038395 |
| wl6 | 2,528 | 316 | full | 0.0061275 |
| wl7 | 316 | 79 | full | 0.003648 |
| wl8 | 520,128 | 32,508 | full | 0.0956965 |
| wl9 | 65,016 | 2,032 | masked | 0.024864 |
| wl10 | 396,256 | 24,766 | full | 0.032736 |
| wl11 | 49,532 | 1,548 | masked | 0.024064 |
| wl12 | 2,048 | 256 | full | 0.0049765 |
| wl13 | 256 | 64 | full | 0.003648 |

- Seed tier values [MEASURED, source inspection] are listed in first-match order. Zero rows return without a launch. Tile, warp and vector values are in rows, warps and contiguous elements per lane respectively.

| Maximum rows in tier | Tile rows | Warps | Vector width |
|---:|---:|---:|---:|
| 512 | 4 | 2 | 16 |
| 4,096 | 8 | 4 | 16 |
| 131,072 | 32 | 2 | 8 |
| Above 131,072 | 16 | 4 | 8 |

- [MEASURED] Seed 106241 scored 0.64291 SOL with 14/14 timed. The installed `kernel.py` and `prior/submission.py` both hash to `97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3`. M0 launch priority is `wl10` (`a11c12ed-feb2-4b09-a091-5964a86b6b17`), `wl11` (`d5201e02-7338-405c-9c4d-ff95a03a00cc`) and `wl13` (`d48fe9d2-1e43-418c-835c-0948ee76535b`). Trial 106726, hash `d339145687a6e2b2239a614a04faceae3c18a6ada9ca08aedec81d44ac3ee772`, reported `RUNTIME_ERROR` with empty detail on all three. On that trial `wl8`, `wl9` and `wl0` timed and serve as same-tier diagnostic controls. The hash-matched trial had previously passed 14/14 on local B300 in decision D0.1 at `6613e4c` [MEASURED, historical diagnosis]. [Campaign record](prior/B200_CAMPAIGN.json)
- [MEASURED] For M1, campaign-best submission 106090 recorded `wl10` at 0.033087 ms and 0.485383 SOL against 0.032736 ms `T_b` and a 0.0269 ms board `T_SOL`. On `wl8` it recorded 0.041990 ms and 0.897906 SOL. [B200 baseline record](prior/baseline-b200.json)
- [ESTIMATE] M1 pairs the upper-tier seed `(16 rows, 4 warps, vector 8)` with `(32 rows, 4 warps, vector 8)` when the larger tile is full. `wl10` moves from 24,766 to 12,383 CTAs. A byte model counting one logical weight vector per CTA moves from 6,340,096 to 3,170,048 bytes of weight demand, beside 202,883,072 compulsory activation and output bytes. The latter is about 0.02536 ms at peak B200 HBM bandwidth. The model estimates requested payload and leaves actual DRAM traffic to measurement. Check `wl8` and the full group before handoff. The new tile has 128 threads per CTA and must fit at least two concurrent CTAs within B200 allocation limits, with zero spills and no extra global scratch or TMEM.
- [MEASURED] For M2, submission 106090 recorded `wl13` at 0.002624 ms and 0.593567 SOL against 0.003648 ms `T_b` and a 0.0004 ms board `T_SOL`. [B200 baseline record](prior/baseline-b200.json)
- [ESTIMATE] M2 considers `(2 rows, 1 warp, vector 8)` and `(1 row, 1 warp, vector 4)`. On `wl13`, the seed's 64 CTAs and the 2-row tile's 128 CTAs fall below 148 SMs. The 1-row candidate yields 256 CTAs with 32 threads each and can expose work to all 148 SMs. Logical weight demand can increase from 16 KiB to 64 KiB. Check `wl0` and `wl7` as nearby coverage cases and `wl3` as a few-row control. Require zero spills, no extra global scratch or TMEM, and B200-safe compiled resources before full-group correctness.

#### Compiled-seed witness for D3.1

- [MEASURED, local seed capture 2026-11-27 UTC] The hash-matched seed launched and synchronized on all 14 card workloads on GB300 with Triton 3.6.0. They resolved to the four cubins represented below. The same specializations cross-compiled offline to SM100a. Every captured GB300 launch reported zero spills. `cuobjdump` reported zero stack, local and shared bytes for each SM100a cubin. Historical smoke job 1795818085 independently recorded the GB300 launch metadata in the prior snapshot.
- [MEASURED, CUDA 13.1.115 disassembler on the cubins below] The three peak columns use inclusive instruction windows from entry to last global load, first activation square to last reciprocal square root, and first reciprocal square root to last global store. Take the maximum `nvdisasm --print-life-ranges` GPR count in each window, in 32-bit words per thread, with uniform and predicate registers tallied separately by the tool. Overlapping windows charge concurrently live fragments to each applicable segment. The proposed non-accumulator caps [ESTIMATE] are the componentwise maxima of the two measured triples, with all reduction words still charged.

| Workload witness | SM103a / SM100a cubin SHA-256 prefixes [MEASURED] | SM103a live GPR peaks, load / reduction / writeback [MEASURED] | SM100a live GPR peaks, load / reduction / writeback [MEASURED] | Non-accumulator caps, load / reduction / writeback [ESTIMATE] |
|---|---|---|---|---|
| `wl13` | `b10d0f95a125` / `0a563c8f0a7f` | 31 / 30 / 31 | 31 / 30 / 31 | 31 / 30 / 31 |
| `wl4` | `27ed233be5b7` / `212ad1dcb5eb` | 31 / 30 / 31 | 31 / 30 / 31 | 31 / 30 / 31 |
| `wl11` | `76d488433eba` / `7e35219439ad` | 63 / 70 / 70 | 63 / 70 / 70 | 63 / 70 / 70 |
| `wl10` | `a7c3e5a5e655` / `5351bf465454` | 19 / 28 / 27 | 19 / 27 / 26 | 19 / 28 / 27 |

- [MEASURED, same cubins] In the full vector-16 paths the final weight load issues during output scaling. In the full vector-8 path all global loads issue before the first square. In the masked path the weight load and initial predicated activation loads issue before the first square, later activation loads extend into reduction and writeback, and the first store precedes later rows' reciprocal square roots. Across these schedules, the BF16 pack feeds the store and ends the corresponding FP32 result's live range. The common contract is the per-row dependency chain with specialization-specific overlap.
