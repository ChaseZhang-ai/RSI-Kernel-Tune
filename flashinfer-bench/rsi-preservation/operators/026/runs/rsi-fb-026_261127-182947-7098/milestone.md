# RMSNorm milestone

## 0. Problem statement and target

- Compute row-wise RMS normalization with a shared per-column weight vector over the fixed workload group in Worked Example. Use the eager PyTorch definition in `eval/leaderboard/problem.json` as the numerical reference. Use the existing locked `gpu_entry.sh all` runner for the full card and `gpu_entry.sh ncu` for scoped architecture traces.
- Target NVIDIA B200, CC 10.0, SM100, with 148 SMs [MEASURED, repository B200 profile] and nominal 8 TB/s HBM bandwidth [ESTIMATE, repository B200 profile]. The development GPU is GB300. Use its traces to verify the mechanism and the official B200 results to evaluate performance.
- Maximize official FlashInfer-track SOL over the complete workload group. The board's B200 scoring baseline \(T_b\) is 0.02049079642723441 ms [MEASURED, `arch_baseline.json`], the full-group geomean on the `cupti_kernel_span` device window. The configured stop threshold in `student/governor_ledger.jsonl` is approximately 9.07% of that reference time [ESTIMATE, ratio of the two readings].

target_ms: 0.001858118
target_window: device

## 1. Problem contract (Math Spec)

- The destination-passing entry is `run(hidden_states, weight, output)`. For batch \(B\) and width \(H\), `hidden_states[B,H]` and preallocated `output[B,H]` are packed row-major BF16, and `weight[H]` is contiguous BF16. Inputs are read-only.
- The mean square is \(m_b=\frac{1}{H}\sum_{j=0}^{H-1}X_{bj}^2\). The destination value is \(Y_{bj}=\operatorname{BF16}\!\left((X_{bj}/\sqrt{m_b+\epsilon})\,W_j\right)\). The mean includes every column, and the weight vector broadcasts over rows. The eager reference evaluates the mean square, inverse RMS and products in FP32 before the BF16 conversion. The card's fixed width and epsilon are in Worked Example.

## 2. Decision DAG + phase order

- M0 consists of D0.1, then whole-machine smoke and the separate M0-gate. Freeze the entry signature and resource topology at closure.
- The architecture reference is the staged Triton implementation in `prior/submission.py`, matched by source hash to official B200 submission 106239 [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/SOURCES.json`]. Use its workload-matched locked GB300 launch and resource signature and SM100 compiler readings in Worked Example. \(T_b\) supplies timing. The eager definition supplies numerical truth and the unfused launch-count comparison.

## 3. Decision details

### M0 — fused normalization topology

#### D0.1 Establish fused CTA ownership and row reduction

- **Action** — Fuse the full-row FP32 statistic and weighted BF16 writeback into one launch per call. Dispatch by batch regime with the ownership and geometry in Worked Example.
- **Purpose** — Eliminate inter-kernel normalization state. Replicate row work only in the small regime to expose more CTA parallelism, and amortize weight loads across independently reduced rows when the large-regime CTA packs multiple rows.
- **Trigger condition** — Initial M0 distillation. Certify the existing eligible implementation across every dispatch specialization before closing the gate.
- **Cost** — With \(P\) output owners per small row, each computes the full statistic and total logical activation work scales by \(P\) [ESTIMATE, ownership model]. Padding spends inactive lanes in the whole-row regime. Retaining activations across the segmented reduction costs GPRs. Packing rows adds independent FP32 partials and scratch faces while sharing the weight and the reduction barriers.
- **Depends on** — None.

**Algorithm contract**

| Regime | CTA ownership and data flow |
| --- | --- |
| Replicated | Each CTA reads the full row in a cyclic traversal based on its destination slice. It writes only the disjoint owned slice and holds only the owned activations for the epilogue. |
| Whole row | Each CTA reads a masked, padded input row, computes its statistic and writes the same row. |
| Segmented | Each CTA owns a group of rows and reduces over each row's contiguous column segments. Keep the activation segments CTA-local across the reduction. Each row has its own partials and scale. If rows are packed, reuse each segment's weight across them and mask the final incomplete row group and column segment. |

**Resource topology and consumption paths**

| Intermediate | Ownership and lifetime | Write atom | Read atom |
| --- | --- | --- | --- |
| FP32 warp partials and reduced row sums [SOURCE: smem] | Compiler-managed CTA scratch. Participating warps publish partials, the reduction warp folds them and publishes each sum, and the epilogue warps read that sum. Scratch is live only across the CTA collective. Packed rows have separate scratch faces. | Scalar 32-bit shared store | Scalar 32-bit shared load |

The scratch atoms come from local SM100 cubin inspection [MEASURED, Worked Example]. Activation fragments and the inverse RMS stay in CTA registers when feeding the epilogue. Inter-CTA exchange, global intermediate storage, persistent workspaces and tensor memory are absent. MMA operand-source and MMA overlap checks are N/A for this reduction.

**Issue order and live-set contract** [MEASURED, scoped SM100 cubin inspection in Worked Example]

- **Replicated.** Issue the activation and owned-slice weight loads before the cross-warp handoff. The reduction segment can hold square partials, the retained owned activation and the early weight. At the epilogue, the reduction-only activation is dead. The owned activation, weight and inverse RMS feed the FP32 product and output conversion.
- **Whole row.** Reduce the masked activation tile and form the inverse RMS before weight issue. The activation, FP32 partials and validity/address state coexist during reduction. The epilogue consumes the retained activation, scale and weight through conversion and store.
- **Segmented.** Issue the activation segments before cross-warp reduction. The retained activation segments coexist with each row's FP32 partials. The first weight load can issue during the reduction-to-inverse-RMS transition. Later weights and stores proceed by segment. Charge retained activation, scale and the current weight/product/packed output to the live-set budget.
- The BF16 conversion ends the FP32 output-product live range. Use the conservative per-segment working-set ceilings in Worked Example. On spill or budget overrun, first shorten mask and address lifetimes, then shorten conversion and product lifetimes or remove duplicate activation representations. A remaining spill falsifies the current budget/realization for that regime. Report the affected segment and attribute the miss before closing the gate.

[SYNC: none] [GATHER: none] [PHASE: none]. The intra-CTA collective uses a shared reduction and CTA barriers. Operand addresses are affine within each segment or wrapped row interval. The operator has no streaming cross-role handoff or phased consumer warpgroups.

[VERIFY: ncu-direct] Verify launch and user shared-memory footprint by workload using scoped NCU or CUDA activity with matching compiled metadata. Record the scratch atoms, issue order and live ranges as report evidence. [VERIFY: correctness] Verify full-row statistics, disjoint writes and tail handling using the card verdict.

### M0-gate

- **Entry smoke certificate.** On the candidate lineage, warm and complete a real launch for every card workload. Record each workload and specialization, then report the probe verdict. Submit the gate after the whole-machine smoke passes.
- **Correctness** [VERIFY: correctness]. The unscoped card must pass the existing SOL reference, tolerance and integrity checks for every workload. Record the device timing and its basis with the verdict.
- **Architecture conformance** [VERIFY: ncu-direct]. Check launch grid and block by workload against D0.1's ownership formulas and the corresponding measured or derived geometry in Worked Example. Check the shipped SM100 specializations and effective B200 resource bounds. Use the regime's GPR ceiling and user shared-scratch budget as upper bounds. Unexpected extra grid work, a wrong row mapping, or overflow of the scratch allowance falsifies that topology or its realization.
- **Mechanism-verification line** [VERIFY: ncu-direct]. For each workload, record the same-window warmed kernel launch count per call. Require the architecture seed's single fused launch, eight launches fewer than the paired eager reference [MEASURED, job 1795797937]. Any extra launch falsifies fusion. Match the seed's zero spill load/store sectors across scoped NCU readings [MEASURED, Worked Example]. If NCU is unavailable for a workload, use zero compiled spills and zero local allocation from the matching resource report. A positive spill reading falsifies the intended register-resident activation path. An end-to-end performance pass cannot close an unmatched mechanism line.
- **Gate ruling.** Record each PASS on one line with the job and observed value. Remove a structurally inapplicable line as N/A with its reason. DEFERRED requires a reference measurement within the same resource envelope, measured exhaustion of local levers plus a mechanism explanation, and a named receiving milestone. All deferred lines require a final ruling by the last structural gate. With M0 as the sole phase, any unresolved applicable line remains open for attribution or the INFEASIBLE ruling in §6. M0 has no absolute latency acceptance line.

## 4. Known dead ends

No dead-end finding is required for this initial topology contract.

## 5. Global correctness / performance gate

- Use the card's per-output criterion \(|d| \le \mathrm{atol}+\mathrm{rtol}|Y_{\mathrm{ref}}|\) and its matched-element minimum, plus its shape, dtype, numerical sanity and integrity checks. See Worked Example for the active tolerance values.
- Record the full-group device geomean on the card's `cupti_kernel_span` basis. Keep scoped NCU and smoke reads attached to their workloads. Official B200 evaluation determines SOL and confirms the graded throughput.
- Apply `prior/HARDWARE.md` to all candidates and local tuning. Include actual compiled allocation granularity when accounting for simultaneous CTAs. [ESTIMATE, B200 specification ceilings] Respect 48 KiB default/static or 227 KiB opt-in shared memory per CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps and 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM. The portable cluster limit is 8 CTAs. Total device allocations, including native and harness allocations, must stay within 180,000,000,000 bytes with runtime headroom. M0 grids enumerate row/slice work. For any SM-sized scheduling, split count, or workspace sizing, clamp the queried SM count by `FK_TARGET_SMS` when present. Build for the local architecture and cross-check the exported SM100 path.

## 6. Rules

- Record build self-checks for delivered substeps. Submit the M0-gate in its own row with the whole-machine evidence. Freeze the signature and topology on closure. Measure each delivered commit once under the driver rules and label its evidence. Reuse eligible same-tree readings and apply the performance ratchet above noise. A multi-decision bundle records the joined IDs and the shared budgets and knobs. Judge and record a failed bundle under its composite ID, normally unbundle for retry, and require a changed precondition to retry the whole bundle.
- Smoke high-risk launch mechanisms individually as they are mounted. Unbundle any multi-decision bundle that fails whole-machine twice in a row [ESTIMATE, policy retry threshold].
- Use `[MEASURED]` with a job or archive for an observation and `[ESTIMATE]` with a source or derivation for a hypothesis, limit or derived parameter.
- Use the current workspace implementation, its authorized `prior/` artifacts, the read-only card and harness, and the supplied KB and permitted installed DSL sources. Retain the prior's attribution and respect its license. Reject changes that import external target implementations or oracle bodies, put online code in the milestone, probes or KB, or change the official evaluation and integrity checks.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. If the reference satisfies the line within the same resources, keep the line open for diagnosis. The driver stops only on a meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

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

- [ESTIMATE, exact card constants] \(H=7168\), \(\epsilon=10^{-6}\), BF16 input/weight/destination, \(\mathrm{atol}=\mathrm{rtol}=0.01\) and minimum matched ratio \(0.99\), from `eval/leaderboard/problem.json` and `eval/leaderboard.py`.
- [ESTIMATE, values transcribed from the staged B200 seed] For \(B\le64\), use the replicated grid \((B,P,1)\), with \(P=14\) at \(B=1\), \(P=7\) for \(1<B\le7\), \(P=4\) for \(7<B\le32\), and \(P=2\) otherwise in the replicated regime. Each CTA owns \(H/P\) columns and uses an 8192-position tile and 16 warps. For \(64<B<1024\), the whole-row grid is \((B,1,1)\) with tile 8192 and 8 warps. For \(B\ge1024\), the seed uses 1 row per CTA, 7 segments of 1024 columns and 4 warps.
- [ESTIMATE, parameters from the already-green lineage `27dbfd5`] That lineage keeps the replicated and whole-row shapes and uses 2 rows per CTA, 2048-column segments and 8 warps in the segmented regime. Its segmented grid is \((\lceil B/2\rceil,1,1)\), with masked last row and column tiles. Certify this already-delivered realization in place using the same ownership and mechanism checks. Both segmented geometries derive their grid from actual row count.

**Workload and reference footprint.** The card fixes workload axes and board \(T_b\) readings [MEASURED, `eval/leaderboard/problem.json` for timings]. The source-hash-matched seed had 1 launch per call versus 9 eager launches, and zero compiled spills on every row in the table [MEASURED, locked GB300 job 1795797937, prior round `rsi-fb-026_261127-163052-cd61`]. Its full-card numerical verdict passed [MEASURED, GB300 job 1795797990, same prior round]. The table records the seed footprint from that paired launch probe, and the last column is derived from the green lineage's dispatch.

| Workload | Batch | B200 \(T_b\) (ms) | Seed grid | Seed threads/CTA | Seed registers/thread | Seed user shared bytes/CTA | First-green grid if different [ESTIMATE] |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| wl0 | 7 | 0.01312 | (7, 7, 1) | 512 | 28 | 64 | |
| wl1 | 1 | 0.013856 | (1, 14, 1) | 512 | 28 | 64 | |
| wl2 | 32 | 0.0119355 | (32, 4, 1) | 512 | 28 | 64 | |
| wl3 | 18 | 0.011872 | (18, 4, 1) | 512 | 28 | 64 | |
| wl4 | 539 | 0.01312 | (539, 1, 1) | 256 | 52 | 32 | |
| wl5 | 14521 | 0.095616 | (14521, 1, 1) | 128 | 72 | 16 | (7261, 1, 1) |
| wl6 | 11949 | 0.081008 | (11949, 1, 1) | 128 | 72 | 16 | (5975, 1, 1) |
| wl7 | 64 | 0.0118725 | (64, 2, 1) | 512 | 28 | 64 | |

- [MEASURED, locked GB300 NCU profiles, 2026-11-27 19:10 UTC, `/tmp/rsi-m0-profile.oZqROT/wl*.csv`] The staged seed matched the table's grid, block and register readings in all eight workload scopes. Every scope measured zero static user shared bytes, the dynamic bytes shown in the table, and zero local load and store sectors.

**Live-set readings and budgets.** [MEASURED, local offline Triton 3.6.0 SM100 and SM103 compilation of the staged seed and first-green source] Cubin inspection shows scalar shared stores and loads for the row-statistic exchange. The reduction-window peak runs through the final scratch load and the epilogue peak runs through the last output store. Live GPR counts conservatively include the accumulator and bound the non-accumulator subset. The SM100 cubins for all listed specializations had zero stack and local allocation. The ceilings below include headroom for compiler allocation and bound the non-accumulator working set in each segment.

| Regime | Reduction peak [MEASURED] | Epilogue peak [MEASURED] | Allocated registers/thread [MEASURED] | GPR ceiling [ESTIMATE] | User shared scratch cap in bytes/CTA [ESTIMATE] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replicated, all slice widths | 23 | 22 | 28 | 32 | 64 |
| Whole row | 43 | 48 | 52 | 56 | 32 |
| Segmented seed | 66 | 68 | 72 | 80 | 16 |
| Segmented first-green pair | 77 | 78 | 80 | 88 | 64 |

- [ESTIMATE, B200 resource arithmetic] The scratch caps allow one FP32 word per warp per row, reused for publication of the row sum. The GPR ceilings budget 16,384, 14,336, 10,240 and 22,528 registers/CTA in table order. Combined with the warp limit, these give upper bounds of 4, 4, 6 and 2 CTAs per SM at the ceilings, before any stricter allocation or residency limit. The first-green pair uses 256 threads/CTA and its compiled 80 registers/thread give a register-limited upper bound of 3 CTAs per SM.
- [MEASURED, local first-green jobs 1795804776 and 1795806292] The first-green lineage passed the full card. Its NCU sample covers wl0 and reports a 512-thread block, a \((7,7,1)\) grid, 64 user shared bytes/CTA and zero spill sectors. Use the workload-matched seed trace for the baseline and obtain a separate candidate-lineage certificate when closing M0.
- [MEASURED, `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`] Official B200 submission 106239 timed the complete group with SOL 0.778375. The campaign best is 0.788612 and the public leader is 0.937995. The first-green paired-row realization still needs official B200 evaluation.
