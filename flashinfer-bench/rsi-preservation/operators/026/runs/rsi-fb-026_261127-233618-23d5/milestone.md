# RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Fused row-wise RMS normalization with a shared column-weight vector and a preallocated output. Worked Example defines the frozen FlashInfer workload group.
- **References** — The staged Triton seed in `prior/submission.py` is the launch and reduction reference. Its hash matches full-coverage SM100 submission 106239 [MEASURED, `prior/SOURCES.json` and `prior/baseline-b200.json`]. The frozen definition in `eval/leaderboard/problem.json` is the numerical reference. The official B200 scoring baseline `T_b` is 0.02049079642723441 ms [MEASURED, `arch_baseline.json`, full-group `cupti_kernel_span` geomean].
- **Hardware** — [ESTIMATE, target specification in `prior/HARDWARE.md`] B200 SM100/SM100a, 148 SMs. GB300 SM103 is the development target for correctness and profiling. Official full-coverage B200 SOL governs promotion.
- **Target** — Preserve the configured device stop threshold [ESTIMATE, `student/governor_ledger.jsonl` policy record]. Use the same timed window for comparisons with `T_b`.

target_ms: 0.001858118
target_window: device

## 1. Problem contract (Math Spec)

- The destination-passing interface is `run(hidden_states, weight, output)`. The input and output are contiguous BF16 matrices of shape `(B, H)`. The weight is a contiguous BF16 vector of length `H`. Preserve the inputs and overwrite every valid output element.
- For each row, average its squared activations over the valid columns. Add the card epsilon and take the reciprocal square root. Multiply the original activation by that scale and its column weight. Use FP32 for statistics and products, then round once to BF16 on output. Worked Example gives the card constants.

## 2. Decision DAG + phase order

- **M0** — D0.1 → whole-machine smoke → separate M0-gate. Freeze the signature and resource topology at closure. The matched proof starts on the official runtime-error workload and the smoke and numerical gates cover the full group.

## 3. Decision details

### M0 — Fused row-local reduction

#### D0.1 Establish the launch and reduction contract

- **Action** — Deliver a single fused CTA-local FP32 row reduction per invocation, with complete-row statistics replicated by disjoint slice owners on the small-batch path and an entire row owned by each CTA on the other paths.
- **Purpose** — Expose CTA parallelism when the batch underfills the machine. Verify launch completion, row coverage and reduction topology separately so a runtime failure is localized before tuning.
- **Trigger condition** — Before M0 closure, replay the first case in Worked Example against the exact full-coverage seed, failed export and delivered candidate with the same card inputs, strides, alignment and launch environment. Synchronize each real entry-point launch and record PASS or the first failing stage among specialization selection, lowering, launch and synchronization. Compare grid and block, scratch and spills, then test column ownership and the complete-row FP32 statistic. If launch and static reduction fingerprints match but the official failure persists, compare grader diagnostics with that replay to localize the difference before assigning a cause.
- **Cost** — [ESTIMATE, logical ownership] Each slice owner rereads the full activation row. Shared scratch holds warp partials and the published sum. The same CTA keeps the owned activation fragment through the fold. Worked Example records the resulting launch and resource budget.
- **Depends on** — None.

| Contract item | Decision |
| --- | --- |
| Ownership | Replicated CTAs independently cover every valid input column for the statistic and write only their own disjoint slice. Padding contributes zero to the sum and is excluded from weight reads and stores. Whole-row CTAs own their row for both the fold and writeback. |
| Intermediate consumption and buffer inventory | MMA-to-MMA intermediates are absent. The compiler-managed CTA reduction buffer [SOURCE: smem] holds warp partials, then the broadcast sum, with scalar shared stores and loads [MEASURED, offline seed SM100 cubin and PTX inspection in Worked Example]. Its lifetime runs from the first partial publication through the last sum read. Inputs, weight fragments and row scale stay in registers across their consumers. Use zero inter-CTA scratch and zero TMEM [MEASURED, same inspection]. |
| Issue order and live set | The warp FP32 folds precede the cross-warp merge and row-sum publication. Participating warps wait for the current CTA's partials and then its published sum [MEASURED, same inspection]. There is no staged prewarm. The replicated fold holds square partials, the owned activation slice and early slice weights. Reduction-only activation values expire at the fold. The epilogue holds the scale, owned values, weights and transient products. Each output conversion ends its FP32 product live range. If spills appear, shorten index, mask and converted-value lifetimes before revisiting the resource hypothesis. |
| Handoff and addressing | [SYNC: none] The CTA collective is a row-statistic exchange among peer warps. [GATHER: none] Loads use row and column coordinates. [PHASE: none] There is no producer/consumer warpgroup pipeline. |

#### M0 Gate

- [ ] **Entry smoke certificate** [VERIFY: correctness] — On the delivered tree, launch the real entry point and synchronize successfully at each official workload. Record the chosen specialization for each case before submitting the separate `M0-gate` row.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the first worked example's reference grid/block dimensions and dynamic shared scratch on the replicated path. Check compiled resource usage and actual launch allocation headroom against the B200 bounds for every selected specialization. A different launch footprint or an over-budget specialization keeps the gate open.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — For one warmed invocation of the first worked example, observe one compute launch and zero local-memory load/store sectors, matching the seed [MEASURED, GB300 job 1795797937 and the scoped seed NCU profile in Worked Example]. If NCU is unavailable, use a scoped launch trace and the matching compiler's spill/local-allocation metadata. An extra compute launch or a spill falsifies the fused register-resident path even if timing is favorable. Keep the SM100 reduction instruction trace as report evidence.
- [ ] **Reduction and full-group correctness** [VERIFY: correctness] — Use a separate probe on the first worked example with nonzero activations in each owned slice, unit weights and a perturbation in a different slice. Require the changed row scale to reach the unperturbed outputs of every other slice. Compare against the frozen definition and check complete output writes, including the last slice. Pass the unmodified card for every workload, with its integrity checks. Certification of the original failure case on B200 requires an official result for the exact delivered export.
- **Ruling** — Record PASS in one line with the measured job and value. DEFERRED requires measured reachability in the same resource envelope, measured unresponsiveness of this gate's levers with a mechanism explanation, and a named receiving gate with a falsification check. Correctness and topology conformance are mandatory. Remove a structurally inapplicable line as N/A with its reason. Give applicable lines a final PASS or INFEASIBLE ruling at the last structural gate. Record device timing without an absolute M0 latency threshold.

## 4. Known dead ends

- The failed export reproduced the seed's static SM100 reduction fingerprint and passed the matched GB300 replay [MEASURED, Worked Example]. A B200 replay or grader detail is needed to localize the official error.

## 5. Global correctness / performance gate

- Use the frozen SOL card's output shape, dtype, integrity, per-element error and required matched-ratio checks. Keep the full workload group and its device geomean on `cupti_kernel_span`. Use official B200 results over the complete group for candidate ranking and promotion.
- [ESTIMATE, B200 capacity limits from the run hardware policy] Allow 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM with simultaneous allocations. Apply the strictest residency bound from 65,536 registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Include allocation granularity, compiler overhead, padding and scratch. Respect 512 TMEM columns per SM, the portable 8-CTA cluster limit and the 180,000,000,000-byte HBM budget including harness and native allocations. Use the smaller of queried SM count and `FK_TARGET_SMS` when set for SM-dependent sizing. Compile locally for SM103 and cross-check the exported source for SM100.

## 6. Rules

- Use compile and local probe checks during build. Smoke each high-risk runtime mechanism as it is mounted. If the same multi-decision bundle fails twice, unbundle before retrying. Submit each gate as its own row and freeze the signature and topology at M0 closure.
- Use free delivery granularity within the DAG and measure each delivered commit according to the driver rules. After first green, reuse eligible same-tree gate readings and apply the performance ratchet outside noise. A bundle records its joined decision IDs, shared budgets and knobs and a single reading and verdict.
- Mark measured observations with `[MEASURED]` and a job or evidence source. Mark derived bounds and hypotheses with `[ESTIMATE]` and their basis.
- Allowed reads include the workspace, staged prior and provenance, frozen card, authorized run records, KB and public technical documentation. Preserve license and attribution. Reject oracle implementation bodies, online code copied into milestones, KB or probes, and changes to the official integrity or timing protocol.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. Stop through a meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, driver policy threshold].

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

- [MEASURED, official feedback and `prior/baseline-b200.json`] First replay `wl0`, UUID `98773f58-2d55-497d-a79d-df0bca20e369`. Submission 107657 returned `RUNTIME_ERROR` here and timed 7/8 with reported SOL 0.685127. Seed 106239 timed 8/8 with SOL 0.778375. Official collection child 106095 gives the campaign best 0.788612. The public leader is 0.937995. The current export, 107754, is pending in the supplied feedback. Full B200 coverage and the comparison with the campaign best require its official result.
- [ESTIMATE, exact card parameters in `eval/leaderboard/problem.json`] `B = 7`, `H = 7168`, epsilon `1e-6`, BF16 strides `(7168, 1)` for both matrices and `(1,)` for weight. Use native allocations and record observed pointer alignment. SOL-card defaults are `atol = rtol = 0.01` and matched ratio ≥ 0.99 [ESTIMATE, configured in `eval/leaderboard.py`].
- [MEASURED, seed job 1795797937 in run `rsi-fb-026_261127-163052-cd61`, its scoped NCU archive `/tmp/rsi-m0-profile.oZqROT/wl0.csv`, and current GB300 job 1795823818] The seed and candidate launch grid is `(7, 7, 1)` and block is `(512, 1, 1)`. Scoped launches showed 64 B of dynamic scratch, 0 B static shared and zero local load/store sectors. The candidate passed all 8 card workloads locally [MEASURED, job 1795822842]. These runs establish local launch and correctness evidence.
- [MEASURED, matched GB300 replay during patch authoring, 2026-11-28 UTC] The same native card inputs and destination had zero pointer residues modulo 256 B for all three exports. Each real entry-point launch completed after synchronization and passed the card tolerance check. Each export also matched the definition bit for bit with one slice perturbed at a time, across all seven slices, with the destination filled with NaNs before every launch.
- [MEASURED, offline Triton 3.6.0 SM100 compilation and `nvdisasm`/`cuobjdump` inspection] The staged seed, SHA-matched export of 107657 (commit `91c1379`) and pending 107754 (commit `9769c8d`) each use 16 warps, 64 B of user dynamic scratch and zero stack/local allocation for `wl0`. The inspected builds use warp shuffles and two scalar 32-bit shared publish/read pairs, each ordered by a CTA barrier. Both sequence and peak GPR live sets match in the three builds (23 through the fold, 20 from reciprocal square root through writeback). This inspection proves target compilation and fingerprint parity. The cause of the official runtime error remains open.
- [ESTIMATE, source specialization parameters] The replicated row extent is 8192 with seven 1024-column output slices and 16 warps for `wl0`. The other replicated workloads use 14, 4, 4 and 2 slices for `wl1`, `wl2`, `wl3` and `wl7`, respectively. The delivered whole-row route uses extent 8192 and eight warps on `wl4`, `wl5` and `wl6`. The current stage settings are three for replicated and middle and one for large. They are starting values.
- [ESTIMATE, B200 resource arithmetic] Use planning bounds of 32 32-bit registers per thread on the replicated route and 56 on the delivered whole-row route, allowing headroom over the measured live peaks. Warp and register ceilings permit up to four CTAs per SM for either route before the stricter allocator and runtime limits. The inspected whole-row builds use 32 B dynamic scratch, zero global scratch and zero TMEM [MEASURED, same SM100 compilation]. Treat register allocations as observations and use actual allocation metadata to verify effective residency.
