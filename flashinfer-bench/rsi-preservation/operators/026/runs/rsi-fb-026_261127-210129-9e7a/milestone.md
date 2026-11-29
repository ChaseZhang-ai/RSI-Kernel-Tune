# RMSNorm milestone

## 0. Problem statement and target

- **Operator** — Row-wise RMS normalization with a shared column-weight vector and a preallocated destination. The fixed FlashInfer workload group is in Worked Example.
- **References** — The staged fused Triton seed in `prior/submission.py` is the structural reference. The frozen PyTorch definition in `eval/leaderboard/problem.json` is the numerical reference. The board's B200 scoring baseline, `T_b`, is [MEASURED, `arch_baseline.json`] 0.02049079642723441 ms, the full-group `cupti_kernel_span` geomean. Use the existing `gpu_entry.sh all` card runner for correctness and timing and the scoped profiler or a launch probe for topology.
- **Hardware** — [ESTIMATE, target specification in `prior/HARDWARE.md`] NVIDIA B200, CC 10.0, SM100/SM100a, 148 SMs. Use local GB300 for correctness and structural diagnostics and check the exported SM100 build. Read official B200 SOL over the complete group for ranking.
- **Target** — The configured device stop threshold is from `student/governor_ledger.jsonl`, approximately 9.07% of the board baseline [ESTIMATE, configured threshold divided by the measured baseline].

target_ms: 0.001858118
target_window: device

## 1. Problem contract (Math Spec)

- The destination-passing entry is `run(hidden_states, weight, output)`. For batch `B` and width `H`, input and destination are contiguous row-major BF16 tensors of shape `(B, H)`, and weight is contiguous BF16 of shape `(H,)`. Preserve both inputs and write every valid destination element.
- For each row, form the mean of the squared activations over all valid columns. Take the reciprocal square root of that mean plus the card epsilon. Multiply each activation by the row scale and its column weight. The statistics and products use FP32 and the destination rounds to BF16. Card constants are in Worked Example.

## 2. Decision DAG + phase order

- **M0** — D0.2 → whole-machine smoke → separate M0-gate. D0.2 is the sole decision. Freeze the signature and resource topology on gate closure.
- **Structural baseline** — The SHA-256 of the staged fused Triton seed matches official standalone B200 submission 106239 [MEASURED, `prior/SOURCES.json` and `prior/baseline-b200.json`]. The matched launch and resource measurements in Worked Example establish the topology. The board `T_b` establishes the run's timing basis.

## 3. Decision details

### M0 — Fused row-local topology

#### D0.2 Establish CTA ownership and resource topology

- **Action** — Use a single fused launch selected by batch regime. Replicate the row statistic across disjoint output-slice owners for small batches, assign a padded whole row to a CTA in the middle regime, and assign a segmented contiguous row to a CTA in the large regime.
- **Purpose** — Expose CTA parallelism for undersubscribed batches and keep the reduction and writeback in the same CTA, with register-resident activation fragments and a CTA-local statistic exchange.
- **Trigger condition** — Before M0 certification, confirm the delivered topology against the named structural reference across the entire workload group. For replicated rows, a traversal must visit every valid input column once per owner and assign every valid output column to exactly one owner, including a partial final slice.
- **Cost** — Each replica reads the full activation row, so logical activation work scales with the number of slice owners [ESTIMATE, ownership model]. The padded route spends lanes on masked columns. The segmented route retains compact activations across the reduction and pays the register and scratch budgets in Worked Example.
- **Depends on** — None.

| Regime | Ownership and data flow | Issue order and live set |
| --- | --- | --- |
| Replicated | Each CTA reduces a complete row and writes one disjoint contiguous destination slice. Mask input padding and exclude invalid output columns from weight reads and stores. | Issue owned-slice weights before the cross-warp fold. The reduction holds square partials, the owned activation fragment and early weights. Reduction-only activations die before the epilogue. |
| Whole row | Each CTA owns one padded, masked row. Its warps cooperate on the statistic and write the same row. | The activation tile, mask/address state and FP32 partials coexist during the fold. Issue weights after the inverse RMS is formed and consume them with the retained activations. |
| Segmented | Each CTA owns one row in contiguous column segments. Keep compact activation segments available through the scale handoff. | Issue activation segments before the fold. The retained segments coexist with FP32 partials. The first weight load may issue while the scale is forming. The epilogue holds the scale, remaining activations and the current segment's weight and product. |

- **Consumption path and shared inventory** — MMA-to-MMA intermediates: none. The FP32 warp partials and published row sum [SOURCE: smem] use a single compiler-managed scratch allocation per CTA. Warps publish partials through scalar 32-bit shared stores, the fold reads them through scalar 32-bit shared loads, and the fold publishes the sum through the same atoms for epilogue readers [MEASURED, SM100 compiler inspection in Worked Example]. CTA rendezvous protects publication and reuse. Scratch lifetime starts with the partial publication and ends at the last sum read. Activations and scale are consumed in registers. There is no inter-CTA intermediate, global scratch or TMEM allocation.
- **Schedule and live-set evidence** — The issue relations and working-set ceilings are paired with the SM100 readings in Worked Example. Each output conversion ends the FP32 product live range. If a specialization spills, first shorten mask and address lifetimes, then shorten conversion/product lifetimes and remove redundant activation representations. Continued spilling falsifies the current realization and requires attribution before closure.
- [SYNC: none] [GATHER: none] [PHASE: none]. The CTA collective reduces the current row with a shared handoff between participating warps. There is no streaming cross-role handoff or cross-iteration wait. Columns come from direct row and slice coordinates.
- [VERIFY: ncu-direct] Check grid, block, shared allocation and spills by workload. Use scoped NCU or measured launch activity with matching compiler metadata. Record the compiled access atoms and issue order as report evidence. [VERIFY: correctness] Check the row statistic, complete writes and tail handling with the unchanged card.

#### M0-gate

- [ ] **Entry smoke certificate** — On the candidate lineage, lower and complete a launch at every actual card workload. Record the workload and selected specialization in the probe verdict before submitting the separate gate row.
- [ ] **Correctness** [VERIFY: correctness] — Pass the unscoped SOL card for the entire group, including the integrity checks. The currently retained local first-green result provides correctness evidence for its own tree [MEASURED, job 1795815738].
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the workload grid and block in Worked Example. Check CTA-local user scratch against the measured regime cap and compiled GPR usage against the derived upper bound. Check the SM100 specializations and effective B200 residency. An extra work dimension, scratch cap overrun or incorrect ownership falsifies the topology.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On each workload's warmed invocation, require one device compute launch [MEASURED, job 1795797937], matching the staged seed and eliminating the eager reference's eight additional launches. Require zero local load and store sectors, matching the workload-scoped seed profiles in Worked Example. If scoped counters are unavailable, use measured launch activity and compiled spill/local-allocation metadata from the matching specialization. An extra compute launch or positive spill reading keeps the gate open even when correctness and timing are recorded.
- **Rulings** — Record each PASS once with its measured job and observed value. Remove a structurally inapplicable line as N/A with the reason. DEFERRED requires measured reachability in the same resource envelope, measured unresponsiveness of local levers with an explanation, and a named receiving gate with a falsification test. Correctness and topology conformance are mandatory. Resolve every applicable line at the last structural gate, with INFEASIBLE governed by §6. Record device timing for diagnosis. M0 closure has no absolute latency line.

## 4. Known dead ends

The prior official runtime errors listed in Worked Example identify workloads to reproduce. Their exact launch failure cause is open.

## 5. Global correctness / performance gate

- Keep the card's per-output `atol + rtol × abs(reference)` criterion, matched-element minimum, dtype, shape and integrity checks. Record the full-group device geomean on `cupti_kernel_span`. Use B300 readings for diagnosis and official, full-coverage B200 SOL for promotion.
- Apply [ESTIMATE, B200 ceilings in `prior/HARDWARE.md`] 48 KiB default/static or 227 KiB opt-in shared memory per CTA and 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps and 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Include allocated scratch and allocation granularity when computing residency. The portable cluster ceiling is 8 CTAs. Respect 512 TMEM columns per SM and 180,000,000,000 bytes total HBM including harness and native allocations, with runtime headroom. When sizing SM-dependent work, cap the queried SM count by `FK_TARGET_SMS` if set. Use SM103 for local builds and check exported SM100 compatibility.

## 6. Rules

- Deliver substeps at any granularity permitted by the DAG. During build use compile and local probe self-checks. Smoke high-risk mechanisms individually as they are mounted and submit the gate separately. Freeze the signature and topology at M0 closure.
- Measure each delivered commit once under the driver rules and record its source. After green, reuse eligible same-tree gate readings and apply the performance ratchet above noise. A multi-decision bundle records joined IDs and shared budgets and knobs. Record its ruling under the composite ID. If a bundle fails whole-machine twice, unbundle before retrying and require a changed precondition to retry the whole bundle.
- Label observations with `[MEASURED]` and a job or archive. Label derived bounds and hypotheses with `[ESTIMATE]` and their basis.
- Allowed reads are the authorized workspace, the staged prior and its provenance, the frozen card/harness, the supplied KB and permitted installed DSL sources. Preserve licenses and attribution. Reject oracle bodies, copied external target implementations, online code copied into the milestone, KB or probes, and changes to official evaluation or integrity checks.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A reference that passes in the same resource envelope does not establish infeasibility. The stopping channel is a meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, driver policy threshold].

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

- [ESTIMATE, exact frozen card configuration] `H = 7168`, epsilon `1e-6`, BF16 input/weight/output. Element strides are `(7168, 1)` for the matrices and `(1,)` for the weight. Tolerances are `atol = rtol = 0.01` and matched ratio ≥ 0.99. Use the card's native allocation and input generation.
- [ESTIMATE, source parameters] Replicate when `B ≤ 64` with a padded extent of 8192 and 16 warps. The seed's circular slice widths are 512 for `B = 1`, 1024 for `1 < B ≤ 7`, 1792 for `7 < B ≤ 32` and 3584 for `32 < B ≤ 64`. The already delivered XOR realization changes the last two widths to 2048 and 4096, clipping output tails. Both map to the measured seed grid for every official workload. Use one full row CTA with extent 8192 and 8 warps for `64 < B < 1024`, and one row CTA with seven 1024-column segments and 4 warps for `B ≥ 1024`. The delivered Triton stage setting of 3 is a starting value and does not enter the gate.

**Workload-matched baseline.** `T_b` values are [MEASURED, frozen `eval/leaderboard/problem.json`]. The seed launch and metadata columns are [MEASURED, locked GB300 job 1795797937 in run `rsi-fb-026_261127-163052-cd61`]. This probe's kernel hash matches the staged reference. It measured one seed compute launch versus nine eager compute launches per call, and zero compiled spills on every workload. The seed passed the unscoped card [MEASURED, job 1795797990 in the same run]. Scoped GB300 NCU profiles [MEASURED, `/tmp/rsi-m0-profile.oZqROT/wl*.csv`, Nov 27 2026] corroborate the geometry, user scratch and zero local load/store sectors across the group.

| Workload | Batch | B200 T_b (ms) | Seed grid | Threads/CTA | Seed registers/thread | Seed user shared bytes/CTA |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| wl0 | 7 | 0.01312 | (7, 7, 1) | 512 | 28 | 64 |
| wl1 | 1 | 0.013856 | (1, 14, 1) | 512 | 28 | 64 |
| wl2 | 32 | 0.0119355 | (32, 4, 1) | 512 | 28 | 64 |
| wl3 | 18 | 0.011872 | (18, 4, 1) | 512 | 28 | 64 |
| wl4 | 539 | 0.01312 | (539, 1, 1) | 256 | 52 | 32 |
| wl5 | 14521 | 0.095616 | (14521, 1, 1) | 128 | 72 | 16 |
| wl6 | 11949 | 0.081008 | (11949, 1, 1) | 128 | 72 | 16 |
| wl7 | 64 | 0.0118725 | (64, 2, 1) | 512 | 28 | 64 |

**Segmented resource account.** [MEASURED, offline Triton 3.6.0 SM100 compilation and cubin inspection of the staged seed and `91c1379`] Both builds use scalar shared accesses and have zero stack and local allocation in every specialization. Reduction peaks span entry through the final scratch read. Epilogue peaks span the following instructions through the last output store. Reported live GPR counts include the FP32 accumulator and therefore bound the non-accumulator live set.

| Regime | Reduction peak [MEASURED] | Epilogue peak [MEASURED] | GPR ceiling/thread [ESTIMATE] | User scratch cap in bytes/CTA [MEASURED] |
| --- | ---: | ---: | ---: | ---: |
| Replicated, all widths | 23 | 22 | 32 | 64 |
| Whole row | 43 | 48 | 56 | 32 |
| Segmented | 66 | 68 | 80 | 16 |

- [ESTIMATE, B200 resource arithmetic] The scratch caps follow one FP32 word per warp, reused at publication. The ceilings allow 16,384, 14,336 and 10,240 registers per CTA in table order. Combining registers and warp limits gives upper bounds of 4, 4 and 6 resident CTAs per SM before stricter allocation and residency limits. The compiler's register allocations are observations. Accept against the ceilings and the spill guard.
- [MEASURED, official feedback and `prior/baseline-b200.json`] Staged seed submission 106239 timed 8/8 with SOL 0.778375. The campaign best is 0.788612 and the leader is 0.937995. Submission 107468 failed wl1 (`f1133b8c-5ab3-4cf5-b753-84a32d9e3661`), and 107570 failed wl1 and wl3 (`00b8ce81-3357-41ea-b7ec-731439bc51ad`). Both cases have BF16 matrices and the strides above. Replay both with native allocations and synchronize their actual replicated launches to localize a failure before attributing it to the reduction or addressing. The staged seed provides a full-coverage launch reference. The XOR tree passed 8/8 locally [MEASURED, job 1795815738], with wl0 topology sampled in job 1795817433. Official submission 107657 is pending in the supplied feedback. Full SM100 runtime coverage and any gain over the campaign best require that official result.
