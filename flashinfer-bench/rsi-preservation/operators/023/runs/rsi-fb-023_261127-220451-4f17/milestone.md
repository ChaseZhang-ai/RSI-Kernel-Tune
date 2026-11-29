# rsi-fb-023 milestone

## 0. Problem statement and target

- **Operator** — Row-wise RMS normalization with a shared per-feature weight and destination-passing output. The official workload group is listed in the Worked Example. [Frozen card](eval/leaderboard/problem.json)
- **Reference** — The card's FP32 eager definition is the correctness reference. The board's scoring baseline is the timing reference, with a B200 full-group device-span geometric mean of 0.01593172598755206 ms [MEASURED, official board baseline]. The loop uses the recorded device window and the existing driver stop line. [Architecture baseline](arch_baseline.json) · [Window contract](window.toml) · [Driver policy](student/governor_ledger.jsonl)
- **Target** — Match or exceed the recorded official leader, 0.929768 SOL [MEASURED, official submission 104773], with full B200 coverage. The CPU-free device-span target below is the existing RSI stop line. [Board baseline record](prior/baseline-b200.json)

target_ms: 0.0010260893

target_window: device

- **Hardware** — Grade on B200 SM100 with 148 SMs. Use GB300 SM103 for correctness, compilation, launch checks and diagnostic profiling. Apply the B200 envelope to both, including the portable cluster limit of 8 CTAs, the shared-memory and register residency limits, the 512-column TMEM limit and the 180,000,000,000-byte HBM budget. Check effective residency against compiled metadata and require SM100 support and opt-in for any larger cluster. Clamp `FK_TARGET_SMS` to the queried SM count when present and use the queried count otherwise. [Run hardware policy](prior/HARDWARE.md)
- **Harness** — Use `eval/bench.py` for the full-card judge and `eval/ncu_run.py` for optional diagnostics. The architecture baseline has no NCU signature. Use the launch smoke probe for the mechanism check below. [Architecture baseline](arch_baseline.json)

## 1. Problem contract (Math Spec)

| Argument | Logical shape | Type and layout |
| --- | --- | --- |
| `hidden_states` | `[R, H]` | BF16, row and feature axes |
| `weight` | `[H]` | BF16, broadcast across rows |
| `output` | `[R, H]` | BF16, caller-allocated with the same logical axes as the input |

For each row, the FP32 mean square is the sum of the squared input values divided by the feature width. The reciprocal RMS is the reciprocal square root of that mean plus the card's fixed epsilon. Multiply each FP32 input value by its row's reciprocal RMS and its feature's FP32 weight, then cast the result to BF16 and write it into the destination. Preserve inputs and honor their layout. [Definition](eval/leaderboard/problem.json) · [Window contract](window.toml)

## 2. Decision DAG + phase order

| Phase | Decision | Prerequisites | Closing gate |
| --- | --- | --- | --- |
| M0 — Establish a runnable, full-coverage launch | D0.1 | Frozen card and staged seed | M0-gate |

## 3. Decision details

### M0 — Establish a runnable, full-coverage launch

#### D0.1 — Preserve the B200-verified single-row launch

- **Action** — Route eligible single-row inputs through the staged seed's official B200-verified single-row path, using a predicate on row count, dtype, layout and pointer alignment, and preserve the existing dispatch for other inputs.
- **Purpose** — Restore coverage where the replacement single-row launch gave an official runtime error. Keep the existing destination-passing ABI and row-local FP32 reduction with BF16 writeback. The single-row fallback uses one kernel launch and a CTA-local reduction exchange, with each CTA owning a disjoint output slice and no cross-CTA intermediate. [Staged seed](prior/submission.py) · [Official results](prior/B200_CAMPAIGN.json)
- **Trigger condition** — Apply at the M0 build because the latest official candidate failed the single-row workload at runtime. If the workspace already contains the verified seed dispatch, certify that route through the normal entry point. If repairing the failed candidate, restore the seed's eligible single-row route and launch settings in place. Keep the stride-safe path for inputs outside the seed's contiguous/aligned predicate. The Worked Example identifies the official failure and the matching seed launch.
- **Cost** — The seed path duplicates the row reduction across the CTAs in its cluster and uses CTA-local shared memory for partial sums. Check compile metadata and graph replay on GB300 and confirm SM100 compilation. A mismatched launch footprint or a repeated official runtime failure on the repaired source falsifies the coverage repair. [VERIFY: correctness]
- **Depends on** — None.
- **Topology rulings** — [SYNC: none] for producer/consumer handoff, with CTA-local synchronization for row reduction. [GATHER: none] for affine input and output address generation. [PHASE: none] for independent CTA work with no staggered consumer phases. The intermediate consumption-path ledger is empty because there is no MMA chain.

#### D0.2 — Certify the preserved dispatch issue order and live sets

- **Action** — Record and probe the paired issue-order and live-set contract for the dispatch established by D0.1.
- **Purpose** — Complete the M0 resource evidence for the reduction and writeback on each preserved path. The board reference is timing-only. The staged seed and its compiled binaries supply the architecture evidence. [Architecture baseline](arch_baseline.json) · [Staged seed](prior/submission.py)
- **Trigger condition** — After D0.1 passes its launch smoke, use the segment ledger below as the [ESTIMATE] contract candidate and certify it on the same tree. Use the official workload group and exercise the fallback through both stride and alignment predicates.
- **Cost** — Audit the register overlap of output-owned inputs, weights, and reduction temporaries at their actual consumer boundaries. If a segment exceeds its measured cap or spills, check first for reduction-only fragments surviving their last use, then for redundant FP32 copies surviving BF16 packing. Record any remaining mismatch with its dispatch path and segment before proposing an order or resource change. [VERIFY: correctness]
- **Depends on** — ⇐ D0.1.
- **Issue order and coexisting fragments** — Each output fragment consumes its own row's completed FP32 reduction. The ledger tracks addresses and masks wherever live. An empty input returns before dispatch. The reduction dependencies below are source-derived [ESTIMATE] and the compiled live-set readings are in the Worked Example.

| Preserved path | Input and local sum | Row exchange | Scale and writeback |
| --- | --- | --- | --- |
| Native split, with or without PDL | Both CTAs reduce the full row independently. The output-owned input and weight coexist with the other input slice while the latter contributes its squares. Its live range ends with that contribution. On the PDL path, row prefetch and dependent-launch signaling can precede the wait on the upstream grid. Input and weight demand loads follow that wait. | Warp partials publish to CTA-local shared memory before synchronization and readback. Keep the owned input and its weight across the exchange. Each CTA reads its own reduction partials. | Consume the completed scale with the retained input and weight for the CTA's disjoint output slice. BF16 packing ends the FP32 product live range for the packed elements. |
| Native full-row PDL and paired-row paths | The full-row PDL path has the same upstream wait before input and weight consumption. The paired-row path uses independent row subgroups and excludes an inactive tail row before reduction. Each subgroup retains its own input and weight while forming local sums. | The full-row CTA or active row subgroup publishes and synchronizes its own partials before reading them. The input and weight remain live across this boundary. | Each row's scale feeds only its own output. Packed BF16 replaces each consumed FP32 product. |
| Triton exact-width paired rows | Valid row fragments from the feature groups coexist while forming separate FP32 sums. Retain the input fragments for writeback and mask the tail row. | A row scale depends on the warp and CTA reduction for that row. A different row's local sum or exchange can still be in progress when the first row advances. Broadcast weight fragments may coexist with retained inputs and exchange temporaries. | Each row's available scale feeds that row's retained fragments with the shared weights. Packing consumes the corresponding FP32 products before the masked stores. |
| Triton stride-safe row | Honor the actual strides and mask padded columns. The input values used for writeback coexist with the local FP32 sums. | Warp partials and the CTA exchange complete the row sum. Retain the input across the exchange. Independent weight loads can issue before the reciprocal RMS is ready. | The row scale and weights feed the retained valid inputs. Store through the destination strides and end the FP32 product lifetime at BF16 conversion. |

- **Build self-check** — Record a same-tree probe verdict covering the normal-entry launches, the stride and alignment fallback cases, and the live-register bill by path and segment. Report the SM100 compile and GB300 launch evidence separately. Check compiled local-memory spill read/write, register and shared-memory metadata against the B200 envelope. Attach the disassembly as diagnostic evidence for the bill and check the compiled segment peaks against the Worked Example for the matching specializations. A different reduction dependency, a cap overrun, or a spill fails the probe.

#### M0-gate — Gate

- [ ] **Whole-machine smoke certificate** — Lower and complete the normal entry-point launch for every card workload on GB300. For the failed workload, also complete CUDA Graph replay on the actual input layout. Record the non-numerical smoke verdict in the probe job.
- [ ] **Correctness** [VERIFY: correctness] — Pass the unscoped full-card judge against the frozen reference and preserve its integrity checks.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — In the same-tree smoke job, capture the executed device kernel and launch geometry for the eligible single-row workload through the normal entry point. Require the seed route and footprint in the Worked Example, with the actual launch and replay completing. The expected footprint is source-derived [ESTIMATE] and the official seed's full coverage is [MEASURED, official submission 106230]. A different dispatch or missing launch fails this line. [Staged seed](prior/submission.py) · [Official results](prior/B200_CAMPAIGN.json)

## 4. Known dead ends

- No current-run measured dead ends exist. The run stopped before the first student measurement.
- [MEASURED, official submission 107412] The single-row workload in the Worked Example returned `RUNTIME_ERROR`. [MEASURED, supplied diagnosis] The hash-matched failed source passed local GB300 correctness and graph replay and compiled for SM100. The cause of the B200 runtime failure remains unresolved. [Official results](prior/B200_CAMPAIGN.json)

## 5. Global correctness / performance gate

- **Correctness** — Use the card's SOL judge for every workload and round. The fixed tolerance is `abs_error <= 0.01 + 0.01 × abs(reference)` for at least 99% of output elements, with the card's separate sanity and integrity checks. [Judge contract](eval/leaderboard.py)
- **Official B200 coverage** — Require the repaired trial's own official result to show a correct, eligible submission with every card workload timed [MEASURED, official submission 106230 establishes full coverage]. Missing timing or a workload runtime error blocks score comparison and promotion. Keep the full-coverage seed available. [Official results](prior/B200_CAMPAIGN.json) · [Seed record](prior/baseline-b200.json)
- **Performance** — Use the full workload group and the unchanged device window for the RSI stop line in §0. Compare SOL to the official leader only after the coverage line passes. The first runnable M0 gate uses smoke, correctness and mechanism checks.

## 6. Rules

- **Delivery and evidence** — Deliver decisions separately or in declared bundles and record shared budgets and knobs under the joined decision IDs. Submit the gate as its own row. Build-phase substeps record compile and probe evidence as NEUTRAL. After the first correctness PASS, record one same-tree reading per delivery and revert a clear regression outside a declared companion group. Tag observations `[MEASURED, job or source]` and projections `[ESTIMATE]`.
- **Build and retry** — Smoke each newly mounted high-risk runtime mechanism separately. If a multi-decision bundle fails the whole-machine run twice, unbundle it. Any temporary conservative form requires that failure trigger, a `[PLACEHOLDER: D<x>.<y> → <real form>]` record and a `[RESTORED: D<x>.<y>]` record before gate closure. Freeze the ABI and the resource topology once accepted.
- **Gate rulings** — PASS takes one line of measured evidence. DEFERRED requires measured reference reachability in the same resource envelope, measured nonresponse to local levers with a mechanism explanation, and a named later gate and lever with a falsification test. Resolve every deferral at the final gate. N/A removes a line whose structural inapplicability surfaces at runtime. Correctness and structural completion are rigid.
- **INFEASIBLE** — Give a metric-by-metric comparison to the reference and stop only through the driver's INFEASIBLE diagnosis channel when reachability is BLOCKED and the proven floor exceeds the target by 20%, per POLICY §9 and template A.6. A reference that meets the line in the same envelope rules out that conclusion.
- **Source boundary** — Allowed reading includes the frozen card and harness, the seed in `kernel.py`, the staged `prior/` artifacts, the hardware KB and public material. An oracle or withheld solution source is out of bounds. Reuse properly licensed staged code in place and retain attribution. Keep online code out of the milestone, probes and KB. The milestone contains contracts and decisions. Flag copied implementation bodies and any edit to the judge, inputs, timing or integrity checks for rejection.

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

- **Fixed card values** — Feature width 1536, epsilon 1e-6 and BF16 input, weight and output. The stride-safe branch continues to honor the tensors' actual strides. [Frozen card](eval/leaderboard/problem.json) · [Staged seed](prior/submission.py)

| Official workload | Batch rows |
| --- | ---: |
| wl0 | 7 |
| wl1 | 1 |
| wl2 | 32 |
| wl3 | 18 |
| wl4 | 539 |
| wl5 | 14521 |
| wl6 | 11949 |
| wl7 | 64 |

- **Failure case** — `wl1`, UUID `88f9970d-0b80-4ccf-9b9a-7790fd916b48`, has contiguous BF16 input and output of shape `[1, 1536]` and weight of shape `[1536]`. Submission 107412 timed 7/8 with this workload returning `RUNTIME_ERROR` [MEASURED, official submission 107412]. The UUID identifies the replay case. Dispatch uses the input predicates below. [Frozen card](eval/leaderboard/problem.json) · [Official results](prior/B200_CAMPAIGN.json)
- **Verified seed** — Submission 106230 scored 0.829062 SOL with 8/8 timed [MEASURED, official submission 106230]. Its source SHA-256 `4d294ae5cded66441711e9a517b2e9e897819d61af2933a264f691b725c55639` matches the staged seed. [Source record](prior/SOURCES.json) · [Official results](prior/B200_CAMPAIGN.json)
- **D0.1 footprint** — For a single BF16 row, with all argument tensors contiguous and all three pointers aligned to 16 bytes, keep the seed's `rmsnorm_split_pdl` dispatch on the current stream. Expected launch footprint [ESTIMATE, staged source] is one launch, 2 CTAs in one portable cluster, 96 threads per CTA, 192 bytes of source-declared static shared storage per CTA for reduction partials, zero dynamic shared memory, and the seed's programmatic dependent launch settings. Confirm the footprint in the repair's probe and use the official B200 record to establish 8/8 timing for that repair. [Staged seed](prior/submission.py)

- **D0.2 segment caps** — [MEASURED, staged seed live-set probe] Each cell is an observed upper bound in live 32-bit non-accumulator GPR words per thread. The three windows start at kernel entry, the first reduction shuffle, and the first reciprocal-square-root instruction, respectively. The probe removed only GPR words unambiguously holding a square contribution or partial sum at that instruction. It counted the scale, input, weight, address and output temporaries, including any overlapping stages. SM100 values are from offline compilation. GB300 values are from the cubins exercised on the GPU. The probe observed no local spill loads or stores in those cubins. These readings apply to the listed specializations. Capture a separate bill for a distinct fallback specialization. [Staged seed](prior/submission.py) · [Frozen card](eval/leaderboard/problem.json)

| Executed path and probe input | SM100 caps, input / exchange / writeback | GB300 caps, input / exchange / writeback |
| --- | ---: | ---: |
| `rmsnorm_split_pdl` (wl1) | 22 / 21 / 21 | 23 / 22 / 21 |
| `rmsnorm_split` (wl0, wl3, wl7) | 22 / 21 / 21 | 22 / 21 / 21 |
| `rmsnorm_single_pdl` (wl2) | 21 / 23 / 21 | 21 / 23 / 21 |
| `rmsnorm_pair` (wl4, including its tail) | 21 / 26 / 21 | 21 / 26 / 21 |
| `_exact_rows` (wl5, wl6, including their tails) | 57 / 68 / 68 | 57 / 68 / 68 |
| `_strided_row` (wl0 values in contiguous views with BF16 storage offset 1) | 19 / 23 / 28 | 19 / 23 / 28 |
| `_strided_row` (wl0 values in feature-stride-2 views) | 23 / 23 / 30 | 23 / 23 / 30 |
