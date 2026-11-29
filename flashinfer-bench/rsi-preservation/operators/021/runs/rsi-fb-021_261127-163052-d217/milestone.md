# RMSNorm milestone

## 0. Problem statement and target

target_ms: 0.0011047816
target_window: device

- Scope is the full SOL-ExecBench workload group in `eval/leaderboard/problem.json`. The definition reference in that file supplies the correctness outputs.
- The RSI stop threshold above comes from the run's `task.toml`. The timing protocol uses the geometric mean of the device window over the complete group. [MEASURED] The card's B200 architecture baseline is the board's scoring baseline `T_b`, with a `cupti_kernel_span` geometric mean of 0.007630718620647171 ms (`arch_baseline.json`).
- The coverage reference is the exact checked-in seed, matched by SHA-256 to the verified official submission in the Worked Example. Development uses the locked B300 runner. Official gain acceptance uses B200. Apply the B200 resource and scheduling ceilings in `prior/HARDWARE.md` on both devices.

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes to the supplied output. The activation and output are BF16 row-major matrices with batch size B and hidden width H. The BF16 weight has H entries shared by every row.
- For each row, form the mean of the squared FP32 activations over H and add the fixed epsilon. Scale each FP32 activation by the reciprocal square root of that sum and its FP32 channel weight, then cast the result to BF16. See the Worked Example for H and epsilon.

## 2. Decision DAG + phase order

`M0: D0.1 → D0.2 → M0-gate`. Establish the checked-in seed as the runnable foundation, then verify its schedule and register lifetimes before closing M0.

## 3. Decision details

### M0 — Verified seed coverage

#### D0.1 Preserve the seeded dispatch and verify its coverage

- **Action** — Use the checked-in seed's fused row-local reduction and output path with its existing batch-based dispatch, including the full-tile and masked-tail specializations.
- **Purpose** — Establish a known-good foundation and distinguish a lowering failure from a launch or synchronization failure across the previously missed dispatch cases.
- **Trigger condition** — Before the first M0 gate, and again before accepting any speed gain from a changed source, collect the smoke and coverage evidence in the gate below.
- **Cost** — Separate compile and synchronized launch checks at the original workload sizes plus the existing full-group evaluation. The seed's topology is one fused dispatch per nonempty call, with affine inputs and a reduction within the row's warp lanes. It uses no intermediate tensor ABI, explicit shared-memory exchange buffer, or tensor memory. Its intermediate consumption-path ledger is empty because there are no MMA intermediates. Source basis is the hash-matched `prior/submission.py`.
- **Depends on** — The frozen card definition and the checked-in seed. No upstream decision.
- **Verification** — [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]. The smoke probe checks the dispatched variants, and the existing judge checks normal entry-point output, including writes to the final valid rows of a partial tile.

#### D0.2 Certify the seed schedule and segmented live-set budget

- **Action** — Preserve the measured issue-to-use relationships and segmented register budget together for every seeded dispatch tier and its full-tile and masked-tail paths. Use the schedule and live-set ledger in the Worked Example.
- **Purpose** — Hide load and, where scheduled, reciprocal-square-root latency behind independent work within the same CTA tile while keeping register lifetimes within the seed's spill-free budget.
- **Trigger condition** — Before closing M0, capture the binaries selected by the normal entry point and check the issue and consumer-wait relationships together with the live register values and cap in each segment.
- **Cost** — Lookahead keeps later activation packs live beside the current row groups' partial sums or packed output. Retire each FP32 output fragment at its last BF16 pack use and each BF16 input fragment at its last unpack use. [ESTIMATE] If a candidate exceeds a cap, first shorten lifetimes of consumed fragments, then rematerialize inexpensive addresses if needed. If the cap or spill check still fails, report the offending segment and the violated relationship or budget to meta.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness]. Use the M0 schedule/live-set probe verdict. Consumer waits are scoreboard dependencies for data issued within the current tile. The seed has a straight-line tile schedule with zero prologue beats, no cross-iteration wait targets, and no MMA chains in flight [MEASURED, job 1795798212].

#### M0-gate

1. **Whole-machine smoke certificate / mechanism-verification line** [VERIFY: correctness]. At the real card inputs, verify that every dispatched kernel lowers and completes a synchronized launch. For each priority workload in the Worked Example, compare the seed and candidate on the locked runner and record **lowering** and **launch plus synchronization** as separate outcomes. Check lowering without executing the launch, using the specialization selected by the normal entry point. Then invoke that entry point and synchronize before marking the launch PASS. If lowering fails, record the launch as unrun. Isolate the priority cases so a device error in one cannot mask the others. Record the source hash, workload ID, actual dispatch configuration, device, probe job, and first error if any. The expected result is full launch coverage, anchored to the seed's official coverage in the Worked Example. The stage-by-stage results require fresh `[MEASURED, job …]` probe evidence.
2. **Whole-group correctness** [VERIFY: correctness]. Submit `M0-gate` as its own row after smoke passes. Run the unchanged card over its complete group and require PASS on every workload, with the original inputs, integrity checks, and tolerances. Record the complete group verdict for the same source.
3. **Official coverage for gain acceptance**. Require a full official B200 result for the exact submitted source hash before crediting a speed gain. The run must pass and time every official workload. A locally green candidate may go to official evaluation with this result pending. The verified seed's existing official result establishes its coverage. A partial official score cannot establish a gain.
4. **Schedule and live-set architecture conformance** [VERIFY: correctness]. Require a `PROBE PASS` from a same-job seed/candidate check on the locked runner for the M0 delivery. For every path in the Worked Example, compare compiled instruction order by operand role and same-tile issue-to-wait relationships, check peak live GPR words against the matching segment cap, and require zero compiler-reported spills. A lost overlap window, an exceeded cap, or a spill fails the probe. Save the source and cubin hashes, path, disassembly evidence, and per-segment results in the probe record.

**Gate rulings**

- **PASS** — Record the criterion and its measured job or official submission in one line.
- **DEFERRED** — Requires measured same-envelope reference reachability, measured local insensitivity with a mechanism explanation, and a named receiving gate with a falsifiable lever. Mandatory smoke, correctness and coverage criteria stay at this gate.
- **INFEASIBLE** — Apply the Rules clause after a metric-by-metric reference comparison.
- **N/A** — Remove only a structurally inapplicable line discovered at runtime. A skipped or failed workload leaves coverage open.

## 4. Known dead ends

The student trajectory is empty. The prior official coverage failure is documented in the Worked Example. Its failing source and stage-specific logs are unavailable, so the error stage and cause remain open.

## 5. Global correctness / performance gate

- Whole-group correctness uses the unchanged SOL-ExecBench check in `eval/leaderboard.py`. The existing numeric tolerances are listed in the Worked Example.
- The machine-read device-time threshold in §0 is the RSI stop line. M0 closes on smoke, correctness, and the schedule/live-set probe, with no absolute latency criterion.
- Credit gains only after the exact source satisfies the M0 coverage criteria and improves the full-workload official B200 result. Compare against the strongest confirmed official result and the leader recorded in the Worked Example. The local runner supplies correctness and diagnostic evidence.

## 6. Rules

- Deliver decisions singly or as a bundle. Gate rows are separate acceptance actions. Build substeps record compile/probe self-checks and are NEUTRAL until the first whole-group correctness PASS. After green, measure deliveries once and use same-tree readings for notes-only gate rows. Record the shared resources and knobs for bundled decision IDs and apply verdicts to the bundle. Preserve the API and resource topology when M0 closes.
- Mount new launch-sensitive mechanisms one at a time with a smoke probe for each. If the same bundle fails whole-machine evaluation twice, unbundle it before retrying. Track any temporary fallback and its restoration in the placeholder ledger before closing the gate.
- Mark observed results `[MEASURED]` with the probe job or official submission. Mark derived expectations `[ESTIMATE]` with their basis. A pending result supplies no measurement.
- Read the frozen card, workspace seed, permitted local priors, and public material under the supplied anti-plagiarism policy. Reuse prior code only where its license permits it. Oracle implementation bodies and equivalent hidden source are outside student scope. Public code must stay out of milestones, KB entries, and probes. Reject copied bodies and follow the existing integrity checks.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. Evidence that the reference meets the criterion within the same resources cannot justify that ruling. The loop stops on this basis only through the driver's diagnosis channel.

**Tightness rules for performance metric lines**

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
> be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- **Frozen card** — `eval/leaderboard/problem.json` specifies H = 128, epsilon = 1e-6, and the 14 workloads below. The existing judge in `eval/leaderboard.py` uses a 0.01 absolute plus 0.01 relative error bound with at least 0.99 of elements matched and its standard sanity and integrity checks. These are card settings.
- **[MEASURED] Seed coverage** — Official B200 submission 106241 passed and timed 14/14 workloads at SOL 0.64291. Its SHA-256 matches both `kernel.py` and `prior/submission.py` (`97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3`).
- **[MEASURED] Coverage regression** — Official B200 trial 106726 timed 11/14 and reported `RUNTIME_ERROR` for the three priority cases below. The error details are empty. Sources are `prior/B200_CAMPAIGN.json` and the workload UUIDs in the frozen card.
- **[MEASURED] Official comparison** — Campaign best is 0.660685 SOL (entry 106090). The recorded B200 leader is 0.79982 SOL, which is the campaign goal (`prior/baseline-b200.json`).

| Workload | Rows | Workload | Rows |
|---|---:|---|---:|
| wl0 | 192 | wl7 | 316 |
| wl1 | 24 | wl8 | 520128 |
| wl2 | 32 | wl9 | 65016 |
| wl3 | 4 | wl10 | 396256 |
| wl4 | 1088 | wl11 | 49532 |
| wl5 | 136 | wl12 | 2048 |
| wl6 | 2528 | wl13 | 256 |

The priority cases span three seed dispatch tiers. [ESTIMATE] The configurations below are derived from the checked-in seed's dispatch predicates and the card's row counts. Record the configuration the candidate actually selected alongside the two separate probe outcomes.

| Priority case | Seed configuration (rows per CTA, warps, vector elements) | Seed path | Lowering outcome | Synchronized launch outcome |
|---|---|---|---|---|
| wl10 | 16, 4, 8 | Full tiles | Record per source | Record per source |
| wl11 | 32, 2, 8 | Masked tail with 28 valid rows | Record per source | Record per source |
| wl13 | 4, 2, 16 | Full tiles | Record per source | Record per source |

**D0.2 seed schedule and live-set ledger**

- [MEASURED, job 1795798212] The hash-matched seed launched and synchronized on all 14 card workloads and all eight dispatch variants on locked GB300 (SM103a, Triton 3.6.0). The card selects T1 full, T2 full, T3 masked, and T4 full. The remaining variants were exercised with probe batches of 5, 513, 4128, and 131073 rows for T1 masked, T2 masked, T3 full, and T4 masked, respectively. All binaries reported zero spills and zero shared memory.
- [MEASURED, local offline compile] The same seed source compiled for all eight SM100a variants.
- [MEASURED, job 1795798212] The launch configurations were observed on the runner. The tier bounds are from `prior/submission.py`. T1 is B ≤ 512 (4 rows per CTA, 2 warps, 16 vector elements), T2 is 512 < B ≤ 4096 (8, 4, 16), T3 is 4096 < B ≤ 131072 (32, 2, 8), and T4 is B > 131072 (16, 4, 8). Each tier specializes on whether B is divisible by its rows per CTA.
- [MEASURED, job 1795798212] All rows below come from the launched cubins. PC ranges are inclusive disassembly offsets. The cap is the maximum simultaneously live 32-bit GPR words per lane reported by `nvdisasm` in the segment. Scalar reduction partials count toward the cap because the kernel has no separate MMA accumulator fragments. Predicate and uniform-register peaks are listed separately. The issue-to-wait windows describe instruction scheduling, with cycle-level overlap unmeasured.

| Tier / path | Segment PCs | Measured issue order and overlap | Coexisting register values | Peak GPR / predicate / uniform |
|---|---|---|---|---:|
| T1 and T2 full | `0000–0170` | Issue both activation loads with independent address work between them, then issue the first weight half before activation unpack. | Addresses, outstanding activation and weight packs, store ownership predicate | 21 / 1 / 8 |
| T1 and T2 masked | `0000–0210` | Same issue order with predicated activation loads and zero-initialized masked packs. | Addresses, row predicates, activation packs or zero fills, first weight half | 23 / 2 / 8 |
| T1 and T2 full / masked | `0180–0500` / `0220–0590` | Unpack activations and form local sums and shuffle reduction through reciprocal square root while the first weight half is outstanding up to its later scoreboard wait. | Packed and unpacked activations, first weight half, FP32 row partials and reciprocal RMS, addresses, predicates | 30 / 1 / 4 for both |
| T1 and T2 full / masked | `0510–0880` / `05a0–0920` | The first scale waits immediately after reciprocal-square-root issue. Issue the second weight half during the epilogue, then continue scaling and packing the first half before waiting for the second. Store the packed results. | Retained activations, reciprocal RMS, unpacked and outstanding weight fragments, FP32 products, BF16 output packs, output addresses and predicates | 31 / 2 / 4 full, 29 / 2 / 4 masked |
| T3 full | `0000–0110` | Issue the first three row-group activation loads, then the shared weight load. | Input addresses, activation packs for several groups, shared weight pack | 29 / 1 / 4 |
| T3 full | `0120–0c60` | Interleave the first two reductions and reciprocal-square-root issues, with later activation loads placed before earlier reductions and packs finish. Issue the final activation loads before the first two stores. | Earlier FP32 activations, row partials and scales, shared weights, packed results, later packed activations, addresses | 49 / 0 / 2 |
| T3 full | `0c70–1740` | Issue the third store among later rows' reduction and scaling instructions. Later activation dependencies resolve as those groups start unpacking. End at the last reciprocal-square-root issue. | Saved output packs, shared weights, remaining packed and unpacked activations, FP32 row partials and scales, addresses | 54 / 0 / 2 |
| T3 full | `1750–1be0` | Finish the last scale and pack, then drain remaining output stores. | Last FP32 products and scale, shared weight fragments, retained BF16 output packs, output addresses | 53 / 0 / 2 |
| T3 masked | `0000–02b0` | Issue the first predicated activation load, the shared weight load, then the next two predicated activation loads before unpacking the first group. | Addresses, row predicates, shared weight pack, several activation packs and zero fills | 45 / 2 / 5 |
| T3 masked | `02c0–0c60` | Unpack, reduce, scale and store the first two groups while issuing the remaining predicated activation loads. The shared weights' first wait comes after the first reciprocal-square-root issue. Later activation waits span work on earlier groups. | Row predicates, addresses, later activation packs and zero fills, shared weights, earlier FP32 activations, row partials, scales and output packs | 63 / 7 / 3 |
| T3 masked | `0c70–1a70` | Interleave the next three shuffle reductions and reciprocal-square-root issues, then work through the remaining row statistics and scaling to the last reciprocal-square-root issue. Later activation dependencies resolve during this segment. | Row predicates, addresses, remaining packed and unpacked activations, shared weights, several FP32 partials or scales, earlier output values | 70 / 6 / 2 |
| T3 masked | `1a80–1f90` | Finish scaling and interleave BF16 packs with predicated stores. | Row predicates, output addresses, remaining weight and FP32 epilogue values, pending BF16 output packs | 69 / 6 / 2 |
| T4 full | `0000–0100` | Issue both row-group activation loads followed by the shared weight load before unpack. | Addresses, both activation packs, weight pack | 19 / 1 / 4 |
| T4 full | `0110–04f0` | Interleave the two groups' unpack, reduction and shuffle work. Weight wait occurs during the shuffles. Issue both reciprocal square roots before the first scale. | Both groups' packed or unpacked activations and FP32 partials or scales, shared weights, addresses | 28 / 0 / 2 |
| T4 full | `0500–0860` | Scale and pack both groups and then store both outputs. The second reciprocal square root can await its first consumer during work on the first group. | Both groups' remaining FP32 activations, scales and products, shared weight fragments, packed outputs, addresses | 26 / 0 / 2 |
| T4 masked | `0000–01c0` | Issue first predicated activation load, shared weights, then second predicated activation load before unpacking. | Addresses, row predicates, activation packs or zero fills, weight pack | 23 / 2 / 5 |
| T4 masked | `01d0–0690` | First group's unpack and reduction cover the second group's load. First scale waits immediately after reciprocal-square-root issue. Start unpacking the second group before the first group's output store. | Both groups' activation fragments, shared weights, first scale and packed output, early second-group partials, addresses and row predicates | 27 / 2 / 2 |
| T4 masked | `06a0–0940` | Finish the second reduction, wait for its reciprocal square root at the first scale, then pack and conditionally store. | Second-group live activations, partials, scale and products, shared weights, output pack, address and predicate | 22 / 1 / 2 |

[MEASURED, job 1795798212] Load issue → first scoreboard wait anchors below are hex PCs in the same CTA tile. `X` denotes an activation vector and `W` a weight vector. A shared wait can drain several outstanding loads. The PC values provide provenance for the segment relationships.

| Tier / path | Activation load windows in issue order | Weight load windows in issue order |
|---|---|---|
| T1 and T2 full | X `00c0→0180`, `0120→0250` | W `0160→0520`, `0610→0700` |
| T1 and T2 masked | X `0130→0220`, `01b0→02e0` | W `01e0→05b0`, `06a0→0780` |
| T3 full | X `00c0→0120`, `00d0→0150`, `00e0→0380`, `0490→0b70`, `0610→0ce0`, `09b0→0fb0`, `0c20→1280`, `0c40→14f0` | W `0110→0720` |
| T3 masked | X `01b0→02c0`, `0230→08c0`, `0290/04c0/0550→0ba0`, `0610/0890→11d0`, `0700→1510` | W `01e0→05b0` |
| T4 full | X `00c0→0110`, `00d0→0150` | W `0100→0440` |
| T4 masked | X `0120→01d0`, `01c0→0580` | W `0150→02d0` |
