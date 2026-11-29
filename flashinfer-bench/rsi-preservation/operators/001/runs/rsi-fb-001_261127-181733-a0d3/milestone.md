# Fused Add + RMSNorm milestone

## 0. Problem statement and target

- Deliver the frozen destination-passing Fused Add + RMSNorm operator for the full FlashInfer workload group in `eval/leaderboard/problem.json`.
- [MEASURED, `arch_baseline.json`] The B200 scoring reference is the board's `T_b`, with a device-window geometric mean of 0.0062792266902288955 ms. The configured absolute stop threshold in this run's `task/task.toml` is the board's `T_SOL` geometric mean rounded to the stated precision [MEASURED, per-workload board floors in the card].
- The device window is the CUPTI kernel span of one call. Record the end-to-end reading separately when available. Use the frozen card for the correctness verdict.
- The target is B200 SM100/SM100a. Apply the scheduling and resource ceilings in `prior/HARDWARE.md` to both the target and local GB300 SM103 development. Local compilation and correctness establish the D0.1 signature. Official B200 results establish board performance.

target_ms: 0.0014023456
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | `[B, H]` | BF16, contiguous rows |
| `weight` | `[H]` | BF16, contiguous, shared across rows |
| `output` | `[B, H]` | BF16, contiguous rows, provided by the caller |

- `run(hidden_states, residual, weight, output)` writes `output` in place and preserves its inputs.
- For each row and column, \(x_{bj}=\mathrm{fp32}(\mathrm{hidden\_states}_{bj})+\mathrm{fp32}(\mathrm{residual}_{bj})\). The row statistic is \(q_b=\sum_j x_{bj}^2/H\). The output is \(\mathrm{bf16}((x_{bj}/\sqrt{q_b+\varepsilon})\,\mathrm{fp32}(\mathrm{weight}_j))\). Accumulate and apply the scale and weights in FP32, then convert the result to BF16. The fixed epsilon is in the Worked Example.

## 2. Decision DAG + phase order

- **M0 — Freeze the first-green Triton architecture.** `D0.1` is the sole DAG node. Its fused dataflow, row ownership, and CTA reduction share the same FP32 live set. Measure their conformance together before filing the separate `M0-gate` row on the delivered tree.
- `arch_baseline.json` contains B200 scoring-reference timing and an empty NCU signature. The M0 topology anchor is the measured current-run D0.1 architecture on the first-green tree, identified in the Worked Example. Use that local signature for structure and the board timing for the performance baseline.

## 3. Decision details

### D0.1 — Fused row ownership and CTA reduction contract

- **Action** — Freeze the delivered single-launch Triton topology with disjoint output slices and replicated full-row statistics on the small path, and CTA-local batches of full rows on the large path.
- **Purpose** — Keep the FP32 add, RMS statistic, and weighted output within one invocation, spread sparse row work across the target SM budget, and amortize CTA overhead for larger batches.
- **Trigger condition** — The current-run fused implementation has passed whole-card correctness and M0 is awaiting topology conformance.
- **Cost** — Replicas repeat the row's input reads and statistic while owning distinct output columns. The large CTA shares weight loads across its row tile and keeps independent FP32 row fragments live. Both routes spend CTA shared memory and rendezvous on the row-statistic exchange. The Worked Example accounts for the launch, live-register, and shared-memory costs.
- **Depends on** — None.

| Topology item | Contract and basis |
|---|---|
| Launch and output ownership | [MEASURED, current-run signature in Worked Example] The small route uses a grid of batch rows times the chosen replication factor. Each participating CTA reduces its complete row and owns a disjoint output slice. If replication is active, cap it against the effective SM count, the minimum of the queried count and `FK_TARGET_SMS` when set. The large route uses a ceiling-divided row-tile grid with independent reduction per row. Predicate an incomplete row tile on input and output. One nonpersistent kernel launch per call, with no cross-CTA handoff or global scratch. [VERIFY: ncu-direct] |
| Intermediate consumption-path ledger | MMA-to-MMA consumers are absent. The CTA-local FP32 reduction has two consumer edges in the same scratch allocation [MEASURED, cubins in Worked Example]. Warp partials feed the merge after the first CTA rendezvous. The merged row statistic reuses the partial storage and feeds normalization after the second CTA rendezvous. Each row has disjoint slots. The CTA owns the buffer from partial publication through the final statistic read. |
| Exchange buffer and access atoms | [MEASURED, cubins in Worked Example] The partial-to-merge leg uses a scalar FP32 `STS` publication and a predicated scalar `LDS` read. The merge-to-normalization leg uses a scalar `STS` publication and a scalar `LDS` broadcast read. The dynamic scratch footprint is in the Worked Example. A dependent read before its publication edge, an extra buffer, or a global intermediate falsifies the contract. |
| Residency and precision | BF16 inputs are promoted into the FP32 add and reduction. Keep the FP32 add fragment live in lane registers through the final scale and weighting for the owned output. Input fragments can die after the add, squared values after local accumulation, and scratch partials after the merge. Conversion to BF16 ends the FP32 output live range. The measured segmented bill below bounds the non-accumulator GPR working set conservatively by the corresponding total live GPR count. [VERIFY: correctness] |
| Synchronization and feed | [SYNC: none] The rendezvous are intra-CTA reduction collectives with a single CTA team and affine operand addresses. [GATHER: none] [PHASE: none] No staged supply, separate consumer warpgroups, MMA chain, or previous-iteration wait is present. The waits are for the current tile's partials and totals. |

| Segment | Issue order and coexisting live ranges [MEASURED, cubins and GPR bill in Worked Example] |
|---|---|
| Load and local accumulation through the first rendezvous | Load input fragments, form the FP32 add and accumulate row squares through lane and warp reduction. Issue packed weight loads before the first rendezvous while the row-statistic reduction is still outstanding. Input values, live add fragments, addressing and predicates, weights, and row partials may coexist here. Publish partials before the rendezvous. |
| CTA merge through the second rendezvous | Gather the current tile's partials, merge them with warp shuffles, then publish totals in the same scratch. Keep the FP32 add values for the output, weights, output addressing, and row totals or merge temporaries live. |
| Final statistic read through store | Acquire the current tile's totals, form the inverse RMS, apply weight and scale, then convert and store the output. Retain the owned add fragment, weights, row scale, and output addressing only as their consumers require them. |

- **Spill response** — If the cap is missed or spill sectors appear, shorten address and predicate lifetimes, then release or reschedule unused weight and conversion temporaries within the stated segments. Persistent spills or a changed handoff order falsify the contract and go back to meta for a ruling before closure.
- **Starting compilation settings** — The measured settings are in the Worked Example. The pipeline stage setting is a starting value.

### M0-gate — Gate checklist

- [ ] **Entry prerequisite — whole-machine smoke.** Confirm that each official workload has a synchronized compile-and-launch certificate on the delivered source. The recorded full-group scoped probe is eligible for this source. Repeat the smoke when the tested source differs from the delivery.
- [ ] **Correctness** [VERIFY: correctness] — File the frozen card's PASS for the complete group on its own `M0-gate` row. The first-green D0.1 KEEP can supply a same-tree whole-machine reading after the smoke and conformance checks are recorded. Record the device geomean against §0. M0 closure is governed by correctness and topology.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — [MEASURED, current-run signature in Worked Example] Require `kernel_count = 1` and exactly one device launch per invocation, the scoped grid and block from the Worked Example, the observed static and dynamic shared footprint, and `spill_ld_sectors = 0` and `spill_st_sectors = 0` for both routes. Use workload-scoped NCU or compiled resource metadata plus the synchronized launch probe for coverage beyond the automatic representative. Use the register bounds in the Worked Example [ESTIMATE, B200 residency budget]. An extra launch, mismatched ownership geometry, extra scratch, or spilling makes this line fail even if correctness passes. Keep issue-order disassembly as supporting evidence with the probe.

| Gate ruling | Required record |
|---|---|
| PASS | One line per check with its observed result and `[MEASURED, job N]` or the measured probe evidence. |
| DEFERRED | A deferrable metric requires same-envelope reachability evidence, measured local attempts showing no response with an explanation, and a named later gate with a controlling change and a falsification test. Correctness and topology completion are rigid. This milestone defines no receiving gate. |
| INFEASIBLE | Record the metric-by-metric comparison and apply the reachability rule in §6. Every deferred obligation needs a final ruling. |
| N/A | Remove a check when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] Official submission 106670 had a runtime error on the workload identified in the Worked Example. The report has no error detail. The current local smoke and compile evidence applies to the D0.1 tree.

## 5. Global correctness / performance gate

| Signal | Criterion |
|---|---|
| Correctness | Every frozen workload passes the card's shape, dtype, sanity, and numerical checks. The frozen SOL default matched fraction is at least 0.99 within `1e-2 + 1e-2 × abs(ref)` [MEASURED, frozen harness constants in `eval/leaderboard.py`]. |
| Topology | Close the separate M0 gate after smoke, the launch and resource footprint, and the whole-group PASS. Resolve a topology mismatch before closure. |
| Timing | Use the full-group geometric mean on §0's device window. Compare timings on the same basis. Use official full-coverage B200 evaluation for SOL comparisons. |

## 6. Rules

- Deliver any dependency-respecting bundle and keep the gate row separate. During build, compile and probe before whole-machine acceptance. After first green, measure every code-changing delivery once. A notes-only gate can reuse the eligible same-tree KEEP reading. Bundle IDs are joined by `+` and their ledger row states their shared knobs and budgets. Associate a failed bundle with its composite ID and isolate individual causes on retry.
- Smoke-test newly mounted high-risk runtime mechanisms individually. If a bundle fails twice in a row, unbundle it before retrying. A temporary form requires a `[PLACEHOLDER: <id> → <real form>]` ledger entry and a `[RESTORED: <id>]` entry before gate closure.
- Revert clear regressions outside noise. [ESTIMATE, template A.6] Treat differences around ±1% as noise. Mark measurements with their jobs or artifacts and mark analytical predictions `[ESTIMATE]` with their basis. Freeze the signature and resource topology on M0 PASS.
- Read the delivered `kernel.py`, the frozen card under `eval/`, `window.toml`, allowed `prior/` files, and `hw_kb/`. Preserve applicable source licenses and notices. Oracle sources, teacher-only sources, and reference implementation paths in `ref_source_paths` are forbidden. Public references may inform original work. The harness rejects frozen-card edits and forbidden source access, and disallows online code in the milestone, KB, or probes. Keep kernel implementation bodies out of the milestone.
- Evaluate reachability metric by metric before ruling INFEASIBLE. The driver stops through diagnosis `cause_class: INFEASIBLE` only with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy threshold from template A.6]. A reference meeting the metric in the same resource envelope supports repair or evidenced deferral.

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

- Frozen card parameters are \(H=2048\) and \(\varepsilon=10^{-6}\). D0.1 selects the small route through batch 79. The workload, tile, replication and tail values below describe the first-green source `df30174a65d6a92e87654f2364cbf3288af00219`. The small CTA works on one full row per replica. The large CTA owns two full-width rows, with the odd tail predicated. The starting `num_stages` is 1 in both routes [MEASURED, compiled SM103 metadata].
- [MEASURED, job 1795804271 and `student/status.jsonl`] The same D0.1 source passed the frozen group locally at 0.0056 ms device geomean. [MEASURED, job 1795804343] Its representative launch signature agrees with the scoped probe below.
- [MEASURED, current-run GB300 probe] The frozen card entry ran its NCU window with one synchronized invocation per workload at SM 1500 / memory 3996 MHz and `FK_TARGET_SMS=148`. Raw evidence is in `/tmp/rsi-fb-001-181733-topology.aGrG5u/` (`probe.log`, `wl*.csv`, and the corresponding SM103 cubins and `nvdisasm` GPR listings under `cache/`). Each row completed exactly one launch with zero local load/store sectors, zero tensor-pipe activity, and 0 static + 32 dynamic shared bytes per CTA. The compiled metadata reports zero TMEM. Allocated registers in the table are observations.

| Workload | Batch rows | Board `T_b`, ms [MEASURED, card] | Tile rows × columns | Replicas per row | Grid CTAs [MEASURED] | Threads per CTA [MEASURED] | Registers per thread [MEASURED] |
|---|---:|---:|---:|---:|---:|---:|---:|
| wl0 | 6 | 0.003280 | 1 × 2048 | 4 | 24 | 256 | 26 |
| wl1 | 1 | 0.003264 | 1 × 2048 | 8 | 8 | 256 | 26 |
| wl2 | 34 | 0.0031995 | 1 × 2048 | 4 | 136 | 256 | 26 |
| wl3 | 79 | 0.003072 | 1 × 2048 | 1 | 79 | 256 | 28 |
| wl4, full tiles | 16254 | 0.0385445 | 2 × 2048 | 1 | 8127 | 128 | 56 |
| wl5, odd tail | 12383 | 0.0318875 | 2 × 2048 | 1 | 6192 | 128 | 56 |
| wl6 | 64 | 0.002976 | 1 × 2048 | 2 | 128 | 256 | 26 |

| Segmented live GPR upper bound per thread [MEASURED, SM103 disassembly] | Load and accumulate | CTA merge | Final statistic and store |
|---|---:|---:|---:|
| Small, maximum across specializations | 22 | 22 | 22 |
| Large, full tiles | 54 | 51 | 52 |
| Large, odd tail | 53 | 51 | 52 |

- [MEASURED, SM103 cubins] The shared allocation holds 8 FP32 warp partials for the small row, or 4 per row for 2 large rows. Scalar `STS`/`LDS` exchanges reuse the first partial slot in each row for the total. Each route has 2 CTA rendezvous. The table's segment caps count all live lane GPRs, providing conservative ceilings for the non-accumulator subset.
- [ESTIMATE, B200 caps in `prior/HARDWARE.md` and observed allocation] Use `regs_per_thread <= 32` at 8 warps and `regs_per_thread <= 64` at 4 warps for this M0 footprint. Either cap budgets at most 8,192 registers per CTA and 65,536 for 8 concurrent CTAs. Eight small CTAs account for 2,048 threads and 64 warps. Eight large CTAs account for 1,024 threads and 32 warps. Both use only 256 bytes of dynamic CTA scratch across that cohort before allocation rounding, with zero TMEM and no native workspace. The large grid is ordinary multiwave scheduling. The largest input/output BF16 footprint is 199,733,248 bytes [ESTIMATE, `2 × (3BH + H)`], with the harness memory cap and runtime headroom enforced separately.
- [MEASURED, offline SM100 compile, probe directory `sm100.log` and cubins] All six official specializations compiled with 32 dynamic shared bytes in Triton metadata, zero TMEM and zero stack/local allocation in the cubin. The probe establishes compilation on the local toolchain. Official execution on B200 remains to be measured for this source.
- [MEASURED, `prior/B200_CAMPAIGN.json`] The prior official runtime error on workload UUID `1602b8db-16e2-4d3f-b63d-68d4ee32e2cc` maps to `wl6`. Its current route passed locally with the footprint above. The best full-coverage official seed is submission 106232 at SOL 0.615563 and the recorded public leader is 0.721444.
