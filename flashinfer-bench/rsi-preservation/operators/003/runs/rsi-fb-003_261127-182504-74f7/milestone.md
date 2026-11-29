# rsi-fb-003 milestone

## 0. Problem statement and target

target_ms: 0.0022762462
target_window: device

- Operator: fused add and row-wise RMSNorm with a destination-passing output. The fixed workload group is in Worked Example.
- Timing reference: [MEASURED, official B200 board] `arch_baseline.json` records SOL-ExecBench's scoring baseline `T_b` at 0.012032396474720137 ms, the geometric mean of the frozen group in the CUPTI device window. The explicit task target above uses that window [ESTIMATE, configured target from `task.toml`]. The board score and the RSI timing threshold are separate measurements.
- Architecture control: [MEASURED, B200 submission 106583] the active `kernel.py` matches the recorded source hash, timed the full group and scored 0.678822 SOL. [MEASURED, B200 submission 104626] the board leader scored 0.863498 SOL. Sources are `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`. The seed is the launch control. The declared `T_b` remains the timing reference.
- Hardware: use the official SM100 target and local SM103 development build under `prior/HARDWARE.md`. [ESTIMATE, resource ceilings from that profile] enforce 48 KiB default and 227 KiB opt-in shared memory per CTA, 228 KiB per SM, 65,536 registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, portable clusters of up to 8 CTAs, 512 TMEM columns per SM and 180,000,000,000 HBM bytes including harness and native allocations. Derive device capability at runtime. Where a launch or workspace depends on the SM count, use `FK_TARGET_SMS` clamped to the queried count, with the queried count as the default. [ESTIMATE, hardware profile] the local override is 148 SMs.

## 1. Problem contract (Math Spec)

- Interface: `run(hidden_states, residual, weight, output)`, with contiguous row-major `hidden_states`, `residual` and caller-provided `output` of shape `[B, H]`, and contiguous `weight` of shape `[H]`. All tensors are BF16. Write only `output`.
- Definition: form `x[b,h] = float32(hidden_states[b,h]) + float32(residual[b,h])`. Compute `r[b] = rsqrt(mean_h(x[b,h]^2) + epsilon)` with FP32 arithmetic and a full-row mean. Store `BF16((x[b,h] * r[b]) * float32(weight[h]))`. The card supplies epsilon in Worked Example.
- Golden reference and judge: the definition in `eval/leaderboard/problem.json` and the frozen SOL-ExecBench checks in `eval/leaderboard.py`.

## 2. Decision DAG + phase order

| Phase | Decision and dependency | Closing gate |
| --- | --- | --- |
| M0 — Establish the seed's launch contract | `D0.1` is the root and uses the active seed as the control. | `M0-gate` |
| M0 — Establish the seed's launch contract | `D0.2` records the seed's CTA reduction exchange and depends on `D0.1`. | `M0-gate` |

## 3. Decision details

### M0 — Establish the seed's launch contract

#### D0.1 Isolate the failed workload against the confirmed seed

- **Action** — Establish the confirmed seed's fused-row launch as the control and isolate the failed workload with a synchronized launch probe at its real shape.
- **Purpose** — Locate the first divergent operation in the failed workload's launch path and verify that each speed variant still builds and launches through a valid SM100 path.
- **Trigger condition** — The campaign has a completed seed with full coverage and its latest trial reports a runtime error on one workload. Use the exact failed source if available within the permitted campaign inputs. Otherwise record the seed's launch fingerprint and compare the next independently tested candidate against it. Use the same card inputs and stream semantics in each probe, run the arms in fresh processes, and distinguish compilation, module load, launch and stream synchronization in the job output. Compare runtime target, pointer alignment, selected entry, grid, block, dynamic shared memory and cluster shape and attributes. Reapply one differing launch setting per replay when the failing variant can be reproduced. Record the first failing operation or the last completed step and leave crash attribution open if the failure remains unobserved.
- **Cost** — One focused paired smoke is the starting evidence [ESTIMATE, probe plan]. Isolating the launch adds probe and compilation work. The existing seed serves as the executable control. Keep diagnostic instrumentation in the probe, outside the timed path. Check compiled resource metadata where available and cross-check the actual exported route by compiling for SM100, including the unaligned route. GB300 launches exercise SM103. Official B200 coverage is the runtime confirmation for each exact exported candidate.
- **Depends on** — none.

**Seed topology and verification** [VERIFY: correctness]

- Algorithm contract: each launch fuses the input sum, FP32 full-row statistics and weighted BF16 output. Replicated CTAs compute the same row statistic and write disjoint output stripes. The unaligned route also uses a fused row operation. All intermediates remain inside the launch, with no inter-kernel ABI or workspace.
- Resource topology: aligned CTAs keep the row sums and output slice values live through the RMS reduction, exchange warp partials through CTA-local shared memory, and write outputs after the reduction. The shared-memory inventory is one FP32 partial per warp [ESTIMATE, native seed source]; warp leaders write and CTA threads read the partials after CTA synchronization. The launch has no dynamic shared memory, MMA or TMEM [ESTIMATE, seed source]. The intermediate consumption-path ledger for MMA-to-MMA tensors is empty. The CTA collective uses the same worker role throughout [SYNC: none] [GATHER: none] [PHASE: none].
- Residency rule: count registers, static and dynamic shared memory, threads, warps and any cluster allocation together against the B200 envelope. Apply the strictest compiled limit and record the bounds selected for each tested launch. Inspect spills and resource metadata when available. Worked Example gives the focused probe's expected launch footprint.
- Delivery: record the probe evidence under `notes/` as the D0.1 delivery. For independent speed variants authorized by later decisions, preserve the confirmed seed, use a distinct correctness-tested commit per variant, and require exact-source official B200 correctness and complete timing coverage before ranking or promoting it. Use the campaign's pending and recent variants to avoid duplicates. B300 supplies correctness, compilation and launch evidence. Official B200 coverage and SOL determine promotion.

#### D0.2 Record the seed's CTA reduction exchange [VERIFY: correctness]

- **Action** — Record each CTA reduction shared-memory buffer's write and read instruction families from the confirmed seed's compiled SASS.
- **Purpose** — Distinguish the aligned entries' vectorized partial reads from the alternate entry's scalar partial exchange and row-total broadcast.
- **Trigger condition** — Once the seed's launch routes are identified, inspect the cubin for every seed entry on the SM100 export target and the cubins exercised by the synchronized GB300 smoke. Associate each access with its buffer by tracing the shared address and the CTA barrier between producer and consumer. Record the seed source hash, compiled target, entry, access families and buffer reuse in the probe evidence under `notes/`.
- **Cost** — Compilation, disassembly and synchronized smoke [ESTIMATE, probe plan]. The native entries use static warp-partial storage. The alternate entry reuses its dynamic warp-partial storage for the row total. The measured scratch and synchronization footprint is in Worked Example.
- **Depends on** — ⇐ D0.1.

| Seed entry and buffer | Write family | Read family | Exchange |
| --- | --- | --- | --- |
| `split_four`, `split_two` — FP32 warp partials, one static buffer per CTA | Predicated scalar `STS` from warp leaders | Vector `LDS.128` and `LDS.64` | CTA threads read the partials after a CTA barrier. |
| `whole_row` — FP32 warp partials, one static buffer per CTA | Predicated scalar `STS` from warp leaders | Vector `LDS.128` | CTA threads read the partials after a CTA barrier. |
| `_unaligned_row` — FP32 reduction scratch, one dynamic buffer per CTA | Predicated scalar `STS` for the warp partials, then predicated scalar `STS` for the row total in the first slot | Predicated scalar `LDS` for partials, then scalar `LDS` for the row-total broadcast | Each producer/consumer pair is separated by a CTA barrier. The two exchanges share the allocation. |

[MEASURED, SM100 seed cubin disassembly, local run 1795807587] Worked Example records the opcode sites and storage readings. The probe report carries the SASS transcription. An unattributed shared reduction access or an exchange with a missing producer or consumer leaves verification open.

#### M0 Gate (`M0-gate`)

- [ ] Whole-machine smoke certificate. Before submitting the gate row, obtain a passing probe that lowers and synchronizes every delivered kernel route at real card shapes, including the failed workload and an alignment case exercising the alternate route. The numeric judge runs at the gate.
- [ ] Correctness [VERIFY: correctness]. Pass the frozen local SOL-ExecBench judge on the complete group.
- [ ] Mechanism-verification line [VERIFY: correctness]. A focused GPU probe must complete the launch and stream synchronization and report the launch fingerprint for the failed-workload case. On the seed, the observed entry, grid, block and attributes must match the source-derived footprint in Worked Example [ESTIMATE, seed source]. Compare the exported SM100 build and runtime target for the tested candidate with that control, recording any deliberate delta. A mismatching seed footprint, build error or failed synchronized launch leaves this line open. The recorded full-group B200 verdict for the matching seed is the official control [MEASURED, B200 submission 106583]. This run has no reference NCU signature. Use compiler and launch probe evidence directly.
- [ ] CTA reduction exchange [VERIFY: correctness]. Require a passing seed probe with synchronized GB300 launches and a complete per-buffer producer and consumer report for every compiled seed entry, including the SM100 export and alternate alignment route. Record instruction families in the decision evidence.

**Gate rulings** — PASS records one line with its measured job evidence. N/A removes a line only if structural inapplicability is discovered at runtime. DEFERRED requires a measured reference pass within the same resource envelope, measured local non-response with an explanation, and a named receiving gate and mechanism with a falsification test. Correctness and structural completion are rigid. Resolve every deferred line by the final gate. INFEASIBLE follows §6. A correctness or timing PASS alone cannot close a missed mechanism line.

## 4. Known dead ends

| Evidence | Ruling |
| --- | --- |
| [MEASURED, B200 submission 106685] The recent variant in `prior/B200_CAMPAIGN.json` timed 7/8 and reported 0.549072 SOL with a single `RUNTIME_ERROR` and an empty detail field. | The exact source is a partial-coverage result. The failure stage and cause remain open. |
| Run log, iteration 0 | The student stopped before evaluation because the milestone was missing. The run produced zero measured attempts or ruled-out levers. |

## 5. Global correctness / performance gate

- Correctness: run the unchanged card on the full group. Match shape and BF16 dtype, satisfy finite-output and nonzero sanity checks, and apply the workload's existing SOL tolerances each round. [ESTIMATE, criterion from the frozen card defaults] `|d| <= 0.01 + 0.01 * |ref|` for at least 0.99 of elements, subject to the card's workload tolerance resolution.
- Timing: retain the frozen inputs, locked clocks, cache flushing and per-call CUPTI span. Compare the complete-group device-time geomean to the configured threshold in §0. The M0 gate closes on smoke, correctness and mechanism verification.
- Official acceptance: require a passing timed result for every card workload on each exact B200 speed-variant source. Compare full-coverage SOL against the official seed and leader in §0. An error or missing timing leaves that variant ineligible for promotion.

## 6. Rules

- Follow the decision DAG. Freeze the interface and resource topology at M0. Deliver decisions at any allowed granularity and file the closing gate as its own ledger row. Build-phase commits are NEUTRAL and use compile and probe evidence. After first green, record one whole-machine reading per change or reuse the same-tree reading when the driver permits it. Record each bundle's shared budgets and joined decision IDs. Keep improvements beyond noise and revert regressions under the driver's ratchet.
- Smoke each newly mounted launch-sensitive mechanism separately. If the same whole-machine bundle fails twice, unbundle it before retrying. Record any temporary downgrade with `[PLACEHOLDER: <decision> → <real form>]` and its restoration with `[RESTORED: <decision>]` before closing the gate.
- Label readings `[MEASURED, job or submission]` and predictions `[ESTIMATE]` with their basis. Use the frozen board baseline and timing window for timing comparisons.
- Allowed sources are the active workspace kernel and read-only card, this milestone, the supplied `prior/` files, the hardware KB and permitted DSL documentation. Follow the recorded license before copying any prior code. Other branches, the oracle, and equivalent reference source outside the permitted paths are forbidden. Public sources may inform decisions. Copying public code into the milestone, KB or probes, copying an implementation body into the milestone, and changing grader inputs or integrity checks void the delivery; enforce the card and provenance checks.
- INFEASIBLE requires a metric-by-metric reference comparison and a measured or analytic resource-floor argument. Report through the meta diagnosis stop channel and apply its reachability rule.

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

- Card constants [ESTIMATE, contract from `eval/leaderboard/problem.json`]: `H = 7168`, `epsilon = 1e-6`. The eight batches in card order are `wl0=7`, `wl1=1`, `wl2=32`, `wl3=18`, `wl4=539`, `wl5=14521`, `wl6=11949`, `wl7=64`.
- Focused case [MEASURED, official B200 campaign]: `wl2` is batch 32, UUID `042aaf83-e452-482a-844f-0267918beaf2`. It timed in submission 106583 (8/8), and submission 106685 failed on this case (7/8).
- Expected aligned `wl2` control fingerprint [ESTIMATE, `prior/submission.py`]: pointers aligned to 32 bytes select `split_four` through `cuLaunchKernelEx`. Grid `(32,4,1)`, block `(448,1,1)`, dynamic shared memory 0, cluster `(1,1,1)` and load-balancing scheduling preference. This is 128 CTAs with 14 warps each and 56 bytes of nominal warp-partial storage per CTA before compiler allocation. The output has four disjoint stripes of 1792 elements per row. The SM100 build must use the queried target in the native compilation path. [ESTIMATE, seed source] the unaligned route selects the masked Triton row launch with 8 warps.

- Seed CTA reduction exchange [MEASURED, local run 1795807587]. `cuobjdump` 13.1 disassembled the native SM100 cubin from NVRTC 12.9 and the alternate SM100a cubin from Triton 3.6.0 for the source hash recorded under submission 106583 in `prior/B200_CAMPAIGN.json`. [MEASURED, locked GB300 runner, 2026-11-27 19:29 UTC] The captured SM103 and SM103a launch cubins had the same access families and instruction sites. All aligned card workloads and the unaligned focused case synchronized successfully. Shared storage below is the reduction's logical scratch per CTA. PCs identify the measured instruction sites.

| Entry | Logical scratch | Write PC | CTA barrier PC | Read PC and family |
| --- | --- | --- | --- | --- |
| `split_four`, `split_two` | 56 B static | `0x570` | `0x580` | `LDS.128` at `0x590`, `0x5a0`, `0x5b0` and `LDS.64` at `0x5c0` |
| `whole_row` | 28 B static | `0x8e0` | `0x8f0` | `0x910`, `0x920` `LDS.128` |
| `_unaligned_row` partials | 32 B dynamic | `0x1330` | `0x1520` | `0x1550` scalar `LDS` |
| `_unaligned_row` row total | First FP32 slot of the same 32 B | `0x15e0` | `0x15f0` | `0x1600` scalar `LDS` |
