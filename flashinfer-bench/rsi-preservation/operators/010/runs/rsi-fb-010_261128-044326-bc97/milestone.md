# rsi-fb-010 milestone

## 0. Problem statement and target

- **Operator** — Destination-passing dense FP16 matrix multiplication. The fixed workload group is in Worked Example.
- **Reference** — The card's `torch.matmul(A, B.T)` is the correctness reference. The official B200 scoring baseline is the group geometric mean of the board's `T_b` clocks. Run the unmodified card through `gpu_entry.sh` and `eval/bench.py`. The workload profiler entry is `eval/ncu_run.py`.
- **Timing and target** — [MEASURED, B200 board] The baseline is 0.021029905 ms in `arch_baseline.json`. The target is the geometric mean of the matching board SOL clocks in `eval/leaderboard/problem.json` for the device window configured in `loop.toml`. [ESTIMATE] Dividing the baseline by the device target gives the equivalent throughput ratio of about 2.380×. The official promotion criterion is [MEASURED, campaign leader] 1.000000 SOL with full timed coverage.

target_ms: 0.0088362181
target_window: device

- **Hardware envelope** — [ESTIMATE, configured B200 limits] Target SM100/SM100a with 148 SMs and normalize capacity per operation and precision to B200 = 1.0. Use GB300 SM103 for local correctness and launch diagnostics. Budget 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB shared memory and 65,536 32-bit registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. The portable cluster limit is 8 CTAs, with up to 16 requiring explicit SM100 support and opt-in. Count concurrent TMEM allocations within 512 columns (256 KiB) per SM at the target allocation granularity. Count inputs, outputs, card and framework allocations, and native workspaces within 180,000,000,000 HBM bytes with runtime headroom. Use the strictest effective residency limit from all resources.
- **Compute ceiling** — [ESTIMATE, B200 dense FP16 capacity cited in diagnosis] Model at most 2.25 PFLOP/s for this instruction path. Use the card's clock and device-window protocol.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Contract |
| --- | --- | --- |
| A | M × K | FP16, read-only, addressing follows its strides |
| B | N × K | FP16, read-only, addressing follows its strides |
| C | M × N | FP16, written to the caller's destination using its strides |

- `run(A, B, C)` writes each logical output element as the FP16 conversion of the FP32-accumulated sum of `A[i,k] × B[j,k]` over the reduction axis. Preserve the input tensors and the card's destination ABI.

## 2. Decision DAG + phase order

| Phase | Order | Goal |
| --- | --- | --- |
| M0 | D0.1 → M0-gate | Deliver a runnable seed-based dispatch with the wide output-path hypothesis isolated and launch coverage checked. |

- **Baseline evidence** — The official timing anchor is §0. The checked-in seed is the architecture comparison for the output-path probe. Its official failure and the latest completed trial define the reproduction cases in Worked Example. The run has no B200 reference counter signature and `loop.toml` disables NCU collection. Use matched SM100 compiler records and a certified smoke and coverage probe for mechanism evidence.

## 3. Decision details

### M0 — Dispatch, output path, and launch coverage

#### D0.1 — Direct masked output for the long wide persistent route

- **Action** — In the selected wide persistent regime, write the converted accumulator directly to the caller's destination with bounds-masked global stores in place of the shared output tile and TMA store. [VERIFY: correctness]
- **Purpose** — Test whether removing output staging and its store synchronization restores the failed wide launch while preserving the seed's input feed, MMA and accumulator depth. [ESTIMATE] This is a launch-coverage hypothesis prompted by official B200 submissions 107431 and 107852, with evidence in Worked Example.
- **Trigger condition** — Use the seed's descriptor eligibility and wide tile regime, then select workers with a peak tile count greater than twice the seed's accumulator depth. Derive peak tiles per worker from the output tile count and capped grid. Use the same seed dispatch for the other cases, including the stride-aware route.
- **Cost** — [ESTIMATE] One FP16 output tile of explicit shared staging is removed per selected CTA. Direct stores may increase epilogue register pressure, spill or lose store overlap. Account for compiled shared memory including padding and metadata, register allocation including spill, and TMEM under concurrent residency. Preserve the seed's tile, input descriptors and stages, accumulator slots, warp roles, grid, and precision when comparing output paths.
- **Depends on** — Root, using the checked-in seed and card contract.

**Resource topology and dispatch**

- Keep the default one-kernel-per-nonempty-call flow. The seed uses stride-aware masked GEMM for descriptor-ineligible tensors, a direct row reduction for the eligible single-row case, and persistent MMA otherwise. Capping persistent work uses the minimum of the output tile count, the queried SM count, and the positive `FK_TARGET_SMS` cap when supplied. Use the queried count when the override is absent. The local cap is the B200 SM count. The inter-kernel and MMA-to-MMA intermediate ledgers are empty.
- [GATHER: none] Tensor coordinates are affine. [PHASE: none] The persistent path has one MMA consumer role. [SYNC: mbarrier-pipeline] Preserve the seed's cross-role operand pipeline and accumulator ownership. The seed-source inventory below establishes the starting paths. Confirm actual footprints in the compiler and probe records.

| CTA resource | Access path and ownership | Wait target and live set |
| --- | --- | --- |
| Shared A and B operand stages | TMA fills stage pairs for descriptor-backed MMA reads. The producer and MMA consumer exchange stage ownership. | The MMA waits for both operands of the current reduction beat. The producer reuses a stage once its previous occupant has been consumed, and can fill available stages while the MMA consumes earlier ones. Live data are the paired FP16 stage tiles and their barrier state. |
| Persistent FP32 TMEM slots | The MMA consumer produces one tile per slot and the epilogue reads it for FP16 output. | The epilogue waits for the current tile's last MMA. The MMA waits for release of the previous occupant of its next slot. Bound the concurrent slot allocation, and retire the epilogue's FP32 register values at conversion. |
| Shared output tile on the seed store path | Epilogue registers write the FP16 tile into CTA shared memory for TMA output. The selected direct-store branch removes that tile and its store wait. | The seed shares one output tile across successive writes and waits for the previous TMA store before reusing it. On the selected branch the FP16 fragment lives through the direct store, and a slot can be released once its TMEM reads have retired. Validate the branch's register and spill footprint with the selected compiler configuration. |

**Build self-check**

- Confirm the seed digest and reproduce the official failure case and both controls in Worked Example through the original call path, including the card's timed destination setup. Capture observed strides and alignment, route, grid, compiler and runtime versions, and the first failing stage if one occurs. Cross-compile the exact seed and candidate specializations for SM100a. Compare launch threads, static and dynamic shared memory including the opt-in, allocated TMEM columns, registers and spill where exposed. Use the resource limits in §0 for local launch choices.
- Compare seed and candidate with synchronized GB300 launches for the focused cases before running full-group smoke. For the selected route, include repeated work across accumulator slot reuse and a masked-tail case in a focused probe. Compare with the card reference to expose missed writes. Mount each new launch-risk mechanism individually and smoke it before proceeding. Record the candidate's official B200 coverage as the verdict on the launch hypothesis.

#### M0-gate — Gate checklist

1. **Entry prerequisite** — A certified whole-machine smoke probe on the delivered tree lowers and completes synchronized launches at real shapes for every card workload through the ordinary call path. Record the focused failed-workload and control launches first. Exercise the representative stride-aware route in a separate focused check.
2. **Correctness** [VERIFY: correctness] — The separate gate row must report full-group PASS under §5. Verify output coverage on the selected persistent path across slot reuse, including a masked tail.
3. **Architecture conformance** — The launch probe confirms the seed's one-kernel dispatch, the capped persistent grid, and the expected selected branch. The SM100 compiler report confirms the intended FP16 tensor instruction path and FP32 accumulator storage. Check the observed footprint against §0 with all concurrent allocations.
4. **Mechanism-verification line** — A certified matched seed/candidate probe must identify the direct masked output route and observe successful repeat launches with complete output coverage. [ESTIMATE] In the matched SM100 resource and lowering reports, the explicit output staging decreases by one FP16 output tile, the selected path issues no output TMA store, and the seed operand stages and accumulator slots remain in use. Worked Example gives the seed-anchored resource delta. Record static lowering as report evidence.
5. **Sync attribution** [VERIFY: ncu-direct] — Where collected, report `stall_barrier` and `tensor_pct` for diagnosing input handoff and overlap. The B200 reference has no matching profile. The certified synchronized coverage and resource probe supplies the mandatory mechanism evidence in this run.

| Ruling | Disposition |
| --- | --- |
| PASS | Record one line with the criterion and its [MEASURED, job] observation. Close only with correctness, architecture and mechanism evidence. |
| N/A | Remove only a line whose structural inapplicability is discovered at runtime. |
| DEFERRED | Require same-envelope measured reference reachability, measured nonresponse of local levers with a mechanism explanation, and a named receiving milestone with a falsification condition. Resolve all deferrals at the last structural gate. Correctness and structural completion are rigid. |
| INFEASIBLE | Record the metric-by-metric reference comparison and counter-proof required by §6. |

## 4. Known dead ends

- The run stopped before its first evaluation because the milestone file was missing. There are no current-run student correctness or performance verdicts to harvest. Worked Example records prior B200 trial outcomes used to choose coverage checks.

## 5. Global correctness / performance gate

- **Correctness and integrity** — Apply the unmodified card judge to the full group with its workload tolerance settings. [ESTIMATE, card defaults] The absolute and relative tolerances are each 0.01 and the required matched fraction is 0.99, with the card's shape, dtype, nonfinite and degenerate-output checks in force.
- **Coverage and ranking** — Promote only a full-coverage official B200 candidate, ranked by official SOL. The D0.1 coverage hypothesis fails if the selected workload still errors or any previously timed workload drops out on B200. Missing local launch or correctness coverage, or a compiled resource limit violation, rules out the candidate before official evaluation. M0 has no absolute timing line.
- **Diagnostic health** — A launch or synchronization error routes to descriptor and resource checks, then stage and slot ownership. A value error routes to row and column masks, destination strides, accumulator reuse, and the final FP16 conversion. Use GB300 data for diagnosis and official B200 readings for performance ranking.

## 6. Rules

- **Delivery** — Keep the gate row separate from source delivery. During build, check compilation and focused probes and retain the NEUTRAL checkpoint. After first correctness PASS, use the driver's whole-machine evaluation per commit. Report each measured commit with its source. If a bundle is used, join its decision IDs with `+`, state shared budgets and knobs, and record and attribute one reading to the bundle. Revert clear independent regressions beyond measurement noise. A companion group's performance account belongs to its end and the closing gate.
- **Failure response** — If the same bundle fails whole-machine twice in a row, unbundle it before another submission. If using a temporary conservative form after that trigger, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` when restored after first green. Clear the ledger before submitting the gate. Freeze the M0 signature and topology at acceptance.
- **Evidence** — Label observed numbers [MEASURED] with their job or official source. Label projections [ESTIMATE] with the source bounds or derivation. Use campaign history to select a distinct trial and retain the strongest confirmed seed while coverage is repaired.
- **Source access** — Read the current card and checked-in seed, permitted `prior/` files, and the hardware KB. Apply the source licences before reusing code. Oracle implementations, restricted trees, and public implementation bodies are forbidden in the milestone and probes. Public mechanism research may be paraphrased and hardware-interface recipes go through KB certification. The driver rejects source-boundary or integrity violations. Preserve the official judge, inputs, workload list, and timing protocol.
- **INFEASIBLE** — Give a metric-by-metric reference comparison and the measured reachability counter-proof before asking the driver to stop. Use the meta diagnosis `cause_class: INFEASIBLE` only when reachability is BLOCKED and the floor exceeds the target by the configured margin.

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

- **Fixed card scope** [ESTIMATE, card metadata] — FP16 inputs and destination, N=6144 and K=4096. The rows below are in card order.

| Workloads | M |
| --- | --- |
| wl0–wl14 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144 |
| wl15–wl29 | 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- **Seed identity** [MEASURED, local SHA-256 and campaign record] — `kernel.py` and `prior/submission.py` both match submission 107431 at `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`.

| Official B200 result [MEASURED, `prior/B200_CAMPAIGN.json`] | D0.1 use |
| --- | --- |
| 107431, partial SOL 0.396165, 42/43 timed | Primary reproduction is `wl40`, M=8192, UUID `33a78bbf-0071-43b4-874b-60aee52b5f08`, with `RUNTIME_ERROR`. |
| 107852, partial SOL 0.386125, 41/43 timed, latest completed | The one-slot wide candidate timed `wl40`. It errored on `wl7`, M=200, UUID `39b0275d-3832-4e0c-857e-23f93b4a49cd`, and `wl18`, M=112, UUID `973e9b89-5cb2-4bf7-921d-5aa195cd483e`. Reproduce both as controls on the seed and the direct-store candidate. |
| 107603 and 107744, incomplete coverage | Those trials dispatched `wl40` to the existing row-masked GEMM. The current trial keeps the wide persistent MMA path and changes its output path. |

- **Control resource record** [MEASURED, diagnosis SM100a compile-only] — All three seed specializations lower to `tcgen05.mma.cta_group::1.kind::f16` with FP32 accumulation and FP16 output. The contiguous reproduction observed strides A/B=(4096,1) and C=(6144,1), with 16-byte-aligned bases. Confirm real card buffers in launches. The official errors have no exception detail.

| Case | Seed compiled shared bytes | Seed TMEM columns |
| --- | ---: | ---: |
| wl40, M=8192 | 213,092 | 512 |
| wl7, M=200 | 229,476 | 256 |
| wl18, M=112 | 213,084 | 128 |

- **Seed routes** [ESTIMATE, starting values read from the checked-in seed] — Descriptor eligibility requires contiguous A, B and C with 16-byte-aligned bases. The mask and stride-aware route uses a 32×64×64 tile, 4 warps and 3 stages. The eligible single-row route assigns 4 output columns to a CTA with 8 warps. Persistent configurations use the following starting values.

| Descriptor-eligible M | M × N × K tile | Operand stages | Swapped MMA | Accumulator slots | Launch warps |
| --- | --- | ---: | --- | ---: | ---: |
| 2–16 | 16×64×256 | 3 | Yes | 1 | 4 |
| 17–32 | 32×64×256 | 3 | Yes | 1 | 4 |
| 33–64 | 64×64×256 | 3 | Yes | 1 | 4 |
| 65–128 | 128×64×128 | 4 | Yes | 1 | 4 |
| 129–192 | 64×128×128 | 4 | No | 2 | 4 |
| 2048 < M ≤ 2560 or M ≥ 4096 | 128×256×64 | 3 | No | 2 | 4 |
| Remaining M | 128×128×128 | 3 | No | 2 | 4 |

- **Dispatch scope** [ESTIMATE, seed tile grid and configured B200 SM cap] — With 148 workers, `wl40` has 64×24=1536 tiles and at most 11 tiles per worker. The other wide card cases have at most 3 and 4 tiles per worker at that cap. The predicate peak tiles per worker > `2 × 2 = 4` matches the previous campaign experiment's high-work scope and isolates `wl40` on this card. Use a focused wide tail probe that satisfies the same predicate to exercise the direct-store mask.
- **Output-path budget** [ESTIMATE, analytic from seed tile and B200 limits] — Removing the 128×256 FP16 output tile removes 65,536 B of explicit shared staging. Paired operand staging stays at `3 × (128 + 256) × 64 × 2 = 147,456 B` before padding and barriers. The two 128×256 FP32 slots still occupy 512 logical TMEM columns together. The operand staging and TMEM footprints each independently limit the starting wide layout to one resident CTA per SM. Verify the candidate's compiled footprint and register pressure. The launch benefit and official performance require B200 evaluation.
