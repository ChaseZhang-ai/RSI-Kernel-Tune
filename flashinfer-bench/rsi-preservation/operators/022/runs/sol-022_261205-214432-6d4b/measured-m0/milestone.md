# sol-022 milestone

## 0. Problem statement and target

- Operator: row-wise RMS normalization with a feature-wise scale and a destination-passing output. Workload scope and shape values are in Worked Example.
- Target hardware: NVIDIA B200 (SM100). Run in Triton and apply the B200 resource ceilings in `prior/HARDWARE.md` even on the local GB300/SM103 development device.
- Architecture timing reference for this run: SOL-ExecBench board scoring baseline `T_b`. [MEASURED] Device-window geometric mean `0.0059959335 ms` over the scored group, from `arch_baseline.json` (board archive). No separate library timing or reference NCU signature was archived. The definition reference in the card is the correctness oracle.
- The governor ledger supplies the stop threshold. The global gate requires correctness and a device-window geometric mean at or below this threshold over the same workload group and CUPTI kernel-span basis.

target_ms: 0.0007284171
target_window: device

## 1. Problem contract (Math Spec)

- Interface: `run(hidden_states, weight, output)`. For a row count \(B\) and feature width \(H\), the contiguous BF16 tensors are \(X[B,H]\), \(w[H]\) and caller-allocated \(Y[B,H]\). The call writes \(Y\) in place and preserves both inputs.
- Math: \(Y_{ij}=\operatorname{BF16}(X_{ij}\,s_i\,w_j)\), where \(s_i=\operatorname{rsqrt}(\epsilon+\sum_{k=0}^{H-1}X_{ik}^2/H)\). The feature weights are shared across rows. Squaring, accumulation, normalization and scaling use FP32, with BF16 rounding at the output. The fixed epsilon is specified in Worked Example.

## 2. Decision DAG + phase order

| Phase | Delivery order | Goal |
| --- | --- | --- |
| M0 | `D0.1` → `D0.2` → `M0-gate` | Establish and certify the fused row-owned architecture through the card's normal entry point. |

Baseline input: §0 supplies the timing anchor. The single-kernel and launch-geometry predicates in §3 are analytic consequences of the chosen M0 topology. This run has NCU disabled in `loop.toml`, so verify them with an actual launch trace and a GPU probe verdict.

## 3. Decision details

### D0.1 Fused CTA-owned row normalization

- Action: Deliver the fused Triton path through the existing DPS entry point with each complete row owned by one CTA, using the shape-regime dispatch in Worked Example.
- Purpose: Complete the reduction and writeback in the same launch with no global temporary or cross-CTA handoff. Use separate CTAs for short batches and amortize CTA overhead across independent rows for larger batches.
- Trigger condition: The build ledger has no M0 certificate. Use the existing `kernel.py` as the starting implementation and exercise every dispatch regime at a scored shape. Fix any lowering, launch, bounds or numerical conformance failure the checks expose before recording completion.
- Cost: The row fragment remains live through its FP32 reduction and through writeback. The CTA carries a row-scale value per live row, plus compiler-managed reduction state. Packing more rows raises the live set per CTA. A partially filled final CTA still uses a full tile, with row bounds applied to its activation loads and output stores.
- Depends on: None. This is the root decision.

**Resource-topology contract** [VERIFY: correctness] plus the launch probe in the gate.

- Each CTA takes a contiguous group of whole rows. Within it, the feature reduction and its scale are local to each row. The row fragment remains thread-local through the epilogue, with feature weights broadcast across rows. There is no staged operand ring, separate producer role or explicit shared-memory buffer. Compiler-managed scratch for CTA reductions is allowed. Register allocation is compiler-managed within the B200 envelope.
- Use a CTA-wide row reduction in the single-row regime and warp-local reductions for the packed regimes. The activation load precedes its reduction, and output scaling waits for that row's scalar. Independent rows need no cross-row exchange.
- Intermediate consumption-path ledger: There are no MMA intermediates, operand exchange buffers or tensor-memory allocations in this contract. Reduction state stays within its CTA.
- [SYNC: none] No cross-role supply handoff. [GATHER: none] Row and feature addresses are affine. [PHASE: none] There is no consumer warpgroup pipeline.
- Basis: The launch and tile settings below are transcribed as decisions from the on-disk starter. They are unverified on this student lineage.

### D0.2 Certify the scalar live-set contract

- Action: Complete D0.1’s topology contract by checking the fragments and peak live working set in each stage of every dispatch regime.
- Purpose: Distinguish the register cost of carrying fragments across stages from launch geometry and whole-kernel register allocation.
- Trigger condition: The fused entry point is runnable and the build ledger lacks a stage-by-regime liveness reading. Start from the measured SM100 starter readings in Worked Example as [ESTIMATE] candidate caps for the delivered GPU build.
- Cost: One probe covers every scored specialization, including masked packed tiles. If a cap is exceeded or a spill appears, first check for address and mask values carried past their last use, then for redundant converted fragments kept beyond their final consumer. If the measured excess persists, return the offending regime, stage and live fragments to meta.
- Depends on: ⇐ D0.1.

**Scalar issue sequence and segmented live-set budget** [VERIFY: correctness] plus the GPU probe verdict below.

| Stage boundary in the compiled schedule | Fragments that may coexist |
| --- | --- |
| Entry before the first activation square or fused square-accumulate | Row and feature addressing, tail predicates when present, loaded BF16 activations during conversion to FP32, and any feature weights already issued. |
| First square through the final row-scale reciprocal square root | Activations retained for writeback, FP32 squares and partial sums, reduction exchange temporaries and any row scales already produced. Live feature weights and address or tail state may overlap. The single-row regime uses CTA reduction scratch for warp partials. Packed regimes keep the reduction within each row’s warp. |
| After the final reciprocal square root through exit | Remaining activations, row scales, feature weights and any late weight-load state, FP32 products, packed BF16 outputs, and store addresses and tail predicates. The square and sum partials end at scale production. A converted output fragment’s FP32 source dies at its final pack use. |

- Count the per-stage maximum simultaneously live per-thread general-purpose register words. Include addresses and the scalar reduction chain in this count to give a conservative upper bound on the non-accumulator working set. Uniform registers, predicates and CTA scratch use separate resources.
- The activation must be available to start its square chain, and each row’s scale must be available before applying it. Feature-weight issue can overlap reduction or writeback. Treat these stages as accounting boundaries in the emitted schedule.

### M0-gate — first green

- [ ] Whole-machine smoke certificate. Use the GPU probe lane to call the delivered entry at every scored shape and synchronize. Every specialization must lower and complete its launch. Record the non-numerical smoke verdict as `PROBE PASS max_diff=n/a` with its job.
- [ ] Mechanism-verification line. Require a GPU probe PASS from a warmed, synchronized, isolated call to `run` at each scored shape. Count the call's device kernels with CUDA activity tracing and capture its launch grid and block dimensions. The analytic signature is [ESTIMATE] exactly one kernel per nonempty call, a grid of `ceil(B / rows_per_CTA)` CTAs and the configured CTA thread count (see Worked Example). The probe fails on an extra kernel or a geometry mismatch and records the observed counts with the job. This distinguishes fused, row-tiled execution from a correct split implementation or a mis-dispatched tile.
- [ ] Require a GPU probe PASS for D0.2. Launch and synchronize the delivered entry point at every scored shape. For each distinct executed specialization, have the probe check the stage maxima against the Worked Example caps and confirm zero spill load and store bytes in the compiler diagnostics for that build. Emit the observed maxima, spill result, target and toolchain with the job. Keep disassembly and stage attribution as probe report evidence.
- [ ] [VERIFY: correctness] Submit `M0-gate` as its own row after delivery and the probe checks. Require a whole-card correctness PASS under §5. Record device timing for diagnosis. M0 has no absolute timing cutoff.

**Gate rulings**

| State | Required evidence |
| --- | --- |
| PASS | Record one line per criterion with its [MEASURED, job] result. Timing or correctness success alone cannot close a missed mechanism check. |
| N/A | Remove a line only if a workload-structural inapplicability surfaces at runtime. |
| DEFERRED | Require all three: measured reference success in the same resource envelope, measured local insensitivity with a mechanism explanation, and a named later gate with a falsifiable receiving change. Correctness and structural completion are rigid. No receiving gate is planned here. |
| INFEASIBLE | Apply §6 and pass the evidence to meta. At the final gate, close any deferred line or return its final infeasibility ruling. |

## 4. Known dead ends

The student status ledger is empty. The iteration-zero exit was caused by the missing milestone and supplies no GPU evidence about a design or workload.

## 5. Global correctness / performance gate

- Correctness: Require `eval/leaderboard.py` to pass every workload and round against the card's definition reference, including its shape, dtype, finite-value and integrity checks. Apply its SOL elementwise error bound and matched-ratio rule from Worked Example.
- Performance: Use the device-window geometric mean over the entire card and the same `cupti_kernel_span` basis as §0. Missing workload readings or a different timing basis invalidate the comparison. Report each workload's timing alongside the aggregate so a dispatch regime can be diagnosed.
- Hardware reachability remains open. The scalar reduction has no tensor MMA path, and the input files supply no measured bound that justifies changing the threshold.

## 6. Rules

- Deliver decisions in DAG order. Choose the commit granularity within a phase and file every gate as its own row. Before first green, build commits are NEUTRAL and use local probes. After first green, use a whole-machine reading per delivered tree and reuse that reading for a gate on the same tree when the driver supports it.
- Record shared budgets and knobs for any bundle. Join bundled decision IDs with `+`. Attribute a bundle's reading and any revert to the bundle as a whole. For launch-sensitive mechanisms, mount and smoke-test them one at a time. If the same bundle FAILs twice, unbundle before retrying. Track any temporary fallback with the required placeholder and restoration records and clear them before closing the gate.
- Freeze the DPS signature and resource topology at M0. Tune levers only through later authorized decisions. Record GPU observations as [MEASURED, job] with provenance, analytic expectations as [ESTIMATE], and exact interface and evaluator constants with their source.
- L0 paths: Read the working `kernel.py`, card, harness, run-visible ledgers, hardware KB and authorized `prior/` materials. The prior source license is marked unknown in `prior/SOURCES.json`. Use the already-present starter and its design facts without copying additional source from that prior or from online material. Sealed reference payloads, reference source paths in `loop.toml`, private keys and other run trees are forbidden reads. The harness source and integrity checks reject prohibited reference access and harness tampering.
- INFEASIBLE requires a metric-by-metric comparison with the reference and a same-window reachability counterproof. Only meta's `cause_class: INFEASIBLE` stops the loop when the diagnosis is BLOCKED and its justified floor exceeds the driver's margin. Keep an open reachability case OPEN.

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

- Card constants from `eval/leaderboard/problem.json`: feature width `512`, epsilon `1e-6`. Evaluator constants from `eval/leaderboard.py`: `abs_error <= 0.01 + 0.01 * abs(reference)` for at least `99%` of elements of each output in every correctness round.
- Starting dispatch settings from the checked-in starter (static source values). Use `4` warps per CTA for all regimes, [ESTIMATE] `128` threads per CTA from the warp width. The pipeline stage setting starts at `1`.

| Batch range | Rows per CTA | Feature reduction partition |
| --- | ---: | --- |
| `B <= 64` | 1 | 1 full-width segment |
| `64 < B <= 1024` | 4 | 2 equal segments per row |
| `B > 1024` | 8 | 2 equal segments per row |

- Scalar live-set caps [MEASURED, offline SM100 starter compile]. Source: on-disk `kernel.py` (SHA-256 `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61`), Triton 3.6.0 with bundled Blackwell ptxas 12.9. Stage boundaries were mapped with source line annotations, and the maxima came from the general-purpose register liveness column of CUDA 13.3 `nvdisasm`. Each cap is in 32-bit words per thread and takes the higher reading across masked and unmasked variants where both exist. The assembler reported zero spill load and store bytes in every measured variant. B200 job `1796485994` supplies all-card runtime launch evidence.

| Dispatch regime | Load cap | Reduction cap | Writeback cap |
| --- | ---: | ---: | ---: |
| Single row | 10 | 14 | 13 |
| Four rows | 24 | 30 | 30 |
| Eight rows | 37 | 53 | 53 |

| Card workload | Batch rows (card) | Expected CTAs [ESTIMATE] |
| --- | ---: | ---: |
| wl0 | 7 | 7 |
| wl1 | 1 | 1 |
| wl2 | 32 | 32 |
| wl3 | 18 | 18 |
| wl4 | 539 | 135 |
| wl5 | 14521 | 1816 |
| wl6 | 11949 | 1494 |
| wl7 | 64 | 64 |

- The packed shapes cover partial tiles. `prior/official-feedback.json` records [MEASURED, official submission 107618] a runtime error on wl3 and [MEASURED, official submission 107480] a runtime error on wl2. Exercise both explicitly in the all-shape smoke. Those records provide workload coverage evidence and do not establish a failure on the current tree.
