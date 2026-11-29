# RMSNorm milestone

## 0. Problem statement and target

target_ms: 0.0007284171
target_window: device

- Scope — forward row-wise RMSNorm with a feature weight shared across rows. The frozen workload group is in the Worked Example.
- Correctness reference — the FP32 arithmetic and BF16 result in `eval/leaderboard/problem.json`, judged through the card's `eval/bench.py` and `eval/leaderboard.py`.
- Timing reference — [MEASURED] B200 `T_b` device-window geometric mean of 0.005995933513232999 ms over the full card (`arch_baseline.json`). The configured target above comes from the grouped `T_SOL` times in the same per-call CUPTI kernel-span window (`window.toml`, `eval/leaderboard/problem.json`). Official B200 SOL and full coverage govern promotion. [MEASURED] Submission 104772 is the public leader at 0.818143 (`prior/baseline-b200.json`).
- Hardware — [ESTIMATE, limits from `prior/HARDWARE.md`] Target SM100 on B200 and use local SM103 GB300 for launch, correctness and diagnostics. Normalize per-operation capacity to B200 = 1.0. For the seed, use the default 48 KiB shared-memory cap per CTA and 228 KiB per SM. Count static and dynamic shared memory and allocation granularity. Limit usage to 255 registers per thread and 65,536 per SM, 1,024 threads per CTA and 2,048 threads, 64 warps and 32 CTAs per SM. Use the strictest concurrent residency limit and account for all allocations within the 180,000,000,000-byte HBM budget with runtime headroom. The seed uses neither clusters nor TMEM. For SM-dependent sizing use `FK_TARGET_SMS` when set (148 locally), clamped to the queried count, or the queried count when unset. Ordinary row grids derive their size from the input.

## 1. Problem contract (Math Spec)

- `run(hidden_states, weight, output)` writes the preallocated destination. `hidden_states` and `output` are contiguous row-major BF16 matrices of shape (B, H). `weight` is a contiguous BF16 vector of length H, broadcast across rows. Inputs are read-only. An empty batch writes nothing.
- For row i, let mᵢ = Σⱼ xᵢⱼ² / H. The output is the BF16 rounding of (xᵢⱼ / √(mᵢ + ε)) × wⱼ, with the reduction and pointwise arithmetic in FP32. H and ε are fixed by the card.

## 2. Decision DAG + phase order

- M0 — D0.1 establishes the full-coverage fused dispatch and its launch evidence before the standalone `M0-gate`.
- M0 — after D0.1, deliver D0.2 to verify the control's paired scalar issue order and live-set budget before `M0-gate`.

## 3. Decision details

### D0.1 Dispatch and launch verification [VERIFY: correctness]

- **Action** — Establish the installed full-coverage seed as the control and compare its actual dispatch and synchronized launch with the exact incomplete trial sources in priority order in the Worked Example.
- **Purpose** — Separate specialization selection or compilation failures from launch or synchronization failures under the card's runtime conditions. Protect workload coverage before promoting a dispatch change.
- **Trigger condition** — The latest official trial missed a workload with `RUNTIME_ERROR`. Begin with the primary trial and its reported failed workload, then compare the earlier trial against the control on its reported failed workload. Match source digests before testing. For each pair, use unchanged card inputs, DPS output allocation, dtype, strides and the card's shifted-buffer timing allocation path. Capture observed pointer alignment and storage offsets for each tensor, the device and stream context, the CUDA driver/runtime and PyTorch/Triton versions, and any environment difference from the grader. In isolated processes with equivalent inputs, record import and cold compilation, the selected grid, warp count, stages and tail specialization, the first call and immediate synchronization, then check warmed and shifted-buffer calls. Cross-compile and inspect SM100 resource metadata and launch locally on SM103. Record the first failure boundary and exception. If the trial passes locally, record the observed conditions and leave the official error unresolved. If the control passes and the trial fails in the same conditions, isolate the difference with a targeted probe, using memcheck for a reproduced illegal memory access. A confirmed dispatch-specific repair may route unsupported cases to the seed using input or capability predicates. Workload IDs identify reproductions only.
- **Cost** — [ESTIMATE] One fused CTA-owned tile of complete rows per program, with the grid rounded up for final partial tiles and their loads and stores predicated. Activations stay CTA-local through FP32 square sums, the row collective and scaling, then feature-weight multiplication and BF16 destination stores. Activations and reduction partials coexist through the collective, then activations, inverse RMS and weight fragments through output conversion. The intermediate consumption-path ledger is empty. The seed has no inter-kernel ABI, global scratch or explicit shared exchange buffer. Charge any compiler-managed CTA reduction scratch and compiled register allocation to B200 residency. The launch settings and initial stage count are in the Worked Example. The paired diagnostics add test cost outside the timed call.
- **Depends on** — none.

- [SYNC: none] — the reduction has a single compute role with a CTA-local collective where needed.
- [GATHER: none] — input and output addresses are affine in row and feature coordinates.
- [PHASE: none] — there is no multi-warpgroup consumer pipeline.

### D0.2 Scalar issue order and segmented live-set budget [VERIFY: correctness]

- **Action** — Extend D0.1's fused dispatch contract with the paired issue order and register lifetimes of the full-coverage B200 control.
- **Purpose** — Keep activation fragments available through the fused epilogue and bound the working set created by overlapping weight loads with the FP32 reduction.
- **Trigger condition** — Audit each distinct SM100 specialization selected by D0.1 on the card before closing M0. Use the source-matched official control (submission 106855, 0.495198 SOL, 8/8 timed [MEASURED]) and the cross-compiled cubins in the Worked Example. Record the segment boundaries, peak non-accumulator working sets and spill evidence in the probe verdict. Use `T_b` for timing only.
- **Cost** — [MEASURED, SM100 control disassembly in the Worked Example] The scalar FP32 reduction has no asynchronous MMA chain. MMA overlap, cross-iteration wait targets and pipeline prewarm are N/A.

  | Segment | Issue order | Coexisting fragments |
  |---|---|---|
  | A — Entry to the first warp shuffle | Form lane-local square sums from the loaded and unpacked activation fragments. The single-row path issues its weight load during the lane-local sums. The smaller multirow path issues its first weight load before the sums. The larger multirow path issues its weight loads before the first shuffle. | Packed and unpacked activations during conversion, retained FP32 activations, square-sum partials and any issued weights. |
  | B — First warp shuffle to the first inverse RMS | Combine the partials with shuffles and FP32 adds. The single-row path publishes warp sums to CTA scratch, rendezvouses to combine them, then publishes the row sum and rendezvouses before reading it. That path unpacks its weights after the broadcast. Multirow paths complete each row within a warp, with interleaved row reductions in the larger multirow path. Form the epsilon-adjusted mean before inverse RMS. | FP32 activations, reduction partials, row sums and issued weights, plus collective addresses where CTA scratch is used. |
  | C — First inverse RMS to the first BF16 pack | Form inverse RMS, scale the activations and multiply by the corresponding weights. The smaller multirow path issues its remaining weight load after scaling begins and before that weight is used. The larger multirow path unpacks its issued weights as they are used. | Inverse RMS, retained activations, scaled activations, packed or unpacked weights and weighted FP32 results. |
  | D — First BF16 pack through the final destination store | Pack each ready weighted fragment before its destination store. Multirow paths can pack and store ready fragments while arithmetic for other fragments continues. Preserve tail predicates. | BF16 packs and store addresses, plus the activation, scale, weight and FP32 result fragments still needed by unfinished packs. |

  Each segment starts at its named first instruction. Segments A through C end immediately before the next segment starts. Charge live per-thread address and bookkeeping GPRs in every segment and apply the per-segment caps in the Worked Example. End each packed input's lifetime at its last unpack use and each weighted FP32 output's lifetime at its BF16 pack. If a cap is exceeded or spilling appears, first retire values after their last conversion use, then tighten the lifetime overlap of weights or pending outputs within the prescribed issue order. A persistent overrun or spill falsifies the contract. Report the failing specialization and segment.
- **Depends on** — ⇐ D0.1.

### M0 Gate (`M0-gate`)

- [ ] Smoke certificate prerequisite — before submitting the gate row, cross-compile the delivery for SM100 and collect a passing synchronized SM103 launch-only probe across all card workloads, starting with the two reported failure cases in the Worked Example. The smoke certificate records compiled resources and actual launch completion for each workload. [MEASURED, official submission 106855] The coverage control timed 8/8 workloads on B200.
- [ ] Mechanism-verification line [VERIFY: correctness] — from the GPU probe verdict, compare the observed dispatch and CUDA launch trace to the source-matched coverage control [ESTIMATE, seed dispatch and official coverage in the Worked Example]. Trace the destination-passing call with allocations and input preparation outside the trace. Expect exactly one fused launch per nonempty call with the grid, block and specialization selected by the documented row regime, and successful synchronization for every case. A missing or extra launch, selection inconsistent with the dispatch, or a failed synchronization fails this line even when a separate correctness run passes. Check the compiled footprint against the §0 B200 envelope. The reference archive lacks an NCU signature. The launch trace supplies the observed footprint.
- [ ] Scalar schedule and live-set conformance [VERIFY: correctness] — require a passing D0.2 probe verdict for the issued order, fragment lifetimes, segment caps and spill-free SM100 footprint, anchored on the measured control in the Worked Example. Retain the disassembly readings in the probe report. Any missing specialization, cap overrun, order violation or spill fails this line.
- [ ] Correctness and integrity [VERIFY: correctness] — submit `M0-gate` as its own row. Require the unchanged whole-machine card to report PASS on the full workload group under §5.

- Gate ruling — **PASS** records one line per item with `[MEASURED, job N]` evidence. **DEFERRED** requires measured reference reachability within the same resources, measured nonresponse to local levers with a mechanism explanation, and a named later gate with a receiving decision and a falsification test. Correctness and architecture completion are binary. **N/A** removes a line only when runtime evidence shows structural inapplicability. **INFEASIBLE** follows §6. Close or rule INFEASIBLE on every deferred line at the last structural gate. Record M0 timing for diagnosis.

## 4. Known dead ends

- The current student trajectory is empty. The incomplete B200 trials in the Worked Example establish coverage failures with unresolved causes.

## 5. Global correctness / performance gate

- Preserve the card's per-output tolerance and finite-value, input integrity and timing checks. [ESTIMATE, card configuration] The card requires |output − reference| ≤ 0.01 + 0.01 × |reference| for at least 0.99 of elements in each judged output, with its existing sanity checks.
- Before promotion, require the candidate to pass synchronized smoke and the unmodified correctness card on the full workload group, explicitly checking both reported failure cases. Promote using complete official B200 coverage and official SOL. Retain the verified full-coverage seed until a faster complete B200 result is confirmed. Record the full-group device-window geometric mean under §0 for the loop.

## 6. Rules

- Before the first whole-machine PASS, use compilation and GPU probes for build checks and record build rows as NEUTRAL. Verify newly mounted high-risk launch mechanisms individually. Gate rows are standalone. After green, measure each changed tree once and reuse a same-tree KEEP reading when the driver permits. Freeze the destination-passing signature and resource topology at M0 close.
- Delivery granularity follows DAG dependencies and any declared companions. For a bundle, join decision IDs with `+`, log shared budgets and knobs, and attribute the verdict to the bundle. Revert clear regressions outside measurement noise subject to declared companion accounting. After the same bundle FAILs twice in a row, unbundle and use a temporary conservative form if needed. Record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` for the affected decision and clear the ledger before gate acceptance.
- Label observations `[MEASURED]` with their job or archive. Label derived expectations `[ESTIMATE]` with their basis.
- L0 — the student may use the workspace seed, authorized licensed `prior/` material, the card and read-only harness, this milestone and the Triton hardware KB. The teacher can locate the exact historical DUT artifacts listed in the Worked Example for isolated diagnostic runs. The student uses an authorized artifact or a teacher-provided probe verdict and stays on the current branch. Original optimized reference implementations, equivalent sources and other branches are forbidden student inputs. Keep implementation bodies out of this milestone. Public material may inform descriptions of mechanisms in original words. The harness's integrity and source checks reject violations.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A ref that meets the line within the same resources rules out this exit. Loop stop requires the driver's BLOCKED reachability ruling through the meta diagnosis.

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

- [ESTIMATE, card constants and layout] H = 512, ε = 1e−6, BF16 input, weight and output. Matrix strides are (512, 1) and the weight stride is (1). The timed card allocations shift pointers in multiples of 256 bytes, with steps up to 2,048 bytes (`eval/leaderboard.py`). Observe and record alignment on the actual buffers.
- [ESTIMATE, installed seed settings] Up to 64 rows use 1 row per CTA and a full feature row per reduction. Above 64 through 1,024 rows use 4 rows per CTA, and above 1,024 use 8 rows per CTA, both with 2 equal feature segments per row. All seed regimes use 4 warps (128 threads) per CTA and start with 1 stage. The grid is ⌈B / rows per CTA⌉ and partial row tiles require a tail predicate.

| Case | Rows (card) | Rows/CTA [ESTIMATE] | Grid CTAs [ESTIMATE] | B200 T_b [MEASURED, card] (ms) |
|---|---:|---:|---:|---:|
| wl0 | 7 | 1 | 7 | 0.003712 |
| wl1 | 1 | 1 | 1 | 0.0040635 |
| wl2 | 32 | 1 | 32 | 0.003696 |
| wl3 | 18 | 1 | 18 | 0.003680 |
| wl4 | 539 | 4 | 135 | 0.003920 |
| wl5 | 14521 | 8 | 1816 | 0.025248 |
| wl6 | 11949 | 8 | 1494 | 0.021248 |
| wl7 | 64 | 1 | 64 | 0.003872 |

| Order | Official B200 result [MEASURED, `prior/B200_CAMPAIGN.json`] | Failed workload | Exact source SHA-256 |
|---|---|---|---|
| Control | 106855, 0.495198 SOL, 8/8 timed | — | `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61` |
| Primary | 107618, 0.421557 SOL, 7/8 timed | wl3, 18 × 512 BF16, `4b5050f5-d6ab-4b20-bb9c-409c073f4d37`, `RUNTIME_ERROR` | `a7637cf51e331bf4dd8c80bdfb9e43cca56519a363bc343ce14a195178a6d666` |
| Secondary | 107480, 0.419804 SOL, 7/8 timed | wl2, 32 × 512 BF16, `0315f2ba-9254-4de4-854e-7aafe6460edc`, `RUNTIME_ERROR` | `b9923c129da69da50c11f82e6518919276c078162a5f9bde6ca1ccfe685692b3` |

- [MEASURED, source digest check] The installed `kernel.py` and `prior/submission.py` match the control. Teacher artifact locators for the trial `kernel.py` files are commits `1b1284d9b7f984f3dc6da1029ca37f2bcfddd67a` (107618) and `89e6ee4df909a8523487b1a3b315fb6caaefbeab` (107480) in the campaign workspace `rsi-fb-022_261127-180257-70bd/ws`.
- [ESTIMATE, exact-source inspection] Both incomplete sources select 1 warp per CTA for both failure cases. The control selects 4. Submission 107618's recorded change discusses bulk rows and the exact source also carries the small-batch launch change. Treat the shared small-batch dispatch as a hypothesis. If both cases complete locally with their expected specializations, retain the B200 failures as unresolved until grader-side evidence distinguishes dispatch from runtime conditions.

- [MEASURED, local SM100 cross-compile of control 106855] Triton 3.6.0 targeted `sm_100a` using the specializations observed on shifted card buffers during synchronized GB300 launches. The table gives D0.2's caps in live 32-bit GPR words per thread from `nvdisasm` 13.1.115 liveness and def-use readings. For each instruction, count the registers occupied by live inputs, carried values or definitions, excluding registers occupied exclusively by FP32 reduction values through the epsilon-adjusted mean. Count mixed-use registers, inverse RMS, addressing and bookkeeping. Uniform registers and predicates are outside the GPR count. Each cubin had zero stack/local bytes and no local-memory load or store instructions.

| Card cases | SM100 cubin SHA-256 prefix | A cap | B cap | C cap | D cap |
|---|---|---:|---:|---:|---:|
| wl0, wl2, wl3, wl7 | `f6b247168876` | 11 | 12 | 13 | 7 |
| wl1 | `46094ad113b9` | 11 | 12 | 13 | 7 |
| wl4 | `8ae64c977f45` | 27 | 27 | 30 | 26 |
| wl5, wl6 | `c81ab971a9b8` | 47 | 48 | 53 | 50 |
