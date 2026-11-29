# RMSNorm milestone

## 0. Problem statement and target

target_ms: 0.0007284171
target_window: device

- Operator scope — forward RMSNorm over each independent row with a shared feature weight. The official workload set is in the Worked Example.
- Correctness reference — the mathematical reference in `eval/leaderboard/problem.json`, exercised by the unchanged SOL-ExecBench card through `eval/bench.py` and `eval/leaderboard.py`.
- Timing reference — [MEASURED] the official B200 scoring baseline `T_b` has a device-window geometric mean of 0.005995933513232999 ms over the card's full workload set (`arch_baseline.json`). The run's device target above is derived from the card's `T_SOL` geometric mean in the same per-call CUPTI kernel-span window. It is the RSI stop threshold. The official B200 SOL and workload coverage determine promotion.
- B200 campaign — [MEASURED] seed submission 106855 scored 0.495198 with 8/8 timed workloads. The public leader, submission 104772, scored 0.818143 (`prior/B200_CAMPAIGN.json`, `prior/baseline-b200.json`). Use the seed as the coverage control for the latest incomplete trial listed in the Worked Example.
- Hardware envelope — [MEASURED] local GB300 is SM103 (`prior/HARDWARE.md`). [ESTIMATE] Use the supplied B200 SM100 limits for resource accounting, with per-operation capacity normalized to 1.0. The seed uses default shared memory and no opt-in, so budget at most 48 KiB per CTA and 228 KiB per SM, at most 255 registers per thread and 65,536 per SM, at most 1,024 threads per CTA and at most 2,048 threads, 64 warps and 32 CTAs per SM. Check the strictest resident-CTA limit using compiled allocation and granularity. The design uses no TMEM or clusters. Include inputs, outputs, harness and any native allocations in the 180,000,000,000-byte B200 HBM budget and leave runtime headroom. Any SM-count-dependent sizing must clamp `FK_TARGET_SMS` to the real count when set (148 locally) and use the real count otherwise. Ordinary row-coverage grids are sized from rows. GB300 launches give compatibility and diagnostic evidence.

## 1. Problem contract (Math Spec)

- Interface — `run(hidden_states, weight, output)` writes the preallocated output. With B rows and H features, `hidden_states` and `output` are dense row-major BF16 tensors of shape (B, H), and `weight` is a contiguous BF16 tensor of shape (H,) broadcast across rows. The inputs are read-only. An empty batch writes nothing.
- Math — for row i, let mᵢ = (Σⱼ xᵢⱼ²) / H. Output yᵢⱼ = roundᴮᶠ¹⁶((xᵢⱼ / √(mᵢ + ε)) × wⱼ). The card reference uses FP32 for the arithmetic before the output conversion. See the Worked Example for the fixed H and ε.

## 2. Decision DAG + phase order

- M0 — establish the supplied Triton seed as the runnable foundation. Deliver D0.1, then D0.2, then submit the standalone M0-gate. D0.1 has no upstream decision.

## 3. Decision details

### D0.1 Fused seed and workload coverage

- **Action** — Adopt the checked-in `kernel.py` that matches the official full-coverage seed, preserving its fused row-tile mapping, FP32 reduction and pointwise arithmetic, BF16 destination write and tail coverage. [VERIFY: correctness]
- **Purpose** — Establish a runnable, full-coverage control for the runtime-error investigation and a single fused launch per nonempty destination-passing call.
- **Trigger condition** — The student stopped before its first evaluated commit because the milestone and entry decision were absent (`run.log`). Start with the failed workload from the highest-scoring incomplete B200 trial in the Worked Example. Use the unchanged card to recreate its shape, dtype and strides. Record pointer alignment and launch/runtime context, including the actual target, Triton/runtime versions, cold versus warmed entry and synchronization result. First run the seed control, then attempt the same isolated test on the exact trial artifact if an authorized copy is available. Record its source digest and the first failure stage or the observed result. If the artifact is unavailable or the error does not reproduce, record that explicitly and keep the official B200 failure unresolved. A failing launch should be investigated using memcheck on the smallest reproducing case.
- **Cost** — [ESTIMATE] Each CTA owns complete rows, giving a grid size of ⌈B / rows per CTA⌉. Activation fragments and row statistics stay CTA-local through the destination store. The weight is broadcast across rows. There is no inter-kernel intermediate ABI or global scratch. Warp lanes cooperate on the reduction, with compiler-managed intra-CTA collective scratch permitted. The intermediate consumption-path ledger is empty because there are no MMA operands or MMA-to-MMA intermediates. There are no explicit exchange buffers, TMEM allocations or asynchronous supply stages. Issuing the final write depends on the row's completed reduction and weight multiplication. The live set is row fragments, reduction partials, weights and the inverse RMS. Record compiled register, shared-memory and spill metadata to check the B200 envelope. The Worked Example gives the seed launch parameters and initial stage setting.
- **Depends on** — none.

[SYNC: none] — the intra-CTA reduction uses threads in a single compute role.  
[GATHER: none] — all input and output addresses are affine in row and feature coordinates.  
[PHASE: none] — there is no multi-warpgroup MMA consumer pipeline.

### D0.2 SM100 issue order and segmented register budget

- **Action** — Adopt the seed's paired issue-order and register-lifetime contract below and verify its compiled footprint in the M0 resource probe. [VERIFY: correctness]
- **Purpose** — Keep activation fragments available for the fused epilogue while limiting how long weight fragments, row statistics and output fragments overlap. Use the passing seed's schedule as the control for the runtime-error investigation in D0.1.
- **Trigger condition** — After D0.1, audit each distinct SM100 specialization of the digest-matched submission 106855 seed [MEASURED] (0.495198 SOL, 8/8, `prior/B200_CAMPAIGN.json`). Record the compiler target, binary digest, segment boundaries, def-use counts and spill evidence in the probe verdict. Use the SASS as static schedule evidence for that cross-compile.
- **Cost** — [MEASURED] The SM100 seed cross-compile in the Worked Example gives the following order and co-live sets. Addressing and bookkeeping registers are charged throughout.

  | Segment | Issue order | Co-live fragments |
  |---|---|---|
  | A — Entry through lane-local FP32 partials | Load and unpack activations into FP32, then form lane-local square-sum partials. In the single-row path, issue the weight load during the lane-local sum. In the smaller multirow path, issue one weight load before the sum and leave the other to the epilogue. In the larger multirow path, issue both weight loads by the end of the lane-local sums. | Packed and unpacked activations during conversion, retained FP32 activations, FP32 square-sum partials and weight fragments from issued loads. |
  | B — First shuffle through the input to inverse RMS | Finish the FP32 shuffle/add reduction. The single-row path publishes warp partials to shared scratch, rendezvouses before combining them, and rendezvouses again before reading the combined row sum. The multirow paths finish within each warp, with interleaved row reductions in the larger path. Form the scaled sum plus epsilon before inverse RMS. Single-row weight unpacking follows the shared broadcast and precedes inverse RMS. | Retained FP32 activations, FP32 reduction partials and row sums, issued weights, and collective address temporaries on the shared path. |
  | C — First inverse RMS to immediately before the first BF16 pack | Produce inverse RMS after the completed sum, scale activations, then multiply by the corresponding FP32 weights. In the smaller multirow path, issue the remaining weight load after scaling starts and before consuming that weight. In the larger path, unpack the already-issued weights as the epilogue needs them. | Inverse RMS, remaining FP32 activations, scaled values, packed or unpacked weights and the first weighted FP32 results. |
  | D — First BF16 pack through the final store | Pack completed weighted results to BF16 before their destination stores. In the multirow paths, packing and storing ready fragments can interleave with FP32 work on other fragments. Preserve the row-tail predicates. | Ready BF16 packs and destination addresses, plus only the scale, activation, weight and FP32 output fragments still needed by unfinished packs. Each pack ends the live range of its consumed FP32 output values. |

  Apply the per-segment non-accumulator ceilings in the Worked Example. Use the probe verdict to check spill-free compiled resources against §0. Keep the static order and liveness readings in the probe report. If a segment exceeds its ceiling or the compile spills, inspect conversion last uses and retire consumed values, then narrow any extra overlap of weight or output fragments within the same order. Report a persistent overrun with the responsible segment and its co-live set as a falsification of the contract.
- **Depends on** — ⇐ D0.1.

#### M0-gate

- [ ] Smoke certificate prerequisite — before submitting the gate row, cross-compile the checked-in delivery for SM100 and run a launch-and-synchronize smoke probe on local SM103 at every real card workload. Start with the Worked Example's priority case. Record SM100 artifacts/resource metadata and per-workload SM103 launch completion in the probe verdict. Smoke checks launch completion. Values are checked by the gate. The official SM100 coverage anchor is [MEASURED] submission 106855, 8/8 timed.
- [ ] Correctness and integrity [VERIFY: correctness] — the whole-machine card must report PASS on the full workload set with the unchanged SOL tolerances and integrity checks in §5. Submit this as a standalone gate row.
- [ ] Mechanism-verification line [VERIFY: correctness] — require a GPU probe verdict from CUPTI launch activity or a CUDA profiler trace with exactly one fused kernel launch per nonempty DPS call [ESTIMATE], derived from the source-matched seed's single full-row launch. Trace only the candidate call with inputs and output prepared outside it. Compare launch grid and block dimensions to the Worked Example's row-coverage rule and launch parameters. A missing or extra launch, wrong launch geometry or separate reduction/epilogue fails the predicate even if outputs pass. The reference archive has no NCU launch signature, so the derivation supplies the expected launch count and the trace establishes the observed count.
- [ ] B200 resource conformance [VERIFY: correctness] — confirm SM100 compiled usage and CTA size fit the §0 limits at legal concurrency and report the effective resident-CTA limit. A compiled resource or launch footprint outside the envelope fails the gate.

- Gate ruling — **PASS** requires one result line per passed item with `[MEASURED, job N]` evidence. **DEFERRED** requires measured reference reachability under the same resources, measured local nonresponse with a mechanism explanation, and a named later gate with a receiving decision and falsification test. Correctness and structural completion are binary. **N/A** removes a line only if runtime evidence shows it is structurally inapplicable. **INFEASIBLE** follows §6. Every deferred line must be resolved at the last structural gate. M0 records timing for diagnosis and closes on smoke, correctness, conformance and mechanism evidence.

## 4. Known dead ends

- The current RSI trajectory contains no evaluated student commits. The historical incomplete submissions in the Worked Example are failure reports with unresolved causes.

## 5. Global correctness / performance gate

- Pass the unchanged SOL-ExecBench comparison, all card workloads and card integrity checks. [ESTIMATE] The acceptance bounds are from the card's configured judge (`eval/leaderboard.py`, `SOL_TOLERANCE_DEFAULTS`): |output − ref| ≤ 0.01 + 0.01 × |ref| for at least 0.99 of the elements in each judged output, with the card's finite-value policy.
- Report the card's full-workload device-time geometric mean in the §0 window and keep the official B200 SOL paired with coverage. GB300 timing is diagnostic. Whole-machine correctness, launch count and B200 fit are independent of the recorded time.

## 6. Rules

- Keep the supplied seed and harness intact for D0.1. Record the entry decision against the existing code via the decision ledger. Build substeps use compilation and probe checks and are NEUTRAL before first whole-machine PASS. Acceptance belongs to the standalone M0-gate. After green, measure each changed tree once, record the measurement source, and reuse a same-tree KEEP reading when the driver permits. Freeze the API and resource topology after M0. Keep levers inside the decision graph.
- Delivery granularity is free within dependencies. Join bundled decision IDs with `+`, record shared resource budgets and knobs, and attribute the verdict to the whole bundle. Revert clear regressions outside noise, subject to declared companion-group accounting. Require changed preconditions before retrying a reverted bundle unchanged.
- Smoke each newly mounted high-risk runtime mechanism individually. If the same bundle FAILs twice in a row, unbundle and use a temporary conservative form if needed, recording `[PLACEHOLDER: D<x>.<y> → <real form>]` and clearing it with `[RESTORED: D<x>.<y>]` before gate acceptance. Use the declared step-package channel for any coupled restoration.
- Mark readings `[MEASURED]` with their job or archive and derived expectations `[ESTIMATE]` with their basis.
- L0 and integrity — permitted inputs are workspace `kernel.py`, licensed files in `prior/`, the milestone, the card and read-only harness infrastructure, and the approved Triton hardware KB. The checked-in seed is already installed. Verify licenses before copying from any other prior. Forbidden sources are the original optimized reference and equivalents, other git branches, or implementations outside the authorized inputs. Public material can inform mechanisms in original words. Kernel bodies and online code are excluded from the milestone and probes. Preserve the harness's integrity and source checks, which reject violations.
- INFEASIBLE requires a metric-by-metric reference comparison and a reachability counter-proof. A ref that meets the metric with the same resources rules out this exit. The driver can stop only via a meta diagnosis of INFEASIBLE with a BLOCKED floor above the policy margin.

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

- [ESTIMATE] Card constants and layout from `eval/leaderboard/problem.json` and its allocation path — H = 512, ε = 1e-6, BF16 input/weight/output, row strides (512, 1) and weight stride (1). The DPS output follows the input row layout.
- [ESTIMATE] Fixed launch geometry transcribed from the checked-in seed — up to 64 rows use 1 row per CTA with 1 full-width feature segment. Above 64 through 1,024 rows use 4 rows per CTA, and above 1,024 use 8 rows per CTA, both with 2 equal feature segments per row. All regimes use 4 warps per CTA (128 threads) and start with 1 stage. Predicate tail loads and stores for partial row tiles. [MEASURED] `kernel.py` and `prior/submission.py` hash to `8433d9cfa9a887aaa0b5afee2946a2a06e0bd042f3e1cfad763942c529c5ac61`, the hash recorded for submission 106855 in `prior/B200_CAMPAIGN.json`.

| Case | Rows (card) | Rows/CTA [ESTIMATE] | Grid CTAs [ESTIMATE] | B200 T_b ms [MEASURED] | B200 T_SOL ms (card) |
|---|---:|---:|---:|---:|---:|
| wl0 | 7 | 1 | 7 | 0.003712 | 0.0004 |
| wl1 | 1 | 1 | 1 | 0.0040635 | 0.0004 |
| wl2 | 32 | 1 | 32 | 0.003696 | 0.0004 |
| wl3 | 18 | 1 | 18 | 0.003680 | 0.0004 |
| wl4 | 539 | 4 | 135 | 0.003920 | 0.0005 |
| wl5 | 14521 | 8 | 1816 | 0.025248 | 0.0043 |
| wl6 | 11949 | 8 | 1494 | 0.021248 | 0.0036 |
| wl7 | 64 | 1 | 64 | 0.003872 | 0.0004 |

- [MEASURED] Priority repro — B200 submission 107618 reported SOL 0.421557 with 7/8 timed and `RUNTIME_ERROR` on wl3, 18 × 512 BF16, UUID `4b5050f5-d6ab-4b20-bb9c-409c073f4d37`. The ledger identifies trial digest `a7637cf51e331bf4dd8c80bdfb9e43cca56519a363bc343ce14a195178a6d666` and gives no exception detail. The installed seed is the passing control.
- [MEASURED] Secondary comparison in the same smoke sweep — B200 submission 107480 reported SOL 0.419804 with 7/8 timed and `RUNTIME_ERROR` on wl2, 32 × 512 BF16, UUID `0315f2ba-9254-4de4-854e-7aafe6460edc` (`prior/B200_CAMPAIGN.json`). The run log reports that the seed cross-compiled for SM100 at all card shapes, with identical binaries for wl3 and wl2. That is compile evidence. The local synchronized launch probe and official trial reproduction still require their own observations.

- [MEASURED] D0.2 register ceilings from SM100 cubins cross-compiled locally from the source-matched 106855 seed (Triton 3.6.0, `nvdisasm` 13.1.115). Each ceiling is the peak occupied per-thread 32-bit GPR count in the segment after excluding registers whose live values are solely FP32 reduction intermediates. The count includes scale, address and bookkeeping GPRs, retains mixed-use registers, and tracks uniform and predicate registers separately. All four cubins have zero compiled stack/local bytes and no local load/store instructions. The stack/local footprint and total allocations agree with the seed smoke certificate [MEASURED, job 1795823710]. Allocations below are observations for B200 residency accounting.

| Card cases | SM100 cubin SHA-256 prefix | A | B | C | D | Peak live GPRs | Allocated GPRs/thread |
|---|---|---:|---:|---:|---:|---:|---:|
| wl0, wl2, wl3, wl7 | `404beaa149f2` | 11 | 12 | 13 | 7 | 14 | 20 |
| wl1 | `505610b19401` | 11 | 12 | 13 | 7 | 14 | 20 |
| wl4 | `5ad17c63956d` | 27 | 28 | 30 | 26 | 30 | 32 |
| wl5, wl6 | `e938ceaff7c9` | 47 | 49 | 53 | 50 | 53 | 58 |
