# rsi-fb-002 milestone

## 0. Problem statement and target

- **Operator** — Fused add and row RMS normalization with a caller-provided BF16 output. The frozen workload group and DPS entry point are declared in `eval/leaderboard/problem.json`.
- **References** — The card's eager FP32 definition is the correctness judge. [MEASURED, `arch_baseline.json`] The official B200 scoring baseline `T_b` is 0.030277095360309616 ms, the geometric mean over the complete group in the `cupti_kernel_span` device window. The official full-pass submission in the Worked Example is the dispatch control.
- **Equivalence judge** — The RSI stop threshold is the geometric mean of the card's per-workload `T_SOL` values, equivalent to the measured group `T_b` divided by approximately 12.285309 [ESTIMATE, ratio calculated from the frozen baseline and configured target]. Use the unchanged cold-L2, per-call device window. Official B200 SOL and complete coverage determine candidate ranking independently of the RSI time target.
- **Hardware** — Target NVIDIA B200, CC 10.0 (SM100/SM100a). Use local GB300, CC 10.3 (SM103), for correctness, compatibility and diagnostics. Discover the active device at runtime. Apply the B200 capacity ceiling of 1.0 for the actual operation and dtype.
- **Resource ceilings** — Per `prior/HARDWARE.md`, use at most 48 KiB default or 227 KiB opt-in shared memory per CTA and 228 KiB in aggregate per SM, with padding and simultaneous buffers counted. Allow at most 65,536 32-bit registers per SM and 255 per thread. Respect 64 warps, 2,048 threads and 32 CTAs per SM and 1,024 threads per CTA. The portable cluster ceiling is 8 CTAs. Up to 16 requires explicit SM100 support and opt-in. TMEM is capped at 512 columns per SM with allocation granularity enforced, and HBM at 180,000,000,000 bytes inclusive of harness and native allocations, with runtime headroom. Use the strictest residency bound. For SM-sized grids, splits and workspaces, cap the queried SM count by `FK_TARGET_SMS` when set (148 locally).

target_ms: 0.002464496
target_window: device

## 1. Problem contract (Math Spec)

- **Signature** — `run(hidden_states, residual, weight, output)`. Both inputs and the destination are BF16 row-by-feature tensors of the same shape. The BF16 weight is a feature vector shared across rows. Use the tensors' actual strides. Write the complete destination and preserve the inputs.
- **Definition** — Let $s_{ij}$ be the FP32 sum of the widened input elements at row $i$ and feature $j$. The row scale is the reciprocal square root of the sum of epsilon and the mean of $s_{ij}^2$ over the full feature dimension. Multiply $s_{ij}$ by that scale and the widened weight in FP32, then convert the result to BF16. Epsilon and feature extent are fixed by the card and listed in the Worked Example.

## 2. Decision DAG + phase order

| Phase | Decision order | Exit |
|---|---|---|
| M0 — SM100 dispatch and workload coverage | D0.1 → D0.2 | M0-gate on its own row |

The measured board device span in §0 and the official full-pass control in the Worked Example anchor this phase. The available baseline has timing and coverage readings. Use harness and smoke evidence for the coverage mechanism and a device activity trace for the launch topology.

## 3. Decision details

### D0.1 Establish the SM100 dispatch and coverage foundation

- **Action** — Establish a single-launch Triton dispatch for the card's fused BF16 operation on the active CUDA stream, using the full-pass submission as the control for replaying the reported workload failures.
- **Purpose** — Recover complete workload coverage and identify the earliest failing runtime stage before tuning, with the BF16 storage and FP32 RMS contract preserved on SM100.
- **Trigger condition** — The initial iteration exited with an empty trajectory, and the latest and strongest incomplete official B200 variants reported runtime errors on the workloads named in the Worked Example.
- **Cost** — Per-layout dispatch checks and separate cold and warm diagnostics. A layout-safe branch can give up wide loads or stores. Cross-compilation checks the SM100 binary and resource footprint. Official SM100 execution is the coverage confirmation for promotion.
- **Depends on** — None.

**Dispatch and topology contract** [VERIFY: correctness]

- One fused device launch per nonempty call. Each CTA owns a disjoint output row or slice and its complete row statistic. Keep the statistic and elementwise state CTA-local, with compiler-managed reduction scratch and registers. No cross-CTA intermediate, persistent work queue, MMA or TMEM allocation. Intermediate MMA consumption-path ledger — none. The control's launch topology is source-inspected in `prior/submission.py`.
- Use a specialization only when the actual BF16 layout, all operand and output pointer alignments, and the compiled SM100 footprint satisfy its requirements. Use a stride-aware SM100-compatible path for valid inputs outside those requirements. Resolve device and stream from the call. Record the branch, active device/stream and compiled resource metadata, and check the limits in §0.
- [SYNC: none] The CTA-local reduction has no distinct supply and consumer roles. [GATHER: none] Addresses follow tensor metadata. [PHASE: none] CTAs own independent reduction and output work.
- **Replay** — Run the full-pass control and the candidate against the same card-generated tensors for the failed UUIDs. Use the exact failed source when supplied and match it to the campaign hash. For each input and destination, capture shape, dtype, strides, storage offset and pointer residue at the specialization's alignment boundary for both correctness allocations and the harness's shifted timed allocations. Include a diagnostic stride or alignment case that selects the layout-safe branch while preserving the operation. The Worked Example identifies the seed boundary and replay cases.
- **Attribution** — Record the first failure and exception or activity result for import/compile/module load, launch submission, explicit synchronization, and unchanged harness timing, in that order. Compare a fresh process and warm reuse on the same stream. Keep diagnostic synchronization outside the timed call. If the official buffers or exact failed source are unavailable, report which metadata or stage remains unverified and label the replay by the artifacts actually used. A local success alone leaves a B200-only failure unattributed.

### D0.2 Verify the CTA-local reduction schedule and register budget

- **Action** — Pair the SM100 operand-load, reduction-handoff and output-store schedule with a per-segment live-set budget for each dispatch path.
- **Purpose** — Establish where BF16 operands and FP32 intermediates coexist, and distinguish pressure from that overlap from the launch and coverage failures tracked by D0.1.
- **Trigger condition** — D0.1 has a runnable dispatch and the scoring baseline supplies only timing. Use the full-pass dispatch control identified in the Worked Example to ground the schedule and register readings.
- **Cost** — Cross-build and inspect the final SM100 binary for each selected specialization and replay the corresponding layouts on GB300. Live output fragments carried through the handoff consume registers alongside any early weight loads. Check compiled allocation, shared memory and spills against the B200 residency envelope in §0, including concurrent CTAs and allocation granularity.
- **Depends on** — ⇐ D0.1.

**CTA-local schedule and live-set contract** [VERIFY: correctness]

| Segment | Issue-order evidence | Values to account for together |
|---|---|---|
| Operand loads and local accumulation | From launch entry to the first warp exchange, identify both input load streams, their consumers and any weight loads already issued. | Packed input words, widened operands and FP32 sums still needed by the reduction or output, any prefetched weights, addresses and mask temporaries. Track the running FP32 sum of squares separately. |
| Reduction handoff | From the first warp exchange through completion of the row scale, identify which partials each wait covers, their scratch write and read order, and any weight loads in this interval. The handoff transfers partials for the CTA's current row statistic to its final fold. | Retained output sums and weights, scratch addresses, pending partials and fold temporaries. End the running reduction values' live ranges when the scale is ready. |
| Output conversion and stores | From scale completion through the last store, trace weight consumption, scale use, conversion to BF16 and stores to the owned output slice. | Row scale, remaining output sums and weights, packing temporaries, packed output words and store addresses. Retire each output fragment's FP32 values as it is packed and the packed words as they are stored. |

- **Evidence** — Record both the compiled instruction order and the peak live non-accumulator 32-bit GPR words per thread for each segment, keyed by branch, source and binary hash, and toolchain. Trace loaded operands to their argument pointers and count even predicated live ranges conservatively. Account only for identified running reduction sums separately. Count pending partials and the completed scale in the working set. Report predicates, uniform registers and compiler allocation separately. Use final SM100 disassembly as report evidence for static schedule and liveness and a synchronized GB300 probe for dispatch and correctness.
- **Candidate budget** — [ESTIMATE] Start from the corresponding control bounds in the Worked Example. If a cap is exceeded, check for dead input or converted FP32 values retained across the handoff or store, then shorten the lifetime of address and mask temporaries. Persistent spills after those checks or a lost B200 residency tier falsify the candidate budget for that path. Record the measured excess and the affected path for a priced follow-up.

### M0-gate

- [ ] **Entry prerequisite** — A passing whole-machine smoke certificate for this delivery. Every kernel variant selected by the complete card group lowers for the target and completes a real-shape local launch and synchronization. Include the stride/alignment branch replay and the SM100 export cross-build.
- [ ] [VERIFY: correctness] **Correctness** — The unchanged card judge passes every workload, with its own tolerances and integrity checks.
- [ ] [VERIFY: correctness] **Mechanism-verification line** — The unchanged full-group timing run records completed device activity and a finite positive reading for every workload, matching the full coverage of control submission 106240. In a diagnostic activity trace, verify the candidate's fused dispatch emits one operator kernel per nonempty call [ESTIMATE, control's source-inspected topology]. Exercise the shifted timing allocations from the unchanged protocol. Any missing activity, launch/sync error or wrong branch keeps the gate open even when the aggregate is finite.
- [ ] [VERIFY: correctness] **Mechanism-verification line for the reduction** — A passing diagnostic probe verifies the selected branches, synchronized output and B200-safe compiled resource footprints. Attach the measured SM100 schedule and live-set ledger for each exercised specialization, with a cap and its basis for every segment. Report any spill or missing handoff evidence against the affected segment before closing the gate.

**Gate rulings** — Record a clean PASS in one line with [MEASURED, job] evidence. For a missed applicable line, keep repairing within the phase. DEFERRED requires a measured reference pass within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate that owns the lever and tests whether it moves the metric. Correctness, coverage and structural completion are rigid. INFEASIBLE follows §6. N/A removes a line only when runtime evidence establishes structural inapplicability. The last structural gate must resolve every deferred line as PASS or INFEASIBLE.

## 4. Known dead ends

| Scope | Evidence | Consequence |
|---|---|---|
| Current RSI trajectory | Iteration zero exhausted before delivery while the milestone was absent (`run.log`). | No measured current-run mechanism dead end. The official failures in the Worked Example remain unattributed. |

## 5. Global correctness / performance gate

- **Correctness** — Use `gpu_entry.sh` and the unchanged `eval/leaderboard.py` judge against the card definition for the whole group. The card's SOL tolerance is `abs_error <= 0.01 + 0.01 * abs(reference)` with a required matched ratio of 0.99 (frozen judge contract in `eval/leaderboard.py`), with its shape, dtype, sanity and integrity checks.
- **Timing health** — A missing per-workload device span sends that workload back to the D0.1 stage diagnosis. Use `performance.workloads` and confirm `device_window_basis = cupti_kernel_span` before comparing the group device geometric mean with §0. M0 closes on smoke, correctness, and dispatch coverage. Official promotion requires full B200 coverage and a verified B200 score.
- **Campaign objective** — Official B200 SOL at least 0.975342 [MEASURED, public leader submission 104625, `prior/baseline-b200.json`]. Consult `prior/B200_CAMPAIGN.json` for new results and preserve the best official full-pass artifact.

## 6. Rules

- **Delivery** — Follow phase order and submit the closing gate on a separate row. Build-phase deliveries record NEUTRAL and get a compile and GPU smoke self-check. Mount each new launch-sensitive mechanism separately and smoke it. After whole-machine correctness passes, use one measured reading per delivery, label its source, and revert clear performance regressions outside declared companion groups. Account for shared knobs and resources in a bundle and use joined decision IDs. A failed bundle supplies evidence about the combination.
- **Failure response** — If the same multi-decision bundle fails whole-machine twice in a row, unbundle it. A temporary conservative form after that trigger carries a `[PLACEHOLDER: <decision id> → <real form>]` record. Restore and check each mechanism separately, record `[RESTORED: <decision id>]`, and clear the ledger before closing the gate.
- **Freeze** — Keep the DPS signature and the M0 resource topology once accepted. Preserve the card's workloads, clocks, judging, integrity checks and timing protocol.
- **Evidence and source boundaries** — Label measurements with [MEASURED] and a job or official submission, and use [ESTIMATE] with a derivation for predictions. Read the supplied card, the recorded campaign and baseline evidence, `prior/` and the relevant `hw_kb/` entries. Oracle sources, configured forbidden reference-source paths, and other submissions' source are outside that allowlist. Read supplied prior code for control and diagnosis, and copy only from a source whose license permits it. `prior/SOURCES.json` lists the control's license as unknown. Reject copied online kernel or probe code, disclosure of an implementation body in this document, and changes to the frozen harness or reference.
- **INFEASIBLE** — After measured misses, compare each affected metric against the reference and explain the hardware or toolchain limit. A reference pass in the same envelope defeats an infeasibility claim. The driver stops only on a meta diagnosis of INFEASIBLE with a BLOCKED reachability ruling and `floor_opt > target × 1.20` (driver stop rule).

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

- **Frozen card** (`eval/leaderboard/problem.json`) — H = 4,096 and epsilon = 1e-5. Batch sizes in card order (wl0–wl13) are 7, 1, 34, 170, 14,418, 11,832, 64, 16, 10,827, 8,804, 63, 79, 14,509 and 15. The default dense BF16 strides in elements are (4096, 1) for hidden states, residual and output, and (1,) for weight, derived from the card's contiguous allocations. Confirm the actual strides and pointer residues during replay.
- **Control** — [MEASURED, official submission 106240] 0.840895 SOL with 14/14 workloads timed. `prior/submission.py` matches its campaign source hash. Its aligned branch requires contiguous tensors with all four data pointers divisible by 32 B (source-inspected). The card's local shifting allocator moves pointers in 256 B increments with a 2,048 B maximum per step (harness constants). Record the actual residues instead of inferring them from tensor shape or shift size.
- **Diagnostic order** — Replay the latest failure pair and the strongest incomplete trial's failure with the control, then verify the entire group. [MEASURED, official B200 campaign] The recorded statuses and scores are below. The campaign supplies no failed-stage detail or original pointer values.

| Card workload | Batch | UUID | Official evidence |
|---|---:|---|---|
| wl5 | 11,832 | `06936f65-e175-42d8-a90d-8b59e38a346d` | [MEASURED, submission 107636] RUNTIME_ERROR. Trial scored 0.709944 with 12/14 timed. |
| wl8 | 10,827 | `5cdec50e-3da2-423e-a519-d7e781f6247e` | [MEASURED, submission 107636] RUNTIME_ERROR in the same trial. |
| wl0 | 7 | `9f5150a0-744c-4699-a970-f15b0ea14a38` | [MEASURED, submission 107464] RUNTIME_ERROR. Trial scored 0.739104 with 13/14 timed. |

**CTA-local reduction control for D0.2** — [MEASURED, local SM100 cross-build of the hash-matched source for official submission 106240] NVRTC 12.9 for the native branches and Triton 3.6.0 for the layout-safe branch. Final cubin disassembly and register live ranges give the static schedule and peaks below. The caps are conservative bounds derived from those peaks, discounting one running sum word only where every peak instruction has a proven live reduction sum. All counts are 32-bit GPR words per thread. The official toolchain and hardware issue timing remain unverified.

| Control path and example | Static issue order | Measured peak GPRs (load / handoff / store) | Candidate non-accumulator caps |
|---|---|---|---|
| Aligned split, wl0 and wl2 | Input pair loads precede predicated weight load and local accumulation. Warp fold passes current-row partials through shared scratch and one CTA barrier. The completed scale feeds BF16 packing and the owned-slice store. | 34 / 34 / 30 | [ESTIMATE] ≤33 / ≤34 / ≤30 |
| Aligned full row, wl5 | Input pair loads precede accumulation. Weight loads are interleaved with local accumulation before the warp fold. The shared partials cross one CTA barrier before the scale and BF16 stores. | 59 / 54 / 53 | [ESTIMATE] ≤58 / ≤54 / ≤53 |
| Layout-safe, offset and strided wl0 views | Input loads feed local accumulation. Weight loads are interleaved with the warp fold before shared partial exchange and scale computation, followed by BF16 stores. | 76 / 72 / 70 | [ESTIMATE] ≤76 / ≤71 / ≤70 |

- **Local replay** — [MEASURED, GB300 synchronized control and D0.1 smoke] Both artifacts matched the FP32-derived BF16 output within the card tolerance for wl0, wl2 and wl5 and for the offset and strided wl0 views. Offset used a one-element BF16 storage offset. The strided views used a row pitch of 8,193 and feature stride of 2. These are diagnostic layouts.
