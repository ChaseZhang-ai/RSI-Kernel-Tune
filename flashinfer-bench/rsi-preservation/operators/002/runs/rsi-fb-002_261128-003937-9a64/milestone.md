# rsi-fb-002 milestone

## 0. Problem statement and target

- **Operator** — Fused add and row RMS normalization with a caller-provided BF16 output. The fixed workload table is in the Worked Example.
- **References** — Use the eager FP32 definition in `eval/leaderboard/problem.json` as the numerical judge. Run the unchanged `gpu_entry.sh` and `eval/leaderboard.py` for correctness and device timing. Use `eval/ncu_run.py` for diagnostics where available. [MEASURED, `arch_baseline.json`] The official B200 scoring baseline `T_b` is 0.030277095360309616 ms across the full workload group in the `cupti_kernel_span` device window. The retained full-pass submission is the dispatch control.
- **Equivalence judge** — The configured device target is the geometric mean of the card's per-workload `T_SOL` values, approximately 12.2853× faster than the measured `T_b` [ESTIMATE, ratio of the two group readings]. Preserve the per-call, cold-L2 device window. Use complete official B200 coverage and verified SOL for ranking and promotion.
- **Hardware** — Target B200 (CC 10.0, SM100/SM100a, 148 SMs). Use local GB300 (CC 10.3, SM103) for correctness, compatibility and diagnosis. The repository B200 profile gives nominal HBM bandwidth of 8 TB/s and a dense FP8 tensor peak of 5 PFLOP/s [ESTIMATE, specification ceilings]. This dispatch uses BF16 storage and scalar FP32 arithmetic. Apply the B200-normalized capacity ceiling of 1.0 to its actual operation and dtype.
- **Resource envelope** — Per `prior/HARDWARE.md`, cap shared memory at 48 KiB default or 227 KiB with opt-in per CTA and 228 KiB per SM including concurrent CTAs. Cap registers at 65,536 per SM and 255 per thread. Respect 64 warps, 2,048 threads and 32 CTAs per SM and 1,024 threads per CTA. The portable cluster ceiling is 8 CTAs, with up to 16 only under explicit SM100 support and opt-in. Cap TMEM at 512 columns per SM with allocation granularity enforced and HBM at 180,000,000,000 bytes including the harness, allocator, native allocations and runtime headroom. Use the strictest residency bound. Obtain the SM count at runtime and clamp it to `FK_TARGET_SMS` when set (148 locally) for SM-sized grids, splits and workspaces.

target_ms: 0.002464496
target_window: device

## 1. Problem contract (Math Spec)

- **Signature** — `run(hidden_states, residual, weight, output)`. `hidden_states`, `residual` and `output` are BF16 tensors of shape `(B, H)`. `weight` is BF16 with shape `(H,)` and broadcasts across rows. Respect the actual tensor strides, write the complete destination and preserve the inputs.
- **Definition** — Let \(s_{ij}=\mathrm{FP32}(h_{ij})+\mathrm{FP32}(r_{ij})\). Compute the row scale \(a_i=(\epsilon+\frac{1}{H}\sum_j s_{ij}^2)^{-1/2}\) in FP32. The destination is \(\mathrm{BF16}((s_{ij}a_i)\mathrm{FP32}(w_j))\). The Worked Example gives the card's feature extent and epsilon.

## 2. Decision DAG + phase order

| Phase | Decision order | Exit |
|---|---|---|
| M0 — Runnable SM100 dispatch and workload coverage | D0.1 → D0.2 | M0-gate on its own row |

Use the measured board device window in §0 and the full-pass control in the Worked Example. The board timing baseline has no NCU signature. Use synchronized replay and device activity to verify dispatch and coverage.

## 3. Decision details

### D0.1 Establish the SM100 dispatch and workload-coverage foundation

- **Action** — Deliver a single-launch Triton dispatch with a stride-aware SM100-compatible path, informed by source-hash-matched replays against the retained full-pass control.
- **Purpose** — Locate the first observable failure stage and restore complete official B200 timing coverage while preserving the BF16/FP32 math and destination-passing contract.
- **Trigger condition** — The run exhausted before its first delivery because the milestone was absent. Both the latest completed trial and the strongest incomplete trial have an unattributed official runtime error. Replay the cases in Worked Example order before tuning.
- **Cost** — Layout checks add dispatch work. A general-layout branch may give up wide accesses [ESTIMATE]. CTA-local reduction retains FP32 state and can require compiler-managed scratch. Verify selected binaries against the B200 envelope in §0. Local replay and SM100 cross-compilation establish different parts of compatibility. The official coverage receipt decides whether the repair worked on B200.
- **Depends on** — None.

**Dispatch and topology contract** [VERIFY: correctness]

- Use one fused operator kernel per nonempty call [ESTIMATE, based on the full-pass control's source-inspected topology]. Each CTA owns disjoint output elements and computes the full FP32 row statistic for the elements it writes. Keep the statistic, partials and output intermediates CTA-local from the input sum through the BF16 store. The intermediate MMA consumption-path ledger is empty. The only shared scratch permitted is compiler-managed CTA reduction scratch for the current row. There is no cross-CTA workspace or TMEM allocation.
- Select a specialization only when the runtime device, dtype, all operand and output strides, pointer alignment and compiled launch requirements support it. Use the general-layout path for valid tensors outside the specialization predicate. Launch on the active device and stream. Choose any repair predicate from the observed failure prerequisite. Exercise both sides of that predicate and apply it to all matching shapes and layouts.
- [SYNC: none] The reduction is internal to a CTA without a separate supply role. [GATHER: none] Addresses derive from tensor metadata. [PHASE: none] There are no cooperating consumer warpgroups.

**Replay and attribution**

- For each failed UUID in the Worked Example, run the exact archived trial, full-pass seed and repaired candidate on equivalent card-generated buffers with the same inputs, destination layout and runtime prerequisites. Verify SHA-256 before replay. Use coordinator-run replay evidence for archived paths outside the student's read allowlist. If an exact replay cannot run, record the blocker and continue with the seed and candidate. Label locally reconstructed buffers and report any unknown official layout or allocator metadata.
- For each case record the runtime and target architecture, selected dispatch, device and stream, grid and block, and compiled register and shared-memory usage where available. For every input and output record dtype, shape, strides, storage offset and pointer residue modulo the branch's required alignment, on both correctness and harness-shifted timed allocations. Also exercise a valid shifted or strided diagnostic case that crosses the alignment or stride predicate.
- In a fresh process and on warm reuse, record the first observable failure and its error or missing-activity evidence across import, compile or module load, launch submission, explicit synchronization, then unchanged timing. Keep tracing and diagnostic synchronization outside official timing calls. If local runs pass, record which stages were exercised and leave the official failure unattributed pending B200 evidence. Compare against the pending trial in the Worked Example before exporting a candidate so the repair tests a distinct path or prerequisite.

### D0.2 Verify and bound the scalar reduction on the delivered dispatch

- **Action** — Apply the scalar reduction contract below to the selected Triton branches in the Worked Example, using the retained full-pass dispatch as the SM100 comparison.
- **Purpose** — Expose the order of the row-statistic handoff, the footprint of its shared scratch and the live state across it so replay can test a concrete reduction difference.
- **Trigger condition** — Run on the two official error replays in Worked Example order once D0.1 identifies the selected branches. Test the reduction on the delivered dispatch with launch geometry and layout predicates held fixed for the initial comparison.
- **Cost** — Earlier weight issue can cover reduction latency and increases the live overlap with the retained FP32 fragment [ESTIMATE]. The warp exchange costs CTA-local shared memory and a rendezvous when multiple warps contribute. Account for every concurrent row and CTA using compiled SM100 resources, including padding, per §0.
- **Depends on** — ⇐ D0.1.

**Scalar reduction contract** [VERIFY: correctness]

- Preserve the dependency order from complete FP32 lane accumulation through the warp fold, warp-partial publication, CTA rendezvous, scratch read and FP32 scale to weighted BF16 storage. A single-warp row can keep the fold in registers. A multiwarp row has one row-local FP32 partial per contributing warp. Only the warp-partial exchange uses shared scratch. Keep the row statistic and output fragments CTA-local.
- **Fragment lifetimes** — During input accumulation, allow transient input and conversion fragments, FP32 sums of squares, owned output sums and address state. During the warp fold and exchange, allow the partials, owned output sums, any in-flight weight loads and address state. During scale formation, retire the partials as they fold into the row scalar. During the epilogue, allow the scale, owned sums, weights, addresses and BF16 store fragments. End each consumed FP32 output fragment's live range at packing. Values for unowned output columns expire after their last reduction use.
- **SM100 candidates** — [ESTIMATE, based on the control transcription below] Test issuing weight loads during input accumulation for the sliced branch and near the warp fold for the full-row streaming branch. Test a predicated scalar partial write and a contiguous grouped read after the rendezvous. Use the control's per-segment live-GPR peaks as upper bounds to test for the non-accumulator set. They conservatively include accumulator words. Use the corresponding allocated-register readings as candidate ceilings with the same residency account. For other CTA layouts, derive a row-local fragment and scratch budget from actual ownership and check the full CTA footprint against §0. To reduce a budget overrun, shorten weight overlap first, then retire unowned values sooner or shorten the packed-store live range. Persistent spills or an inability to stay within the B200 envelope falsify the candidate.
- **Evidence** — Cross-build the selected SM100 branches and record the source hash, compiler version, cubin hash and entry. Record instruction order and shared read/write opcodes, widths and counts with PC ranges. Record live fragment classes and peak live GPRs by segment, allocated registers, shared bytes and spill metadata. Compare each row against the control and any source-hash-matched archived trial evidence available through the coordinator. Use a focused replay probe to check the row-partial dependency, scratch scope, spill status and synchronized correctness on the card and harness-shifted allocations. Record a missing archived build or runtime observation as an evidence gap. Attribute an official error only to a reproduced or grader-reported failure stage.

### M0-gate

- [ ] **Entry prerequisite** — A whole-machine smoke certificate covering every selected variant at the actual workload shapes, with successful synchronized GB300 launches for the frozen group and the layout diagnostic, plus an SM100 cross-build for each selected branch.
- [ ] [VERIFY: correctness] **Correctness** — The unchanged card judge and integrity checks pass for the full group.
- [ ] [VERIFY: correctness] **Mechanism-verification line** — The replay probe verifies the expected branch from measured stride and pointer metadata, synchronized output, and the B200-safe resource footprint. Verify one operator kernel per nonempty call in the activity trace [ESTIMATE, full-pass control's source-inspected topology]. The unchanged timing run must record finite positive device spans on all card workloads, including both replay cases on shifted buffers. Match the full-pass control's coverage [MEASURED, official submission 106240]. A wrong branch, failed synchronization or missing device activity keeps this line open.
- [ ] [VERIFY: correctness] **Scalar reduction mechanism-verification line** — Require a passing D0.2 replay probe for both cases. It must verify the FP32 fold and synchronized card-correct output on ordinary and harness-shifted buffers. For a multiwarp row, verify the scratch belongs to that row and all contributors publish before consumption. Verify zero register spills in the selected SM100 cross-builds [MEASURED comparator, submission 106240 cross-build in Worked Example] and a B200-safe launch footprint. Attach the issue, scratch and liveness comparison to the probe verdict.

**Official repair criterion** — Submit the locally qualified source through the campaign coordinator and record its official B200 submission ID, source hash and verified result. Coverage is repaired only when that exact source passes with 14/14 timed [MEASURED comparator, submission 106240]. While the official result is pending, report local gate status and pending repair confirmation separately. Keep the established full-pass seed until a stronger full-pass score is confirmed.

**Gate rulings** — Record PASS on one line with [MEASURED, job or submission] evidence. Use DEFERRED only with a measured reference pass in the same envelope, measured local nonresponse with a mechanism explanation, and a named later gate that owns and can falsify the lever. Correctness, coverage and structural completion stay binary. Use INFEASIBLE under §6. Use N/A only when runtime evidence establishes structural inapplicability, then remove the line. Give every deferred line a final PASS or INFEASIBLE ruling at its last structural gate.

## 4. Known dead ends

| Scope | Evidence | Consequence |
|---|---|---|
| Current run | [MEASURED, `run.log`] Iteration 0 exhausted with no milestone, delivery or evaluation. | The runtime errors in the Worked Example still require stage attribution. |

## 5. Global correctness / performance gate

- **Correctness** — Apply the unchanged `eval/leaderboard.py` SOL judge, including its shape, dtype, numeric health and integrity checks. For this card the per-element bound is `abs_error <= 0.01 + 0.01 * abs(reference)` with a required matched ratio of 0.99, as specified by the harness defaults.
- **Timing health** — Verify `performance.workloads` covers the frozen group and `device_window_basis` equals `cupti_kernel_span` before comparing the device geometric mean to §0. Route missing activity back to D0.1 replay. M0 uses smoke, correctness and mechanism checks for acceptance.
- **Official objective** — [MEASURED, `prior/baseline-b200.json`] Match or exceed 0.975342 SOL, public submission 104625, with full B200 coverage. Consult `prior/B200_CAMPAIGN.json` for the most recent completed results and pending sources. Use GB300 readings for diagnosis and official B200 readings for ranking.

## 6. Rules

- **Delivery** — Follow phase order and record the gate on its own row. Build-phase delivery is NEUTRAL with compile and GPU smoke self-checks. Mount launch-sensitive mechanisms separately and smoke each addition. After green, record one reading per delivery and its source. Revert clear regressions outside declared companion groups. For a bundle record shared budgets and knobs, join decision IDs with `+`, and attribute its measured outcome to the combination.
- **Failure response** — If the same multi-decision bundle fails whole-machine twice in a row, unbundle it. A temporary conservative form after that trigger carries `[PLACEHOLDER: <decision id> → <real form>]`. Restore each mechanism separately after green, record `[RESTORED: <decision id>]`, and clear the ledger before closing the gate.
- **Freeze** — Preserve the DPS signature, accepted resource topology, workload definitions, integrity checks and timing protocol.
- **Evidence and sources** — Label readings [MEASURED] with provenance and predictions [ESTIMATE] with their basis. Read this milestone, the supplied card and baseline, `prior/` and relevant `hw_kb/` entries. Follow the configured restrictions on oracle and reference paths. Replay historical artifacts through the coordinator when those paths are restricted. Use the supplied seed as an execution control and check `prior/SOURCES.json` for license provenance before any reuse. Reject disallowed source copying, online code in milestones, probes or KB entries, implementation bodies in this milestone and benchmark or judge edits.
- **INFEASIBLE** — Compare each missed metric to the reference and establish the limiting mechanism. The driver stops on a meta `cause_class: INFEASIBLE` with BLOCKED reachability and `floor_opt > target × 1.20`, the driver stop rule.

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

- **Frozen card** — `eval/leaderboard/problem.json` specifies H = 4,096 and ε = 1e-5. For the default dense layout the row tensors have element strides `(4096, 1)` and the BF16 weight has stride `(1,)`. Record observed metadata at replay time. The local timing allocator shifts in 256 B units, with a maximum per step of 2,048 B, from the constants in `eval/leaderboard.py`.

| Workload | Batch | Workload | Batch |
|---|---:|---|---:|
| wl0 | 7 | wl7 | 16 |
| wl1 | 1 | wl8 | 10,827 |
| wl2 | 34 | wl9 | 8,804 |
| wl3 | 170 | wl10 | 63 |
| wl4 | 14,418 | wl11 | 79 |
| wl5 | 11,832 | wl12 | 14,509 |
| wl6 | 64 | wl13 | 15 |

- **Control** — [MEASURED, official submission 106240] 0.840895 SOL, 14/14 timed. `prior/submission.py` matches SHA-256 `c6ed164c7847f4451b420d5ea346b31ca954dc5f3231b833f1d020126d45d837`. Source inspection gives the control's contiguous fast-path requirement of 32 B alignment for every tensor, with a stride-aware path for alternate layouts. At wl5 the aligned control uses a full row per CTA and 128 threads. At wl0 it uses four disjoint slices per row and 256 threads per CTA. These readings identify the control branches for replay.
- **Replay order** — [MEASURED, `prior/B200_CAMPAIGN.json`] The grader reported `RUNTIME_ERROR` with no stage detail for both rows. Submission 107636 independently missed wl5, reinforcing the first replay's priority. Exact trial blobs are `kernel.py` at the listed archived student commits. The commit locators are coordinator provenance for restricted archives.

| Order | Workload and UUID | Official trial | Source SHA-256 and archive provenance |
|---|---|---|---|
| First | wl5 `06936f65-e175-42d8-a90d-8b59e38a346d` | 107782, 0.725997 SOL, 13/14 timed | `acbca9c29e0191a386e27ac326024960ceb83bb4dbd588664ed0fe7c13ff5686`, run `261127-225518-ab2f` commit `a670ea514f0d13246b269abde4bd7fd62c3ded18` |
| Second | wl0 `9f5150a0-744c-4699-a970-f15b0ea14a38` | 107464, 0.739104 SOL, 13/14 timed | `d6336e412af374b2b1eb371622673f3f852432bfae92ffd05677d828b8cb79bc`, run `261127-163052-eda5` commit `c8da9427466a837c6b34a8fa3ab1a892111c087c` |

- **Scalar replay priority** — [MEASURED, live official feedback] Submission 107806 also reported `RUNTIME_ERROR` on wl5, with 0.734528 SOL and 13/14 timed. Keep wl5 first. [MEASURED, `prior/B200_CAMPAIGN.json`] The wl0 trial 107464 already attempted a CTA barrier and warp-partial scratch. Compare the full dependency order and fragment lifetimes before attributing any difference in coverage.
- **SM100 evidence for D0.2** — [MEASURED, source-hash-matched 106240 cross-build] NVRTC 13.2 compiled the retained native control for `sm_100`, cubin SHA-256 `900fd439eb5bb3d23455d1fda704bbb8f7cc09af06ab6417cc6d1c306ab81706`. Both entries show packed FP32 accumulation, `SHFL.BFLY` with FP32 addition, a predicated scalar 32-bit `STS`, `BAR.SYNC.DEFER_BLOCKING`, then `LDS.128`. The retrieved partials feed the FP32 scale through `MUFU.RSQ`, then the weighted epilogue, BF16 pack and global store. Static issue order comes from `nvdisasm` 13.1.115. `cuobjdump` reports zero stack and local bytes for both entries, and the disassembly has no local spill accesses.

| Replay and control entry | Weight issue relative to the scalar fold | Row scratch and access footprint | Live GPR peaks by segment | Allocated GPRs/thread and total shared bytes/CTA |
|---|---|---|---|---|
| wl5, `streaming_rows` | Input loads issue first. Weight loads at `0x0780–0x07e0` span the end of the lane fold and start of the warp fold. | 16 B of FP32 warp partials. One predicated `STS`, one CTA barrier, one `LDS.128` at `0x0880–0x08a0`. | 58 / 55 / 54 / 56 | 63 / 1,040 B |
| wl0, `quartile_rows` | Input loads issue first. The owned-slice weight load at `0x01a0` precedes FP32 lane accumulation and stays live across the warp fold. | 32 B of FP32 warp partials. One predicated `STS`, one CTA barrier, two `LDS.128` at `0x0510–0x0540`. | 34 / 34 / 34 / 30 | 40 / 1,056 B |

- **Live-range measurement** — [MEASURED, same SM100 cross-build] Read the GPR column of `nvdisasm -lrm count`. Segments are entry to first shuffle (exclusive), first shuffle through last shared read, the following instructions up to first output multiply (exclusive), and first output multiply through last global store. The counts include accumulators and exclude uniform and predicate registers. [ESTIMATE, D0.2 candidate] Use those peaks as conservative segment caps and the allocated GPR readings as ceilings to test for the matching control layouts.
- **Control runtime check** — [MEASURED, `notes/replay_dispatch.py`, GB300] The same source synchronized on both original and harness-shifted buffers. Each workload produced one activity for the expected control entry and a positive `cupti_kernel_span`. The SM100 readings characterize a cross-build of the source. The official runtime evidence is the submission receipt above.

- **Pending control for duplicate avoidance** — Submission 107748 is pending in `prior/B200_CAMPAIGN.json`. The recorded source already exercises the single-launch FP32 reduction, stride-aware fallback, local whole-group smoke and SM100 cross-build. Use the exact failed-source replay and first-stage attribution to direct this repair.
