# rsi-fb-021 milestone

## 0. Problem statement and target

- **Operator** — row-wise RMS normalization with a shared per-column weight, as defined by `eval/leaderboard/problem.json`. The fixed workload set is in Worked Example.
- **Reference** — the frozen definition reference is the correctness golden. `eval/bench.py` runs the SOL-ExecBench judge and timer through `gpu_entry.sh`. The timing baseline is the B200 board's group geometric mean of `T_b`, **0.0076307186 ms** [MEASURED, arch_baseline.json]. The window is the CUPTI device span of one operator call, with destination allocation outside the student call (`window.toml`). This run has no reference NCU profile.
- **Target** — match or exceed the recorded B200 SOL leader [MEASURED, prior/B200_CAMPAIGN.json]. The RSI timing target is the geometric mean of the same board rows' `T_SOL` values [MEASURED, eval/leaderboard/problem.json]. Official B200 SOL and the RSI timing target are judged separately.

target_ms: 0.0011047816
target_window: device

- **Hardware** — B200 SM100 is the grading target, with 148 SMs [MEASURED, run hardware policy]. GB300 SM103 is the local compilation and correctness platform [MEASURED, run hardware policy]. Apply the B200 limits in `prior/HARDWARE.md` locally, including its effective SM-count rule for any per-SM sizing. Use official B200 results to decide performance gains.

## 1. Problem contract (Math Spec)

- **Signature** — `run(hidden_states, weight, output)` writes the preallocated destination. `hidden_states` and `output` are contiguous row-major BF16 tensors of shape `[N, H]`. `weight` is a contiguous BF16 vector of shape `[H]`. The definition fixes `H` and epsilon as listed in Worked Example.
- For every valid row `i`, compute the FP32 mean `m[i] = sum_j(float32(hidden_states[i,j])²) / H` over all its columns. The output at `(i,j)` is the BF16 cast of `(float32(hidden_states[i,j]) / sqrt(m[i] + epsilon)) * float32(weight[j])`, with FP32 normalization and weighting.

## 2. Decision DAG + phase order

| Phase | Delivery | Closing gate |
| --- | --- | --- |
| M0 | Root decision **D0.1** qualifies the existing B200-verified seed and produces a synchronized whole-workload smoke certificate. **D0.2** certifies the seed's issue sequence and segmented register budget. | **M0-gate** as a separate ledger row after both certificates. |

## 3. Decision details

### D0.1 Qualify the verified seed [VERIFY: correctness]

- **Action** — Keep the checked-in seed as the runnable foundation and qualify its normal `run` entry point using a driver `PROBE_REQUEST` for a launch-only script under `notes/`.
- **Purpose** — Establish the first locally verified delivery and locate failures by workload, execution stage, and seed launch route.
- **Trigger condition** — At M0 entry with an empty trajectory, check `kernel.py` against the fully timed seed hash in `prior/B200_CAMPAIGN.json`. Exercise the official workloads in Worked Example's order, beginning with the cases that returned runtime errors for the later submission.
- **Cost** — A compile and synchronized launch check on the real card tensors for each workload, followed by the closing evaluation. Dispatch and trace collection for the probe stay outside the timed operator.
- **Depends on** — None. This is the root decision.

**Seed architecture contract [ESTIMATE, inspected seed source pending verification on the delivered tree]**

- A single fused, nonpersistent row-tiled launch writes the destination directly. Each CTA handles a disjoint contiguous row tile and owns those rows' complete column reductions. The launch grid is the ceiling of row count divided by rows per CTA. Use the seed's tile, warp and vector regimes in Worked Example. The full-tile route requires divisibility by the tile height. The alternate route predicates both activation reads and destination writes on valid rows. The empty-row call launches no kernel.
- Each row's values stay thread-local in FP32 through reduction and weighting. The reciprocal RMS is a per-row temporary, and the destination is written in BF16. Weights are shared across rows by column. The intermediate ABI, MMA consumption-path ledger, explicit shared exchange buffer inventory, TMEM use and global scratch are all empty. The reduction uses lanes within a warp. `[SYNC: none]` `[GATHER: none]` `[PHASE: none]`
- Check compiled resource metadata where exposed against B200 limits before benchmarking. Derive residency from the tightest thread, warp, CTA, register and shared-memory limit. A launch outside its predicted route or the B200 envelope falsifies conformance. This grid is sized by row count. There is no per-SM scratch or persistent scheduling.

**Build self-check**

- In `notes/`, use the card's workload views, input generation, and destination allocator from `eval/leaderboard.py`. Invoke the public DPS entry and synchronize the device after each call. Print workload ID, shape and expected route before starting the call. Record successful completion only after synchronization. Keep input and output allocation outside the call trace. Collect the observed kernel count and identity from a CUDA device activity trace of that call. Use launch dimensions and compiled specialization metadata where available to check the dispatched grid and tile variant against the seed predicates.
- Check all official workloads on the same delivery tree. On failure record the first failing workload and whether compilation, launch or synchronization failed. For a CUDA launch fault, use the crash-triage probe in `agent/student.md` before retrying. Emit `PROBE PASS max_diff=n/a` only when every case completes and passes the launch footprint check. File D0.1 with the probe evidence. The kernel already exists in the checked-in tree.

### D0.2 Certify the seed schedule and segmented live-set budget [VERIFY: correctness]

- **Action** — Extend the seed smoke evidence with a driver probe that certifies the per-row schedule and segmented register bounds on each exercised route.
- **Purpose** — Complete D0.1's architecture contract by recording which fragments coexist and which dependencies order their consumption.
- **Trigger condition** — After D0.1's synchronized smoke passes on the verified seed, collect the paired issue sequence and live-set reading before M0 closes.
- **Cost** — Disassembly and live-range analysis of the synchronized launch variants and their SM100 cross-builds. The segment caps in Worked Example account for live per-thread GPR words and include any interleaving across rows.
- **Depends on** — ⇐ D0.1.

**Issue sequence and permitted coexistence** [MEASURED, verified-seed SASS audit in Worked Example]

| Segment | Required order and live fragments |
| --- | --- |
| Input issue | Load each activation fragment before its contribution to that row's sum of squares. Weight fragments may arrive independently and must be ready at their weighting use. Packed input fragments, load and store addressing, and any row guards can coexist. |
| Local and warp reduction | Accumulate the row's squares in FP32 and finish the within-warp shuffle/add chain before computing that row's reciprocal RMS. Keep the row's activations for normalization. The non-accumulator set can include activation and weight fragments, converted values, addresses, row guards, and pending outputs from other rows. |
| Normalize and store | Apply the row's reciprocal RMS and column weights, then pack to BF16 and store directly. The row scale, input fragments, packing temporaries, and output addresses and guards can coexist with other rows' work. End each upstream representation at its last conversion or arithmetic use. After packing a fragment for store, its FP32 result is dead. |

- **Asynchronous overlap** — N/A [MEASURED, same SASS audit]. The seed uses ordinary register loads and warp shuffles with per-row data dependencies. There is no asynchronous copy or MMA chain, commit/wait target, or pipeline prewarm. Interleaved issue across rows follows the same per-row dependencies.
- **Probe** — Use the smoke's workload and dispatch evidence to associate each route with its launched GB300 cubin and cross-compiled SM100 cubin. In `notes/`, record the per-row dependency order and peak live GPR words in the Worked Example instruction windows. Issue `PROBE PASS max_diff=n/a` only after each exercised route satisfies the sequence and segment caps on both build targets and shows zero spills and no async pipeline. If a cap or spill check fails, inspect duplicate input representations and output lifetimes first, then address and mask lifetimes. Report any remaining mismatch by route and segment.
- **Future reopen candidate** — Fold the schedule and live-set checks into D0.1's original smoke certificate if a later verdict probe supplies a reopen price [ESTIMATE, both checks share the same launch and route evidence].

### M0-gate — mandatory closing Gate

- [ ] **Prerequisite** — Passing whole-machine smoke certificate for the delivery tree. Each official workload lowered and completed a synchronized launch at its real shape.
- [ ] **Correctness [VERIFY: correctness]** — All card workloads pass the frozen SOL-ExecBench correctness protocol in the closing whole-machine evaluation with full workload scope.
- [ ] **Mechanism-verification line [VERIFY: correctness]** — The GPU probe records one completed normalization kernel per nonempty official call and covers each seed launch route used by the card [ESTIMATE, inspected seed topology]. Match the seed's full-workload coverage [MEASURED, B200 submission 106241]. A missing route, extra kernel or failed synchronization keeps the gate open. Use the probe's per-workload CUDA activity counts and driver verdict for evidence.
- [ ] **Schedule and live-set conformance [VERIFY: correctness]** — Require D0.2's driver probe PASS on the same tree for the full route set. A missing route, broken per-row dependency, unexpected async pipeline, spill, or segment above its cap keeps the gate open.
- [ ] **Architecture conformance** — The same tree satisfies the row-tile grid and tail predicates, preserves the direct DPS data flow, and stays within B200 limits. Record available compiled metadata for the exercised variants and the SM100 compatibility check. The gate's device-time reading is recorded against the board baseline for diagnosis.

**Gate rulings.** Record each clean PASS in one line with `[MEASURED, job <id>]`. Remove a line as N/A only if runtime evidence shows structural inapplicability. DEFERRED requires measured reference reachability in the same envelope, measured nonresponse to the local levers with a mechanism explanation, and a named later gate whose planned lever can falsify that explanation. An INFEASIBLE ruling follows §6. Resolve all deferred lines by the final structural gate.

## 4. Known dead ends

The current trajectory is empty. The prior submission failures in Worked Example set probe order. Their cause is open.

## 5. Global correctness / performance gate

- The card's stock SOL-ExecBench evaluation owns the tolerance, randomized rounds, integrity checks and workload coverage. Its componentwise error bound is `abs_error <= max_atol + max_rtol * abs(reference)`, subject to the card's matched-ratio verdict. Defaults are listed in Worked Example.
- M0 requires correctness and architecture conformance. Keep the single-call group device geometric mean alongside the baseline in §0. The absolute latency target governs the RSI run objective and the official B200 SOL objective uses fully timed B200 results.

## 6. Rules

- Land the build self-check with the delivery. File the gate as its own row. Before the first green gate the build record is NEUTRAL and the smoke probe supplies the launch evidence. After green, use the driver's per-commit readings and keep changes that meet the watermark within measurement noise. A reused gate reading must come from the same evaluated tree.
- If changes are bundled, join their IDs with `+` and record shared resources and knobs. A bundle receives one ruling. Mount each new launch-risk mechanism individually with its own smoke. If the same bundle FAILs twice in a row, unbundle it. Any temporary form requires the trigger and placeholder/restoration records defined in `agent/student.md`. Close a gate only when the placeholder ledger is clear.
- Freeze the signature and resource topology after M0. Use [MEASURED] with the job or board source for readings and [ESTIMATE] with the basis for derived predictions and unverified parameters.
- Read the current workspace seed, the supplied prior snapshot and its provenance, frozen card, milestone and certified KB. The seed is already checked in. `prior/SOURCES.json` records an unknown license for the archived copy. Keep the original/reference implementation paths and other branches listed by the card or student prompt out of scope. Public technical material may inform mechanisms in original wording. An implementation body or copied online code voids the submission under L0. Leave the frozen harness and timing protocol intact.
- Before INFEASIBLE, compare gate metrics with the reference in the same resource envelope. A reference PASS in that envelope rules out this claim. Send a stop through meta's INFEASIBLE diagnosis only if the reachability counter-proof establishes `floor_opt > 1.20 × target` [ESTIMATE, policy threshold].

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

- The definition specifies `H = 128` and `epsilon = 1e-6` [ESTIMATE, fixed values from `eval/leaderboard/problem.json`]. The frozen judge uses `max_atol = max_rtol = 1e-2` and `required_matched_ratio = 0.99` [ESTIMATE, evaluator configuration in `eval/leaderboard.py`].
- The checked-in seed matches submission **106241**, SHA-256 `97b9609b438be1a8a48a5409257842b0eddb9fc772b53041b1bf8e243f577cf3`, with **14/14** timed and SOL **0.64291** [MEASURED, prior/B200_CAMPAIGN.json]. The campaign best is **0.660685** at **0.004544 ms** (submission **106090**), and the recorded leader is **0.79982** [MEASURED, prior/baseline-b200.json].
- Submission **106726** used a different source hash and timed **11/14** workloads. Its `RUNTIME_ERROR` rows contain empty details [MEASURED, prior/B200_CAMPAIGN.json]. The corresponding seed routes below are source-derived expectations for the new probe.

| Positive row count `N` [ESTIMATE, seed dispatch] | Rows per CTA | Warps per CTA | Elements per lane along the row |
| --- | ---: | ---: | ---: |
| `N <= 512` | 4 | 2 | 16 |
| `512 < N <= 4096` | 8 | 4 | 16 |
| `4096 < N <= 131072` | 32 | 2 | 8 |
| `N > 131072` | 16 | 4 | 8 |

| Smoke order | Workload | Rows [MEASURED, frozen card board workload] | Priority route [ESTIMATE, seed dispatch] |
| ---: | --- | ---: | --- |
| 1 | wl10 | 396256 | Large full tile, 24766 CTAs |
| 2 | wl11 | 49532 | Mid-size masked tail, 1548 CTAs |
| 3 | wl13 | 256 | Small full tile, 64 CTAs |
| 4 | wl0 | 192 | |
| 5 | wl1 | 24 | |
| 6 | wl2 | 32 | |
| 7 | wl3 | 4 | |
| 8 | wl4 | 1088 | |
| 9 | wl5 | 136 | |
| 10 | wl6 | 2528 | |
| 11 | wl7 | 316 | |
| 12 | wl8 | 520128 | |
| 13 | wl9 | 65016 | |
| 14 | wl12 | 2048 | |

**Seed schedule and live-set readings** [MEASURED, locked GB300 seed audit and SM100 cross-compilation, `/tmp/seed-schedule-audit.vL1m4rD6/launch.log` and `/tmp/seed-schedule-audit.vL1m4rD6/liveness.log`]

- Disassembly shows vector global register loads, local square accumulation, warp shuffle/add, reciprocal square root, weighting and BF16 packing, then vector global stores for each valid row. The narrow-vector full-tile route issues all inputs before reduction. Both wide-vector full-tile routes issue the second weight fragment after the reciprocal RMS. The masked route interleaves later predicated activation loads and early output stores with reductions for other rows. The masked route retains the valid-row checks on its activation loads and destination writes. No local spill instructions or async copy/MMA pipeline are present in the exercised binaries.
- Each triple gives maximum simultaneous GPR words per thread in the load window (entry through the last input load), reduction window (first square through the last reciprocal RMS), and normalize/store window (first reciprocal RMS through the last output store), in that order. Windows overlap when issue is interleaved. The readings include reduction accumulators, so each value is a conservative cap on the non-accumulator set for its window. Predicate and uniform registers are counted separately by the disassembler. The SM100 numbers are static cross-build evidence.

| Exercised route (rows/CTA, warps/CTA, elements/lane) | GB300 launch build caps (load / reduction / normalize-store) | SM100 cross-build caps (load / reduction / normalize-store) |
| --- | ---: | ---: |
| Full tile (4, 2, 16) | 31 / 30 / 31 | 31 / 30 / 31 |
| Full tile (8, 4, 16) | 31 / 30 / 31 | 31 / 30 / 31 |
| Full tile (16, 4, 8) | 19 / 28 / 27 | 19 / 27 / 26 |
| Masked tail (32, 2, 8) | 63 / 70 / 70 | 63 / 70 / 70 |
