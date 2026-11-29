# Fused Add + RMSNorm milestone

## 0. Problem statement and target

Deliver the FlashInfer-track fused add and RMSNorm operator over the fixed workload group in the Worked Example. The card uses the definition's eager PyTorch reference for correctness. The B200 board's scoring baseline `T_b` supplies the same-boundary device timing comparator. Sources are `eval/leaderboard/problem.json`, `eval/bench.py`, `window.toml`, and `arch_baseline.json`.

target_ms: 0.0022762462
target_window: device

- [MEASURED, B200 board archive] The geometric mean of `T_b` is 0.0120323965 ms on the card's CUPTI device window. The target is the geometric mean of the board's published `T_SOL` values over the same calls. [ESTIMATE, board SOL times] This is about 18.92% of the measured `T_b`.
- [MEASURED, official B200] The campaign objective is SOL ≥ 0.863498 (leader #104626). Submission #106583 is the full-coverage control at 0.678822 SOL. The inherited `kernel.py` matches `prior/submission.py` and the seed digest in `prior/B200_CAMPAIGN.json`.
- Use the SM100 path on B200 and SM103 on the local GB300. Use GB300 for correctness, compatibility and diagnosis. Normalize each operation and dtype to the B200 capacity ceiling of 1.0 per `prior/HARDWARE.md`. This path uses BF16 I/O and FP32 arithmetic without tensor MMA or a four-bit format.
- B200 launch envelope from `prior/HARDWARE.md` includes 148 SMs, at most 1,024 threads per CTA, 48 KiB shared memory per CTA without opt-in, and 228 KiB per SM. Apply the 65,536-register and 64-warp per-SM limits and verify compiled allocation and residency. Count allocations against the 180,000,000,000-byte HBM budget. Apply `FK_TARGET_SMS` clamped to the runtime SM count for any SM-sized scheduling resource.

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(hidden_states, residual, weight, output)`. The first two tensors and the output are row-major `B × H` BF16. The BF16 weight vector has length `H` and is shared across rows. The inputs are read-only.
- For each row, let $v_j=\mathrm{FP32}(hidden_j)+\mathrm{FP32}(residual_j)$ and $s=(H^{-1}\sum_j v_j^2+\epsilon)^{-1/2}$. The output at column $j$ is the BF16 rounding of $(v_j s)\,\mathrm{FP32}(weight_j)$. The fixed epsilon and dimensions are in the Worked Example.

## 2. Decision DAG + phase order

`M0 → D0.1 → D0.2 → M0-gate`

M0 establishes a runnable striped launch with the card's complete correctness coverage. The gate is a separate row after delivery.

## 3. Decision details

### D0.1 Isolate the striped launch

- Action: Use the seed as the control and test a standard, attribute-free CTA launch for its aligned four-stripe dispatch, holding the callee, grid, block, argument ABI, stream, dispatch predicate, alignment fallback, and device computation fixed.
- Purpose: Test whether the extended launch path and its cluster attributes account for the official runtime failures while preserving the reduction and disjoint stripe writes.
- Trigger condition: [MEASURED, official B200] #107665 reported 0.508026 with 6/8 timed and runtime errors on the two cases ordered in the Worked Example. #106685 reported 0.549072 with 7/8 timed and the same first case failing. The grader gave no launch error detail. The campaign history records a reduction-fold change in #107665. Start with the recurring failure, then the other failure, and hold the device body fixed within each launch comparison.
- Cost: [ESTIMATE] Removing cluster placement can weaken cache locality when stripes were co-scheduled. The CTA count, redundant FP32 row reductions, output ownership, and kernel resource allocation are held fixed. The candidate uses CTA-local reduction scratch, with zero dynamic shared memory, tensor memory, and extra workspace. Check compiled SM100 resources against the B200 envelope before evaluation.
- Depends on: —

- Verification [VERIFY: correctness]. Capture the actual driver launch API, callee, grid, block, attributes, current context and stream, pointer alignment and strides, and synchronized outcome on each paired case. Check that each pair builds for SM100 with the same device kernel and launch dimensions. Run local smoke on SM103. If the exact failed source is available in the allowed inputs, use its digest-matched extended/plain pair for failure reproduction. With the seed pair alone, record compatibility evidence and keep the cause of the historical failures unresolved.
- Launch hypothesis [ESTIMATE]. A reproduced extended-launch failure that clears with the otherwise identical plain launch supports launch attribution. If the plain launch still fails in the same reproduction, investigate the first failing stage before delivery. If both launches pass locally, use the official B200 result to evaluate candidate coverage and score.
- Resource topology. One fused launch per call for the card's nonempty workloads. Each CTA owns its row or disjoint output stripe and reduces the full row in FP32 using CTA-local warp partials. The row sums stay local through the epilogue, with no intermediate ABI, inter-CTA handoff, or MMA consumption-path ledger entries. The inherited CTA-local scratch and compute roles stay fixed in the experiment.
- Handoff protocol [SYNC: none]. The CTA's warp-partial rendezvous belongs to the row reduction.
- Feed form [GATHER: none]. Loads are affine in row and column.
- Consumer phase [PHASE: none]. There is no multi-consumer MMA pipeline.

### D0.2 Certify the CTA reduction and epilogue

- Action: Record the measured reduction and epilogue contract for the aligned striped specialization selected by D0.1. [ESTIMATE] Apply the seed contract to the delivered launch candidate, subject to the paired build self-check.
- Purpose: Make the CTA-local exchange order and its register cost verifiable before freezing M0. This isolates the device mechanism when comparing the two launches.
- Trigger condition: D0.1 has selected its launch and the delivered specialization can be compiled. [MEASURED, official B200] #107665 changed the fold and timed 6/8 workloads, including a runtime error on the case also missed by #106685. #107840 timed 8/8 at 0.669344 SOL against the 0.678822 full-coverage control #106583. Certify the retained fold on the two affected cases before attributing those misses or pursuing a different fold.
- Cost: One FP32 scratch slot per participating warp, owned by that warp's leader from publication through the CTA reload, and one CTA rendezvous per row reduction. The register ceilings and compiled footprint for the affected specialization are in the Worked Example.
- Depends on: D0.1

- Accumulation. Packed hidden and residual inputs and their widening temporaries coexist with the retained FP32 summed values, preloaded stripe weights on output lanes, reduction accumulators and addressing state. The input fragments expire after the add and square accumulation have consumed them.
- Publication and rendezvous. The warp sum and its shuffle temporary coexist with the retained summed values, stripe weights and address state. The warp leader stores one scalar partial to its own scratch slot. The published warp sum and its store address expire at that store. The full CTA reaches the barrier after the stores, including lanes outside the output stripe.
- Reload and scale. Every lane reloads the valid warp partials after the barrier and folds them to the FP32 row sum. The reloaded partials and fold temporaries coexist with the retained summed values, stripe weights and address state. The row sum expires when it has produced the normalization scale.
- Epilogue. Output lanes consume the retained summed values and weights with the row scale. Live fragments are the remaining FP32 values, packed or widened weights, weighted FP32 pairs, packed BF16 results and output addressing state. Each BF16 conversion ends its FP32 result's live range before the stripe store.
- Verification [VERIFY: correctness]. Pair the seed and delivered launch on the affected cases. Record a probe verdict from the compiled store, barrier and reload order, the segment peaks in the Worked Example, and synchronized output agreement on nonzero inputs. Attach the disassembly and live-range counts as report evidence. If a cap or spill check misses, confirm the route and segment boundaries, then repeat with the same toolchain and digest-matched device body. A persistent miss falsifies the candidate contract and goes to the M0 ruling.

### M0 Gate

- [ ] Whole-machine smoke certificate. The delivered source lowers and each selected kernel completes a real invocation over the whole workload group. Include the two affected cases in the documented order and synchronize each launch.
- [ ] Correctness [VERIFY: correctness]. The unchanged card passes every official workload with destination-passing output and the definition reference. See §5 for the numerical criterion.
- [ ] Mechanism-verification line [VERIFY: correctness]. The GPU launch probe confirms the plain launch for the affected dispatch with zero extended-launch attributes, the seed's callee and grid/block geometry, and a successful synchronized completion on both targeted cases. The probe also confirms one kernel per nonempty call. [ESTIMATE, seed launch contract in Worked Example] The change is removal of the extended-launch attributes with no change in CTA count. The board archive has device times and no reference NCU launch signature, so use the recorded seed launch footprint as the structural control.
- [ ] D0.2 mechanism-verification line [VERIFY: correctness]. The paired probe passes the M0 exchange order and segment ceilings against the seed build in the Worked Example. Compare the SM100 builds and verify the GB300 launches agree bitwise between the launch APIs and pass the card tolerance against the reference. [MEASURED, job 1795830767] The delivered SM103 launch profile has zero local load and store sectors. Require zero spill loads and stores and check the compiled footprint against the B200 envelope.

Record a clean line as `PASS: <mechanism> [MEASURED, job N] <reading>`. A correctness PASS with a mechanism miss leaves M0 open for attribution and repair. Record `DEFERRED` only when the reference meets the metric in the same resource envelope, measured local trials show no response with an explanation, and a named later gate owns the receiving mechanism. Correctness and topology are binary throughout. The final gate resolves all deferred lines. Use `INFEASIBLE` only under §6. Use `N/A (workload-structural)` to remove a line only if structural inapplicability is discovered at runtime.

## 4. Known dead ends

| Decision | Symptom | Evidence | Retry precondition |
|---|---|---|---|
| Initial construction | Milestone absent, so the student stopped before evaluation | Iteration 0 diagnosis and empty student ledger | Deliver D0.1 and its M0 gate |

There is no measured RSI optimization dead end in this segment. The official runtime failures motivate D0.1 and have an unresolved cause.

## 5. Global correctness / performance gate

- Use `python3 eval/bench.py --mode correctness` with the unchanged card and all of `eval/leaderboard/problem.json`'s group. The card's SOL tolerance defaults are absolute 0.01, relative 0.01, and matched ratio at least 0.99, with unchanged workload overrides and sanity checks. It checks `|output - reference| ≤ atol + rtol × |reference|` for the matched fraction.
- Record the full-group device-window geometric mean against the archived B200 `T_b` for the RSI timing target. M0 closes on smoke, correctness and launch conformance. Local GB300 time is a diagnostic.
- Official candidate promotion requires all workloads timed on B200 and comparison to #106583's [MEASURED, official B200] 0.678822 SOL. Preserve #106583 as the best confirmed full-coverage artifact until an official result improves it.

## 6. Rules

- The gate row is submitted on its own. Delivery granularity follows the DAG. One implementation change isolates the launch mechanism. During build, each sub-step compiles and passes its relevant probe, with whole-machine evaluation at the gate and build commits recorded as NEUTRAL. Mount high-risk launch mechanisms individually and smoke each mount. If the same multi-decision bundle fails twice, unbundle it and log any temporary placeholder and its restoration before gate closure.
- After the lineage is green, measure every delivery once and record the verdict and evidence source. Revert clear regressions, allowing the documented noise tolerance and declared companion-group intermediate states. A bundled delivery lists its constituent IDs and shared budgets. Its measurement and any revert apply to the bundle as a whole. Retry using smaller groups unless the failed bundle's precondition changes.
- Freeze the interface and delivered resource topology at M0 closure. Follow the phase order and work only on decisions in the DAG.
- Mark measured results `[MEASURED, job N]` or with their official evidence source. Mark analytic expectations `[ESTIMATE]` and give their derivation. Contract constants and hardware limits cite their defining input files.
- Anti-plagiarism. Read the current card's `kernel.py`, `eval/`, `window.toml`, `prior/` and certified `hw_kb/` entries. Respect the recorded source licenses. The sealed reference, paths and URLs denied by `loop.toml`, and other teacher-only artifacts are forbidden. Use public material for concepts only. The runner rejects forbidden reference access or copied code. Hardware-interface usage belongs in the KB.
- INFEASIBLE requires a metric-by-metric reference comparison and a measured reachability case. A metric met by the reference with equal resources cannot justify this ruling. The diagnosis driver stops only on its INFEASIBLE contract.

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

The definition in `eval/leaderboard/problem.json` fixes `H = 7168` and `epsilon = 1e-6`. Its workload group and the [MEASURED, B200 board] device reference `T_b` are below. The target in §0 uses the geometric mean of the published `T_SOL` column.

| Workload | Batch | `T_b` (ms) | Board `T_SOL` (ms) |
|---|---:|---:|---:|
| wl0 | 7 | 0.004992 | 0.0004 |
| wl1 | 1 | 0.004608 | 0.0004 |
| wl2 | 32 | 0.004928 | 0.0006 |
| wl3 | 18 | 0.0050555 | 0.0005 |
| wl4 | 539 | 0.007584 | 0.0034 |
| wl5 | 14521 | 0.156384 | 0.0819 |
| wl6 | 11949 | 0.1299045 | 0.0674 |
| wl7 | 64 | 0.004976 | 0.0008 |

For D0.1, recreate the card's BF16 inputs and record the actual strides, alignment, current device/context and stream. The contiguous row stride is 7168 elements and the weight stride is one. The seed's aligned route requires each input and output pointer to be 32-byte aligned. The seed launch parameters come from `prior/submission.py`. The plain-launch column gives the candidate configuration for SM100.

| Order | Workload UUID | Seed launch | Expected plain CTA launch |
|---|---|---|---|
| 1, wl2, batch 32 | `042aaf83-e452-482a-844f-0267918beaf2` | `cuLaunchKernelEx`, cluster (1×1×1) and load-balancing preference, grid (32×4×1) | `cuLaunchKernel`, no extended attributes, same grid (128 CTAs) |
| 2, wl3, batch 18 | `37a25eac-6754-4c33-b5ca-37775bd5acc9` | `cuLaunchKernelEx`, cluster (1×4×1) and load-balancing preference, grid (18×4×1) | `cuLaunchKernel`, no extended attributes, same grid (72 CTAs) |

The seed uses 448 threads (14 warps) per CTA for this specialization, with 56 bytes of static warp-partial scratch by source accounting and zero dynamic shared memory. [ESTIMATE, B200 scheduling bound] The warp/thread ceilings allow at most four such CTAs per SM before register allocation granularity and other resource ceilings. Check the effective bound from the compiled footprint.

For D0.2, [MEASURED, NVRTC 13.2 SM100 and SM103 builds of `prior/submission.py` (#106583)] the four-stripe `split_four` exchange is one predicated scalar FP32 shared store per warp, followed by one CTA barrier and per-lane vector reloads of all 14 partials (three 128-bit reads and one 64-bit read). Both builds allocate 46 registers per thread with zero stack and local memory. [MEASURED, job 1795830767] The SM103 launch reports 56 bytes of static user shared memory, zero dynamic shared memory and zero local load or store sectors.

The measured non-accumulator ceilings below are per-thread counts of live 32-bit general-purpose registers, including sources and destinations at each instruction. Exclude the running square-sum accumulator, the running warp sum and the completed row sum up to its consumption by the normalization math. Count shuffle temporaries, reload operands, in-progress CTA fold fragments and the epilogue scale in the budget. Predicate and uniform registers are outside this count.

| Segment | Seed disassembly PC range | Non-accumulator ceiling [MEASURED, SM100 and SM103 build live ranges] |
|---|---|---:|
| Accumulation through the thread sum | `0x0000–0x04a0` | 36 |
| Warp reduction, publication and CTA rendezvous | `0x04b0–0x0560` | 29 |
| CTA reload, fold and scale | `0x0570–0x06d0` | 41 |
| Stripe epilogue through output store | `0x06e0–0x09c0` | 33 |

[MEASURED, local GB300 paired probe] At batches 32 and 18 the D0.1 launch and seed were bitwise equal on the same nonzero BF16 inputs, with every element matching the FP32 reference within the card tolerance. Official B200 runtime validation for the paired candidate remains open.
