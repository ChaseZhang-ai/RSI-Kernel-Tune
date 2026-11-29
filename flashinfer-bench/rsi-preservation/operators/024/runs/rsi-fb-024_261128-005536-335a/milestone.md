# RMSNorm milestone

## 0. Problem statement and target

- Scope: the official FlashInfer-track RMSNorm workload group in `eval/leaderboard/problem.json`. See Worked Example for the shapes and board times.
- Correctness reference: the card's eager definition, exercised by `eval/bench.py` against the destination-passing `run` in `kernel.py`. The performance reference is the board's device-window `T_b` in `arch_baseline.json`. The card's diagnostic profiling entry is `eval/ncu_run.py`.
- Hardware: official NVIDIA B200 SM100/SM100a. Use GB300 SM103 for launch, correctness, and profiling diagnostics. Apply the ceilings and `FK_TARGET_SMS` policy from `prior/HARDWARE.md` to local builds as well. Normalize each instruction path to the B200 capacity ceiling.
- Official objective: match or exceed the public B200 SOL of 0.834024 [MEASURED, `prior/B200_CAMPAIGN.json`]. Official SOL ranks and promotes candidates with complete workload coverage.
- RSI reference latency: 0.0091702679 ms [MEASURED, board `T_b` group geometric mean]. The RSI target is the board `T_SOL` group geometric mean, about 0.13232× this reference [ESTIMATE, rounded board ratio]. Both device windows cover one call from the definition inputs to its outputs (`window.toml`).
- target_ms: 0.0012134203 [MEASURED, board `T_SOL` group geometric mean]
- target_window: device

## 1. Problem contract (Math Spec)

- Interface: `run(hidden_states, weight, output)` writes the caller-provided output. For batch size `B` and hidden width `H`, `hidden_states` and `output` have shape `[B, H]` and `weight` has shape `[H]`. All three tensors are BF16. Use the card's layout and logical tensor indexing.
- Math: for each row, compute its inverse RMS as `1 / sqrt(mean_j(hidden_states[row, j]^2) + epsilon)`. Multiply each input element by its row's inverse RMS and by `weight[j]`. Compute the statistic and both multiplications in FP32, then convert to BF16 on output. The card fixes epsilon to the value in Worked Example.

## 2. Decision DAG + phase order

- `M0` delivers the seed launch contract and verifies coverage. `D0.1` is the sole root decision and precedes the separate `M0-gate` row.
- Reference evidence: the board supplies the device-time baseline and the campaign supplies official workload outcomes. The staged seed launch profile in Worked Example is a local diagnostic reference for kernel count.

## 3. Decision details

### M0 — Batch-one launch and coverage

#### D0.1 Batch-one launch and coverage

- Action: Use the verified full-coverage seed as the control and repair a reproduced launch failure at the dispatch boundary using the affected inputs' actual layout, alignment, and SM100 prerequisites. [VERIFY: correctness]
- Purpose: Establish a runnable full-workload foundation and preserve the best verified B200 artifact while isolating the incomplete trial's failure.
- Trigger condition: The official incomplete trial reports `RUNTIME_ERROR` on the workload identified in Worked Example. Run a synchronized GPU launch probe for the staged seed with the card's exact shapes, dtypes, and destination allocation. Record element strides, storage offsets, actual pointer alignment, selected launch path, compiled target and resource metadata, and whether the error occurs at compilation, launch, or synchronization. Check the card's shifted timing allocations as well as its correctness allocations. If the exact failing source is supplied, verify its digest and run the same comparison in a separate candidate checkout. Until then, record exact reproduction as blocked and complete the seed coverage checks.
- Cost: A focused launch probe and a full-group evaluation. A repair can incur dispatch overhead or reduce vectorization on inputs that fail the fast path's prerequisites [ESTIMATE]. Dispatch by input properties and runtime device support. Check any candidate's emitted instruction requirements and resource metadata against SM100 and `prior/HARDWARE.md`. A failed synchronized launch or an SM100 build or metadata check falsifies the candidate launch path.
- Depends on: None (M0 root).

**Algorithm and resource-topology contract**

- Each call launches a single fused normalization kernel [ESTIMATE, staged seed dispatch]. Each CTA owns its output region and computes the associated full-row statistic in FP32. Preserve independent CTA ownership and the destination-passing signature. Keep any reduction scratch CTA-local and limited to the lifetime of that reduction. Allocate no cross-CTA intermediate, global workspace, or TMEM. The intermediate consumption-path ledger is empty because there is no MMA producer or consumer. [SYNC: none] [GATHER: none] [PHASE: none]
- Keep the seed's launch regimes as the control. For the diagnosed path, use the seed launch parameters in Worked Example for the initial local check. If the exact candidate pinpoints an invalid launch prerequisite, restrict any repair to the affected regime. Use stride-aware addressing for layouts outside a vector path's prerequisites. Check block size, grid dimensions and valid destination coverage before evaluating a repair. Keep the CTA within the B200 default shared-memory budget and apply B200 per-SM residency limits to the compiled register and shared-memory use.

#### D0.2 CTA-local reduction issue order and live registers

- Action: Complete the seed reduction contract from D0.1 by certifying the compiled issue order and segmented non-accumulator live-set bounds for each selected dispatch path. [VERIFY: correctness]
- Purpose: Preserve the seed's weight-load overlap on row paths and limit register coexistence through the reduction and output scaling.
- Trigger condition: On the full-coverage seed identified in Worked Example, probe each distinct official launch specialization with the card's correctness and shifted allocations. Exercise the guarded stream tail and representative single-shard fallbacks. Recheck any new layout specialization against its dispatched seed counterpart.
- Cost: One compile and launch probe per specialization with a binary liveness report. If pressure causes spills, shorten the lifetime of consumed conversion intermediates, then rematerialize single-use address arithmetic within its consumer segment [ESTIMATE]. A remaining spill or segment over budget falsifies the contract for that build. Any remedy requiring a change to D0.1's launch topology is a candidate [ESTIMATE] for a priced reopen.
- Depends on: ⇐ D0.1

The issue order below is [MEASURED, seed-liveness probe in Worked Example]. The segments are entry to the first warp shuffle, that shuffle through inverse RMS production, and the remainder through the destination store.

| Dispatch path | Input and lane sums | CTA reduction and inverse RMS | Output scaling and store |
| --- | --- | --- | --- |
| Sharded row | Issue input shard loads before the warp reduction. The output-owned activation, other shard fragments, and FP32 square partials coexist with address temporaries. Each other shard fragment ends at its last contribution to the square sum. | Issue the owned weight load among the warp shuffles before the CTA exchange. The live set couples the owned activation and weight with the current FP32 partial and reduction/address temporaries. | The inverse RMS, owned activation, weight and destination addressing feed FP32 scaling and BF16 packing for the shard store. |
| Single-shard row fallback | Issue stride-aware row input loads and form lane square partials. The input fragment serves both the sum and the output, alongside FP32 partials and address temporaries. | Issue the stride-aware weight loads during the warp shuffles. The live set includes the row's owned input fragment and weights, the current FP32 partial, and the reduction/address temporaries. | The inverse RMS, activation, weight and destination addresses feed scaling and BF16 packing. Stores follow the layout's addressing and vector access requirements. |
| Aligned packed stream, full tile or guarded tail | Issue the packed input load and form independent packed FP32 square chains, then fold them to a lane sum. The output activation values coexist with the chains, addresses and any tail row indexing. | Carry the decoded activation across the shuffle and CTA exchange with the current FP32 partial and address/index temporaries. Weight data becomes live in the output segment. | Scale by inverse RMS before issuing the packed weight load. The scaled activations, weights, packed results and addresses coexist as they are consumed. The tail uses bounded input rows and suppresses invalid destination rows. |

- CTA exchange [MEASURED, seed-liveness probe]: warp leaders publish the current row's warp sums to CTA-local shared scratch. A CTA barrier makes those sums available to the reducing warp, which publishes the same row's total. A second CTA barrier makes the total available to that row's output lanes for inverse RMS. Both waits target values issued by the same CTA for its current rows. The FP32 square and shuffle partials end at their final reduction use. When a BF16 result is packed, the FP32 values it replaces end at that conversion.
- **Mechanism-verification line** [VERIFY: correctness]: require a synchronized GPU probe PASS covering the selected paths and both allocation modes. Compare compiled load, reduction, exchange and store order and per-segment live sets with the seed evidence in Worked Example. Require the corresponding non-accumulator bounds and no spills. Record emitted-code evidence with the probe verdict and cross-check the SM100 build.

#### M0-gate

- [ ] Entry prerequisite: the same tree holds a passing whole-machine smoke probe. Every selected kernel lowers and completes a synchronized launch on every real card workload. Record the workload and failing launch stage on a miss.
- [ ] Correctness [VERIFY: correctness]: the unchanged full-group card passes every workload and integrity check against the definition reference. A missing or errored workload fails this line.
- [ ] **Mechanism-verification line** [VERIFY: correctness]: a GPU launch probe must observe exactly one completed normalization kernel per invocation and zero empty or failed dispatches across the group [ESTIMATE, seed architecture]. Count kernel launches only within each destination-passing call, with allocation and synchronization outside the counted call. Compare against the measured primary-workload launch count and the verified seed's official coverage in Worked Example. A missing launch or additional kernel fails the topology check even if aggregate timing is available.

| Gate ruling | Required evidence |
| --- | --- |
| PASS | Record one line with the mechanism and the [MEASURED] job or official result. |
| DEFERRED | Require measured reference reachability in the same resource envelope, measured lack of response to local levers with a mechanism explanation, and a named later gate that owns the lever. Correctness and structural completion are mandatory here. |
| INFEASIBLE | Compare with the reference metric by metric and apply the Rules reachability check. The final gate closes every deferred line with PASS or INFEASIBLE. |
| N/A | Remove a line whose structural inapplicability is discovered at runtime. |

## 4. Known dead ends

- The iteration-zero ledger contains no measured student trial. The campaign's incomplete official result motivates D0.1 and leaves the launch fault unlocalized.

## 5. Global correctness / performance gate

- Apply the card's SOL correctness contract to every workload. Configured values in `eval/leaderboard.py` are `max_atol = 1e-2`, `max_rtol = 1e-2`, and `required_matched_ratio = 0.99` [ESTIMATE, static card settings]. A match satisfies `abs(output - reference) <= max_atol + max_rtol * abs(reference)`. Apply all suite sanity and integrity checks, including finite output.
- M0 closes on smoke, correctness, and the launch mechanism checks. The RSI performance stop uses the full-group device-time geometric mean and §0's benchmark target. Use GB300 readings for launch, correctness, and diagnostics.
- Promote a repair only after official B200 reports correctness and timing for every workload and the SOL improves on the verified seed. Keep the official seed available until a better full-coverage artifact is confirmed.

## 6. Rules

- Deliver substeps at any granularity the DAG permits. Build steps require compilation and a local GPU probe. Submit the closing gate as a row of its own. Freeze the signature and topology at M0 PASS.
- Record one measured evaluation per commit after first green. Build commits are NEUTRAL and carry probe evidence. Mark readings [MEASURED] with their source and proposed costs [ESTIMATE]. Retain the best verified result and revert clear regressions at the applicable gate. A declared companion group's intermediate commits require compilation and correctness PASS after green, with performance settled at the closing gate.
- In a bundled commit, join decision IDs with `+`, record the shared budgets and knobs, and attribute its measured verdict to the bundle. Unbundle to isolate failures. Mount runtime-risk mechanisms individually and smoke-test each. If the same bundle FAILs twice in succession, temporarily use a conservative form and record `[PLACEHOLDER: <decision> → <real form>]`. Record `[RESTORED: <decision>]` when restored. Clear outstanding placeholders before submitting the gate.
- Read the staged `kernel.py`, card and harness, authorized local `prior/` artifacts, the supplied trial artifact if available, and certified Triton hardware KB. Read public material under the harness's source rules. Preserve the card and its integrity checks. Reuse prior code only with permission under its license. Reject unauthorized implementation access, kernel implementation bodies in milestones, and online code copied into a milestone, KB entry, or probe.
- Declare INFEASIBLE through meta diagnosis only after a metric-by-metric reference comparison and a BLOCKED reachability check with `floor_opt > target × 1.20` (template A.6). Continue from the current best when reachability is OPEN.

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

- Card `024_rmsnorm_h2048` fixes `H = 2048` and `epsilon = 1e-6` [ESTIMATE, static definition]. All cases use BF16 input, weight, and destination. Batch sizes and times come from `eval/leaderboard/problem.json`.

| Card case | Batch rows [ESTIMATE, card axis] | Board `T_b` ms [MEASURED] | Board `T_SOL` ms [MEASURED] |
| --- | ---: | ---: | ---: |
| wl0 | 6 | 0.005184 | 0.0004 |
| wl1 | 1 | 0.006272 | 0.0004 |
| wl2 | 34 | 0.0051045 | 0.0004 |
| wl3 | 79 | 0.005088 | 0.0005 |
| wl4 | 16254 | 0.0401125 | 0.0178 |
| wl5 | 12383 | 0.03184 | 0.0136 |
| wl6 | 64 | 0.0050565 | 0.0005 |

- [MEASURED, official B200 submission 106629] SOL 0.677491 with 7/7 workloads. `kernel.py` and `prior/submission.py` match its campaign SHA-256 `f21be2479b207d02f46262624afc51df8db7e4398949a189fb655c0ca0b31b53`. Retain this artifact as the control.
- [MEASURED, official B200 submission 106672] Reported SOL 0.574485 with 6/7 timed. Workload `b8b3dda7-8959-4a11-bd6a-59863bc6fffc` (`wl1`) returned `RUNTIME_ERROR`. The campaign lists SHA-256 `e929de324e43a1f83deaf5e01ad6e85f78294ca98b46f85678daad9325f114c2` and supplies neither source nor error detail.
- [ESTIMATE, card allocation and seed source] For `wl1`, use `[1, 2048]` input and destination with contiguous element strides `(2048, 1)`, and `[2048]` weight with stride `(1,)`. Record the observed alignment and offsets of all three tensors. The local card's timing pool steps in 256-byte multiples. The contiguous seed selects a grid of `(1, 4)` with four output shards, eight warps per CTA and one stage. Check that the grid is nonzero and each shard covers its assigned columns. Verify actual launch and resource metadata on the GPU.
- [MEASURED, job 1795827343, GB300 diagnostic] The staged seed's primary workload `wl0` profile had eight kernel activities in eight calls, all with grid `(6, 4, 1)`, block `(256, 1, 1)` and 32 bytes of dynamic shared memory. This measures the primary workload only. The M0 probe checks the affected workload and the rest of the group directly.

- [MEASURED, 2026-11-28 seed-liveness probe, Triton 3.6.0 and CUDA 13.1.115 tools] Submission 106629's staged source launched on GB300 with both allocations for all seven cases. The same launch specializations cross-compiled for `sm_100a`. Both targets showed the issue-order relationships in D0.2 and zero spill allocation. The GB300 fallback probes also passed a BF16 unit-input output check.
- The table gives conservative upper bounds in live 32-bit per-thread GPR words. For each segment take the larger bound over the GB300 binary and the SM100 cross-build, using the instruction-level `nvdisasm` liveness counts. Subtract one word from the segment peak only if every instruction at that peak has a confirmed live square or reduction partial. Include inverse RMS in the output-segment budget. Uniform registers and predicates are outside the GPR count.

| Seed specialization | Input and lane sums [MEASURED] | CTA reduction and inverse RMS [MEASURED] | Output scaling and store [MEASURED] |
| --- | ---: | ---: | ---: |
| Four shards, eight warps (`wl0`, `wl1`) | ≤14 | ≤10 | ≤9 |
| Four shards, four warps (`wl2`) | ≤19 | ≤13 | ≤13 |
| Two shards, four warps (`wl3`, `wl6`) | ≤19 | ≤21 | ≤20 |
| Packed stream, full tile (`wl4`) | ≤26 | ≤26 | ≤29 |
| Packed stream, guarded tail (`wl5`) | ≤27 | ≤28 | ≤30 |
| Single-shard fallback, aligned padded rows with row stride 2064 | ≤25 | ≤33 | ≤34 |
| Single-shard fallback, contiguous with one BF16 element offset or column stride two with that offset | ≤25 | ≤41 | ≤42 |
