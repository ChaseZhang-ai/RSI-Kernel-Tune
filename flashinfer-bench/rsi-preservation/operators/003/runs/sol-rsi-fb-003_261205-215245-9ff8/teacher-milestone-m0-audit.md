# 003_fused_add_rmsnorm_h7168 milestone

## 0. Problem statement and target

target_ms: 0.0022762462
target_window: device

Compute fused BF16 residual add and row-wise RMS normalization with a shared learned weight vector. Cover every row count in the frozen workload table in the Worked Example. The objective is rank one on B200 by the official mean SOL score. The loop tracks the geometric mean of per-workload median CUPTI device spans. Use the official per-workload scores to see whether timing gains improve the rank.

- **ARCH_REF.** The board's scoring baseline, T_b, has device geomean **0.012032396474720137 ms** [MEASURED] from `arch_baseline.json` and the frozen card. The archive supplies no job ID or launch signature. The task's explicit stop threshold above is [ESTIMATE] relative to this anchor: ARCH_REF divided by the implied throughput ratio of approximately 5.28607. The configured number matches the geomean of the board's tabulated T_SOL to rounding. Use the configured value exactly.
- **REF_BASELINE.** The full-coverage seed, official submission 106583, has a **0.0076 ms** device geomean and a **0.0269 ms** end-to-end geomean [MEASURED, job 1796479100, `ref_baseline.json`]. Compare device geomeans for the seed product metric. Both timing archives lack per-kernel NCU signatures.
- **Source roles.** The oracle's `run` and the in-card eager definition specify the numerical contract. The oracle contains eager PyTorch operations and has no fused launch constructor or schedule to transcribe. The local seed's `prior/kernel.py` supplies the fused design and its actual dispatch values. The Triton block settings below are translations, with the differences called out in the Worked Example. The board T_b provides timing evidence only.
- **Judge and window.** Run `eval/bench.py --mode all` on the frozen card under the launch script's clocks. The reference call consumes the same inputs and produces the same output as the student's single DPS call. `window.toml` declares no preprocessing or price-class launches. Use the raw device reading for KEEP, gates, and the target. The eager definition serves as the correctness golden and has timing disabled in the candidate job.
- **Hardware.** Target B200, SM100, with 148 visible SMs in the local hardware notes. The HGX B200 datasheet gives 75 TFLOP/s FP32 and 7.7 TB/s HBM per GPU (specification peaks). SM100 has 65,536 32-bit registers per SM, a maximum of 255 per thread, up to 64 resident warps, and 228 KiB shared memory per SM with a 227 KiB per-CTA opt-in limit. The operator uses SIMT FP32 arithmetic and a scalar row reduction. MMA atoms and TMEM are outside its resource budget. [NVIDIA Blackwell datasheet](https://ocf.co.uk/media/nvldqqds/blackwell-datasheet-4204213.pdf) · [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)

## 1. Problem contract (Math Spec)

The positional entry is `run(hidden_states, residual, weight, output)`. All tensors are BF16. The input matrices and destination are dense row-major `[B,H]` with feature stride one and row stride H. Weight is dense `[H]` and broadcasts across rows. The caller allocates the destination. Write it in place, return nothing, and preserve all inputs.

For row r and feature j, define `s[r,j] = FP32(hidden_states[r,j]) + FP32(residual[r,j])`. The row mean square is `q[r] = sum_j(s[r,j]²) / H` and the scale is `a[r] = 1 / sqrt(q[r] + epsilon)`. The result is `BF16((s[r,j] * a[r]) * FP32(weight[j]))`. The addition, statistics, and both output multiplications use FP32. Cast only the result to BF16. The oracle and `eval/leaderboard/problem.json` specify this contract. The Worked Example lists the constants.

Check cancellation between inputs, a row near zero, nonconstant signed weights, and pointer alignment separately when diagnosing discrepancies. An exactly cancelling row legitimately produces zeros.

## 2. Decision DAG + phase order

- **M0 — Single-launch row architecture.** D0.1 → D0.2 → (D0.3 ⊗ D0.4). Every program performs a complete row reduction. The stripe ownership and affine mapping produce their latency benefit together while keeping each output written once.
- **M1 — Global memory lowering.** D0.4 → D1.1 → D1.2. Price vector lowering before changing cache treatment so each A/B has one cause.
- **M2 — FP32 instruction throughput.** D0.2 and D1.2 → D2.1. Price the packed representation with the winning memory form held fixed. Close the device ladder and settle all outstanding lines here. If the graph runs out below target, hand the recorded evidence to meta for a topology or mechanism verdict.

## 3. Decision details

### M0 — Freeze the DPS path, row ownership, and resource topology

#### D0.1 Single fused row dataflow

- **Action** — Use one fused GPU launch per nonempty call and keep every normalization dependency inside its row CTA.
- **Purpose** — Eliminate global intermediate materialization and the launch boundaries of the eager add, statistics, and multiply chain.
- **Trigger condition** — Every workload has independent rows and a common weight vector.
- **Cost** — Retain the summed row values in registers across the statistic, with a scalar reduction and broadcast inside the CTA. No cross-kernel ABI, intermediate allocation, or zeroing is needed. Reject a materialized residual or inverse RMS, a scaled-weight prepass, a host-side input transform, and any BF16 intermediate. The normalization scalar depends on both input tensors and the weight remains a runtime input.
- **Depends on** — root ⇒ D0.2
- [VERIFY: ncu-direct] Direct footprint substitute: CUPTI trace of a single warmed DPS invocation gives `kernel_count == 1` for every nonempty route [ESTIMATE, source topology from `prior/kernel.py` launch dispatch]. Use compiler output and a launch probe for CTA resources. ARCH_REF has no banked launch signature to certify exact measured fidelity.

#### D0.2 Row reduction and register lifetimes

- **Action** — Keep the FP32 sum fragment live through a single complete-row SIMT reduction and consume it directly in the weighted epilogue.
- **Purpose** — Read each input element once per replica, reduce in FP32, and write each result once.
- **Trigger condition** — Mount with the fused row owner. All output columns of a row depend on its full sum of squares.
- **Cost** — Budget one FP32 row fragment per program, scalar FP32 partials and a reciprocal RMS. The inter-warp scalar fold may use compiler-owned shared scratch. Keep row data out of shared memory. A compile-time reciprocal of H and fixed epsilon are accepted as scalar constants. Postpone neither representation choice.
- **Depends on** — ⇐ D0.1 ⇒ D0.3
- [VERIFY: correctness] For every lane owner, the two output scales apply in the specified FP32 order and BF16 narrowing ends its FP32 live range. A precision probe uses nontrivial weight, cancellation, and epsilon-dominated rows. The resource companion check uses compiled register, spill, and shared-byte metadata.

**Consumption-path ledger.** MMA-to-MMA intermediates: none. There is no explicit exchange surface, software stage ring, or cross-kernel handoff. The seed's scalar partial array in `prior/kernel.py:82–105,145–147` holds one FP32 value per warp, written by a warp leader and read after a CTA rendezvous. In Triton, this role belongs to the compiler's `tl.sum` lowering. The expected source payload and compiler allowance are in the Worked Example. There are no matrix write/read atoms or swizzle choices.

**Issue sequence and live-set contract** (source: `prior/kernel.py:119–161`). [SYNC: none] Cooperative warps run the same arithmetic and take part in the row reduction. [GATHER: none] Addressing is affine within each contiguous segment. [PHASE: none] There are no dedicated consumer warpgroups.

| Segment | Required order and allowed live set |
|---|---|
| A — input through statistic | A striped CTA may fetch the owned weight fragment early, as in the seed. Widen each input pair, form the FP32 sum, and release the original operands as their sum is formed. The sum fragment coexists with the FP32 square reduction and address temporaries. Feed squares to the fold without a separately retained row copy. The fold waits only on this CTA's current row, with no previous tile and zero pipeline pre-warm [ESTIMATE from the single-row source path]. |
| B — scale through store | Once the current row scalar is ready, the whole-row aligned path fetches its streamed weights, as in the seed. Multiply the owned sum by the row scalar and then the weight, narrow once and store. Narrowing ends the FP32 sum/product live range. Replicas drop unowned values at the end of the fold. |
| Over budget | Release widened operands and square temporaries at their last use, limit short-path weight lifetimes to the owned stripe, then shorten elementwise temporary lifetimes without changing row ownership or rereading the row. Persistent compiler spills or row-sized shared scratch falsify the specified residency. Return the resource evidence to meta. |

There is no in-flight MMA chain or wait-depth lever. `num_stages` starts at 1 [ESTIMATE, one pass without a loop-carried producer/consumer]. Changing the pipeline depth has no work to stage here. The meaningful resource mechanisms are scalar reduction scratch and zero spill.

#### D0.3 Regime-based grid and stripe ownership

- **Action** — Dispatch replicated row CTAs only in the underfilled aligned regime, with each replica writing one disjoint contiguous output stripe.
- **Purpose** — Increase active CTAs on small batches while preserving one timed launch, one reduction per CTA and one output write per element.
- **Trigger condition** — Use the batch and alignment routes in the Worked Example. The whole-row route handles the streaming workloads and pointers that do not satisfy the aligned route.
- **Cost** — With S stripes, hidden and residual request bytes are multiplied by S on that row. Weight and output cover only each CTA's own stripe. The small replicated footprint fits in L2. The large regime streams distinct rows, with no repeated dominant working set to make resident by dispatch.
- **Depends on** — ⇐ D0.1 ⇐ D0.2 ⊗ D0.4
- [VERIFY: ncu-direct] Use the launch record and compiled warp count to verify the fixed starting grid and block from the Worked Example [ESTIMATE, Triton translation of the seed dispatch]. Use poison-initialized output and per-stripe ownership checks to catch holes, overlap, rotation errors, and writes past the row.

#### D0.4 Coalesced tile map and guarded vectors

- **Action** — Map contiguous features to contiguous lane groups, rotate a replica's traversal to start at its owned stripe, and mask the power-of-two tail safely.
- **Purpose** — Preserve vector-friendly alignment and put the stripe's epilogue data in a contiguous part of the tile, while reducing all genuine features.
- **Trigger condition** — Every CTA uses the tile and launch form in the Worked Example. Assert alignment hints only on routes where all relevant base and row/stripe offsets justify them.
- **Cost** — Padded lanes take neutral inputs and cannot access memory. The short aligned route rotates only real lanes and masks the weight/store to its own stripe. The safe route keeps the full row and uses ordinary masked loads/stores with alignment proven by the actual arguments. The benefit of this companion pair is realized when D0.4 completes the grid and ownership of D0.3, with valid rotated reduction and contiguous stripe output.
- **Depends on** — ⇐ D0.2 ⇐ D0.3 ⊗ D0.3 ⇒ D1.1
- [VERIFY: correctness] GPU probe on aligned and shifted contiguous tensors checks neutral padding, exactly one owner per output, varied row and column weights, and untouched destination guards. D1.1 prices width once this address map passes.

**Construction order.** Mount the real fused FP32 dataflow and scalar fold, then its real grid routes and aligned/shifted tile forms. Compile each delivered configuration and probe its local contract. Commit intent follows each decision's Action. Smoke each new launch-sensitive mechanism individually at real shapes. If D0.3 and D0.4 land in separate deliveries, start each change record with `part k of n` for the companion group, with n at most 4.

### M0 Gate

- [ ] Entry requires a real-shape whole-machine smoke `PROBE PASS`: every delivered route lowers and completes on the target, including the shifted branch. Record the smoke job before submitting the separate M0 gate row.
- [ ] Full frozen-card correctness and integrity PASS. [VERIFY: correctness] D0.1, D0.2 and D0.4.
- [ ] Direct launch footprint via warmed CUPTI invocation and compiler launch metadata: `kernel_count == 1` per nonempty invocation, with `grid_size` and `block_size` matching the route table. [VERIFY: ncu-direct] D0.1 and D0.3 [ESTIMATE, source-to-Triton translation in Worked Example]. Save the probe result and actual values.
- [ ] Mechanism-verification line — compiler-resource probe reports `regs_per_thread <= 64`, zero spills and shared scratch at or below the scalar-fold allowance in Worked Example [ESTIMATE]. [VERIFY: ncu-direct] D0.2. This catches row exchange and spill traffic while allowing the scalar reduction scratch. Read the launch object's compiled resources and report `PROBE PASS` only after measuring them. The M0 starting predicates use source/hardware derivations because the board archive has no matching signature.

### M1 — Price global memory lowering

#### D1.1 Vector width on the existing tile

- **Action** — Price the aligned load/store width on the frozen feature and ownership map.
- **Purpose** — Reduce memory instruction issue overhead without adding logical traffic or changing the stripe width.
- **Trigger condition** — After M0 correctness and the shifted-pointer probe pass. Start from the widest compiler-selected naturally aligned access, price contiguous groups of 8 and 16 BF16 elements [ESTIMATE, 128-bit Triton candidate and source 256-bit width]. Hold the reduction, block size and dispatch fixed. Trial the unshifted full-row path first and extend the winner to striped variants only after verifying their masks and rotation preserve contiguous groups.
- **Cost** — Wider packs can lengthen FP32 live ranges or compile into several narrower operations. Verify actual instruction widths and zero spill, and compare the whole frozen card on B200. Keep the faster correct form for each regime and keep natural alignment handling for shifted pointers.
- **Depends on** — ⇐ D0.2 ⇐ D0.4 ⇒ D1.2
- [EXPR: A=tl.load, tl.store, tl.multiple_of, tl.max_contiguous | B=tl.inline_asm_elementwise | C=->]
- **Evidence** — The A job prints the compiled specialization, actual load/store widths and counts on hidden, residual and output, separately from weight/tail operations. Try B for a wider aligned operation only if A emits narrower operations despite true alignment. Independently express the memory operation using the inline-elementwise surface. Require the expected memory footprint, guarded-pointer GPU correctness and actual device timing. Record missing footprints or exact errors on either rung. The Triton SM100 KB entries `masked_vector_load_store.md` and `gpu_probe_ladder.md` describe the evidence path.

#### D1.2 Input cache treatment on the whole-row route

- **Action** — Price the seed's input eviction hint on the coalesced whole-row variant with the vector winner fixed.
- **Purpose** — Check whether cache retention helps the independent weight/row traffic before paying for further numeric tuning.
- **Trigger condition** — After D1.1 has a whole-row winner with zero spill. Compare the default input-load policy with `eviction_policy="evict_last"` on hidden and residual only. Include the medium workload and both large streams. The bounded domain follows the seed's hinted load helper in `prior/kernel.py:26–31`. Keep weight and stores fixed in this A/B.
- **Cost** — Retention can reduce effective cache capacity for the stream. Keep the hint only where the candidate has a confirmed footprint, stays correct and improves device time outside noise without hurting the full group. Default policy remains a settled outcome if the hint loses or cannot be expressed.
- **Depends on** — ⇐ D1.1 ⇒ D2.1
- [EXPR: A=tl.load(eviction_policy="evict_last") | B=tl.inline_asm_elementwise | C=->]
- **Evidence** — Print the actual API specialization and inspect the compiled global-load cache policy per affected stream. If A cannot express the seed policy, test B only on a guarded aligned load with vector width held fixed, recording the cache encoding or the compiler diagnostic. Confirm accepted CUDA target code and run a GPU contract/timing probe. Read the policy on the operation itself.

### M1 Gate

- [ ] Full frozen-card correctness and integrity PASS.
- [ ] Mechanism-verification line — a target compile/launch probe records observed memory width and cache policy for the accepted D1.1/D1.2 routes. On aligned full-row hidden/residual/output accesses expect at least 128 bits per vector operation [ESTIMATE, eight packed BF16 elements per instruction]. Store the memory-footprint evidence with `PROBE PASS`, the zero-spill report and the measured comparison for any eviction-policy change. Unsupported variant values need the measured ladder results and the four-state ruling.
- [ ] Device geomean `<= 0.008021597649813425 ms` [ESTIMATE, ARCH_REF device / 1.5]. The relaxed threshold allows headroom for the FP32 arithmetic lever in M2 and catches a fusion/memory route that consumes more than two thirds of the board baseline's device budget.

### M2 — Price the seed's paired FP32 arithmetic

#### D2.1 Packed FP32 data path within the scalar fold

- **Action** — Compare scalar FP32 lowering with paired FP32 add, square accumulation and epilogue multiplication on adjacent owned features.
- **Purpose** — Lower instruction issue cost without changing operands, accumulator precision, output rounding, or the number of row passes.
- **Trigger condition** — After D1.2 has settled, compare the scalar FP32 path with the seed's paired form and two independent per-thread accumulation chains [ESTIMATE translation of `prior/kernel.py:50–65,132–147,155–160`]. Measure the whole-row route before enabling paired arithmetic in small replicas. Compare at constant grid, vector width and cache policy.
- **Cost** — Pair formation and splitting can offset arithmetic savings and increase register pressure. Fold lane-local partials before the CTA reduction. Release weight and sum values at their last use and narrow once. Keep the paired form where the compiled instruction footprint exists, the precision/guard probes pass, spills remain zero, and the card shows a gain above noise.
- **Depends on** — ⇐ D0.2 ⇐ D1.1 ⇐ D1.2
- [EXPR: A=tl.sum and FP32 elementwise arithmetic | B=tl.inline_asm_elementwise | C=->]
- **Evidence** — Print the specializations and compiler arithmetic footprints. Use the explicit paired elementwise surface only if the normal FP32 expression lacks the paired footprint. Check the paired add, multiply and square-accumulate counts, plus conversions and local spills, in the compiled variant. Certify lane-to-feature association and BF16 output with a GPU probe before using timing. An unsuccessful rung records the actual missing footprint or diagnostic. For every ladder in this milestone, C stays unset until both rungs have measured none.

#### D2.2 Verify the D0.2 segmented live set on the delivered M0 tree

- **Action** — Audit the frozen row reduction and epilogue against the per-route issue order, live fragments, and per-thread register caps in the Worked Example.
- **Purpose** — Verify that the FP32 row sum survives the fold within the register budget and that each epilogue fragment releases its FP32 values at BF16 narrowing.
- **Trigger condition** — Run after D2.1 settles. Use the retained M0 build and cover both aligned stripe routes, the aligned whole-row route, and the shifted whole-row route.
- **Cost** — One target probe covering every M0 specialization. Charge every live general-purpose register word except identified running sum-of-squares partials to the non-accumulator budget. The resident FP32 row sum, weight and product fragments, reciprocal RMS, address registers, and packed output all count. Charge ambiguous words to the budget. If a cap is missed, report the overlapping fragments and record shortening their lifetimes at last use as an [ESTIMATE] candidate for a priced reopen.
- **Depends on** — ⇐ D0.2 ⇐ D2.1
- **Evidence** — Attach the live-range report from the exact SM100 binaries launched in the probe. For each route and segment, record the peak in 32-bit words per thread, the instruction offset, the coexisting fragments, and the observed cap comparison [MEASURED, probe job]. Check the final input and square uses, the order of weight load and scale consumption, and the last FP32 use at BF16 narrowing. Report `PROBE PASS` only with target correctness, the route reports within their caps, zero spills, and scalar-fold scratch within the existing allowance.

### M2 Gate

- [ ] Full frozen-card correctness and integrity PASS.
- [ ] Mechanism-verification line — the paired candidate, when supported, shows paired FP32 add, square accumulation and multiply on its compiled row path, and zero spills [ESTIMATE from source pairing and D0.2's register account]. Attach the target compiler footprint, `PROBE PASS` for the precision/packing contract and the full A/B reading. When scalar wins, record both footprints and the measured device comparison. If both rungs lack the footprint, record evidence and give the line its final ruling.
- [ ] Device geomean `<= 0.0022762462 ms` [ESTIMATE, ARCH_REF device / implied 5.28607, exact configured target in §0]. Give every deferred line a final ruling here.

### Gate rulings

For each closing checklist use **PASS**, **DEFERRED**, **INFEASIBLE**, or **N/A**. PASS takes one line with the reading and its job. If timing passes and the mechanism misses, attribute the time gain before closing the gate. DEFERRED requires evidence of reachability in the reference resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving decision and gate. With unavailable comparable signatures, state the analytical reachability basis and require a falsification trial at the receiving gate. For example, a disputed performance line attributed to scalar instruction overhead may be handed to D2.1/M2 only with those conditions. Its hypothesis is falsified if the verified paired lowering leaves the metric unmoved. Re-establish all three conditions on any further handoff. Correctness, structural completion and lines whose lever is still effective locally stay at their own gate. N/A removes a requirement found structurally inapplicable at runtime. INFEASIBLE requires the §6 reachability argument. At the final gate, settle remaining applicable lines as PASS or INFEASIBLE and record any explicitly justified proxy absorption.

## 4. Known dead ends

| Decision or bundle | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student trajectory at v1 | — | — |

## 5. Global correctness / performance gate

The official SOL judge uses the eager definition and its configured tolerance on all workloads. For this card the suite defaults are `atol=rtol=0.01`, matched fraction `>=0.99`, and finite output for these finite reference cases. A lane matches when its absolute error is no larger than `atol + rtol * abs(reference)`. The suite also rejects degenerate all-zero output against a nonzero reference. Source: `eval/leaderboard.py`, `SOL_TOLERANCE_DEFAULTS` and `sol_error_stats`. Keep the card's freshness, mutation, coverage and timer-integrity checks enabled.

Use the same locked clocks and cold-cache device window for each candidate. Record per-workload device spans, their geomean, and mean SOL. Report the device geomean relative to the seed separately. Shapes, numerical constants and specified launch choices are sourced facts or explicitly labeled translations. Archived performance values carry their own evidence labels.

| Symptom | First attribution |
|---|---|
| Shifted-pointer failure or output holes | D0.3/D0.4. Check actual base alignment, neutral padding, rotation wrap, stripe ownership, weight index, and valid-lane store scope. |
| Correctness failure near cancellation or epsilon | D0.2/D2.1. Check FP32 widening before addition, mean over the true width, epsilon placement, pair order and final cast. |
| Tiny batches slow while streaming is healthy | Check D0.3 launch count and route first, then short-route vector and packing footprints. Look for work replicated beyond the route budget and extra shared exchanges. |
| Large rows slow while tiny batches are healthy | Check spills and rereads, then D1.1 memory width and request bytes, then D1.2 policy and D2.1 instruction overhead. Compare with the HBM byte account. |
| Probe shows extra synchronization, or a profile shows a prominent barrier stall | Check the D0.2 current-row reduction dependency and compiler fold first. Distinguish the scalar fold from redundant shared exchanges or an extra stage. Barrier share is advisory. |
| Extra shared traffic, when independently observable | Conflicts point to reduction scratch addressing. Clean conflicts with excess wavefront volume point to row staging, redundant partials or extra layout conversions. |
| Full-group timing passes but mechanism evidence misses | Re-attribute the improvement from the per-workload spans and actual compiler/launch footprint before applying the four-state ruling. |

## 6. Rules

- Follow the phase order and DAG. Deliver any dependency-respecting slice or complete companion group. Each structural milestone has one closing gate. Submit a gate row on its own. After green, the harness may file a separate gate row from the same KEEP reading when the delivery records `[CLOSES: M<k>-gate]`. A notes-only gate reuses the same tree's last KEEP reading.
- Before first whole-machine correctness PASS, non-gate deliveries are NEUTRAL and use builds and local probes. After green, record one full measurement per delivery and revert a correctness break or a clear regression. Treat changes within about ±1% as measurement noise per template A.6. The declared companion group's intermediate state follows the ledger exemption.
- For a bundle, join decision IDs with `+` and declare shared tile, registers, scratch and synchronization. A bundle has one reading and one verdict. On REVERT, add one dead-end row under the composite ID. Unbundle for member-level attribution.
- If the same bundle FAILs whole-machine twice, unbundle it. A temporary conservative load/fold is allowed only as a failure response. Record each temporary form with `[PLACEHOLDER: D<x>.<y> → <real form>]` at the start of the change, restore the real form with `[RESTORED: D<x>.<y>]`, and clear the ledger before the M0 gate. Smoke every newly mounted launch-sensitive mechanism.
- Freeze the DPS signature and M0 ownership, precision, and memory topology at its closing gate. M1+ prices the specified levers on that topology. If a complete sweep loses the source setting and leaves its gate short, meta must price the suspected cross-layer coupling jointly with a verdict probe before deciding whether to amend M0.
- Mark reference facts `[MEASURED]` with their source and job if known. Mark predictions `[ESTIMATE]` with their derivation. Use the device window only for numerical gates and raw comparisons. A probe claim requires the job's observed data or its actual verdict. For a mechanism recipe, certify on the target GPU before updating the SM100 Triton KB.
- Read the card and harness, permitted references, the local prior and licence manifest, public material, and `hw_kb/triton/sm100/`. Use local source code only where the approved source manifest permits incorporation. Treat the archived seed as mechanism evidence under the task's unknown-licence manifest and write the Triton implementation independently. Code seen online may not be copied into the milestone, KB, or probes. Keep implementation bodies out of this milestone. Reject a delivery that incorporates disallowed material, crosses the harness fence, alters the judge or timing path, substitutes stale outputs, or performs evaluation work outside the timed call. The submission is a single Python file with a positional DPS `run` using the card's permitted dependencies and the Triton implementation mode.
- For INFEASIBLE, give a metric-by-metric reachability counter-proof in the reference envelope. Reference success in that envelope is evidence to keep diagnosing. The driver's stop channel is meta's `cause_class: INFEASIBLE` with reachability BLOCKED and `floor_opt > target × 1.20` per template A.6. An exhausted graph below target goes to meta with the best valid tree and its failed lines.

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

**Fixed contract.** H = 7168 and epsilon = 1e-6 are source constants in oracle `run` and the frozen definition. BF16 elements occupy 2 bytes. The fixed divisor is 7168 even with an 8192-element logical compilation block. It admits zero-filled padding for 1024 lanes [ESTIMATE from Triton block shape].

| Workload | Rows B (card axis) | T_b ms [MEASURED, frozen board] | T_SOL ms [card] | M0 aligned grid [ESTIMATE] |
|---|---:|---:|---:|---:|
| wl0 | 7 | 0.004992 | 0.0004 | (7, 4) |
| wl1 | 1 | 0.004608 | 0.0004 | (1, 4) |
| wl2 | 32 | 0.004928 | 0.0006 | (32, 4) |
| wl3 | 18 | 0.0050555 | 0.0005 | (18, 4) |
| wl4 | 539 | 0.007584 | 0.0034 | (539,) |
| wl5 | 14521 | 0.156384 | 0.0819 | (14521,) |
| wl6 | 11949 | 0.1299045 | 0.0674 | (11949,) |
| wl7 | 64 | 0.004976 | 0.0008 | (64, 2) |

**Source dispatch transcription.** `prior/kernel.py:107–112,166–179,242–280` sets 16 BF16 elements per native vector, 448 threads with 4 stripes for B ≤ 40, 448 threads with 2 stripes for 40 < B ≤ 64, and 224 threads with 1 stripe for B > 64. Each thread holds one native vector in the striped routes and two in the full-row route. The striped launch uses driver load-balancing and a stripe-axis cluster of size S for B ≤ 24, or cluster size one at greater B. Misalignment of any of the four base pointers modulo 32 bytes selects the seed's masked 8192-element Triton row path with 8 warps. Zero rows return immediately. These are source values. The actual fused seed is CUDA on the aligned path. Use the launch table below for Triton.

| M0 route [ESTIMATE, source-derived] | Block and grid | Ownership and addressing |
|---|---|---|
| Aligned, B ≤ 40 | 16 warps, 512 threads, logical feature block 8192, grid (B, 4) | Axis 0 chooses row and axis 1 stripe. Each CTA reduces all 7168 features and stores its own 1792 contiguous columns. Rotate the real columns by 1792 times the stripe ID with one wrap at H. |
| Aligned, 40 < B ≤ 64 | 16 warps, 512 threads, logical feature block 8192, grid (B, 2) | Same mapping with a 3584-column stripe and its corresponding rotation. |
| Aligned, B > 64 | 8 warps, 256 threads, logical feature block 8192, grid (B,) | Stream each row once. One full-row output per CTA, with an unrotated feature axis. |
| Any base shifted off the 32-byte boundary | 8 warps, 256 threads, logical feature block 8192, grid (B,) | Use the masked full-row address map with only actual alignment guarantees. Keep one route per call. |

The 16/8 warp choices are the next power-of-two launch equivalents of the source's 14/7 warps [ESTIMATE]. Use independent CTAs, one CTA per Triton program, without the seed's custom cluster scheduling attributes. Cluster placement has no correctness role in the seed. The replicated short working set fits in L2 even across replicas. On the two largest workloads, hidden/residual/output are a single-use stream and the repeatedly accessed weight is only 14,336 bytes. For scale, NVIDIA lists 126 MB of L2 for GB200 in the tuning guide. The repeated weight fits comfortably at that scale, while each large activation stream has no intended inter-CTA reuse. Keep the ordinary row grid.

**Resource and traffic account [ESTIMATE].** The logical row-to-thread assignment permits an average of 16 FP32 values per striped thread or 32 per whole-row thread, from logical block / block threads. The FP32 sum is the only row-sized value intended to survive the reduction. The cap of 64 registers per thread comes from the 65,536-register SM budget divided by two 512-thread or four 256-thread CTAs. These are register-only occupancy budgets. The seed's scalar warp payload is 56 or 28 bytes. In Triton the corresponding logical payload is 64 or 32 bytes, with a probe allowance of two such arrays for compiler scratch and padding (128 or 64 bytes, respectively). Permit no explicit row staging. Record the compiler's actual resource readings at M0, and falsify the budget if they exceed the cap or show spills.

**D2.2 live-set audit for D0.2.** Segment A ends just before the reciprocal square root. Every route widens the paired inputs, releases each operand at its add, and feeds squares of the retained FP32 sum into the CTA fold. The square temporaries expire at their fold uses. Segment B begins at the reciprocal square root. For each output fragment, multiply its FP32 sum by the row scale and then by weight. Narrowing ends that fragment's FP32 live range, and the store consumes its BF16 result. Address and mask state may coexist in both segments.

| M0 route | A — issue order and allowed coexistence | B — issue order and allowed coexistence |
|---|---|---|
| Aligned, B ≤ 40 | Owned-stripe BF16 weight may issue before the fold completes and coexist with transient input/square values, the FP32 sum and fold partials. | Release unowned sums after their fold uses. Consume the owned sum with the row scale and the owned weight, then pack and store the stripe. The active weight, FP32 product and packed BF16 results may coexist within that stripe. |
| Aligned, 40 < B ≤ 64 | Owned-stripe BF16 weight may issue before the fold completes with the same input, sum, square and fold lifetimes. | Consume and release only the owned sum and weight with the row scale. Pack and store within the owned stripe. |
| Aligned, B > 64 | Fold the complete row with transient input/square values, the FP32 sum and fold partials. The weight payload starts in B. | After the scale is ready, stream weights for the lower half and then the upper half. The unconsumed sum can coexist with the scale and the active half's weight, product and packed output. Release the first half's FP32 values before consuming weights for the next half. |
| Any base shifted off the 32-byte boundary | Follow the masked complete-row fold. The first masked-route weight loads may issue after the final fold barrier during scalar broadcast and coexist with the FP32 sum and fold tail. | Consume the scale and the two halves in the same order with guarded addresses. The active half's weight, product and packed output can coexist with the remaining sum. Release the active half's FP32 values at narrowing. |

**Target-binary live-range report [MEASURED, static SM100 disassembly].** Source tree `fc26d7db2a`, Triton 3.5.0, the four BF16 specializations in `coordinator/fc26d7d/exact-sm100-compile.json`. CUDA 13.3 `nvdisasm -lrm count` reports all live general-purpose registers by instruction. Their peak is a conservative bound on the non-accumulator peak because it also charges the running fold partials. The candidate caps [ESTIMATE] round those upper bounds upward to an eight-word boundary and fit the existing register envelope. These readings describe static liveness on the target ISA. The probe records launch and correctness evidence separately.

| M0 route | A peak words/thread and offset [MEASURED] | A cap words/thread [ESTIMATE] | B peak words/thread and offset [MEASURED] | B cap words/thread [ESTIMATE] |
|---|---|---:|---|---:|
| Aligned, B ≤ 40 | 28 at `0x01b0` | 32 | 21 at `0x09e0` | 24 |
| Aligned, 40 < B ≤ 64 | 28 at `0x01b0` | 32 | 21 at `0x09e0` | 24 |
| Aligned, B > 64 | 46 at `0x0200` | 48 | 47 at `0x1000` | 48 |
| Any base shifted off the 32-byte boundary | 46 at `0x07c0` | 48 | 46 at `0x16c0` | 48 |

Compulsory unique traffic is `6BH + 2H` bytes for the input matrices, output and shared weight vector. At S replicas the issued input/weight/output byte model per row is `(4S + 4)H`, ignoring sectors and padding, with weight included once per row in this request count. Replicas can re-hit cached inputs, so issued bytes and HBM bytes can differ. Large-workload unique footprints are approximately 624.5 and 513.9 MB, yielding advertised-bandwidth lower bounds of about 0.0811 and 0.0667 ms when charged entirely to HBM. These are conditional estimates, with no claim about banked counters. The main arithmetic is approximately five FP32 operations per feature plus a few row scalars, so unique-byte intensity tends to 5/6 FLOP per byte for large B. The FP32/HBM ridge is approximately 9.7 FLOP per byte (75/7.7), placing the streaming cases below the ridge. The small cases instead expose launch and row-reduction latency.
