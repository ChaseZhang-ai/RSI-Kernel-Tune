# rsi-fb-021 milestone

## 0. Problem statement and target

Implement forward RMSNorm for the frozen batch sizes in the Worked Example. The card calls `run(hidden_states, weight, output)` with a preallocated destination. The objective is first place on the B200 SOL-ExecBench board. Track the board's arithmetic mean of per-workload SOL scores alongside the driver's device-time geomean. The board score is nonlinear in each workload's device time, so the two aggregates can rank trade-offs differently.

target_ms: 0.007630718620647171
target_window: device

[MEASURED, job NVIDIA SOL-ExecBench public workload metadata, kernel 230] The supplied architecture timing anchor in `arch_baseline.json` is the board's B200 T_b, aggregated as the geomean of the frozen workload medians. The threshold is that device value at parity. The device reading is the CUPTI kernel span. Keep the per-call host-inclusive timing in its own field. The library product comparison in `ref_baseline.json` uses the same published device value in this run. Report T_b / student device time and the card's SOL score. The architecture taught below is the tiered Triton oracle, whose compiled footprint is available separately from the board's timing archive.

The golden is the card's eager FP32 definition in `eval/leaderboard/problem.json`. Use `eval/bench.py` and the card protocol in `eval/leaderboard.py` and `eval/timing.py`. `window.toml` gives both calls the same input/output boundary. The preallocated DPS destination is already present. The window has no prep, format-conversion or cleanup launch to price. The reference records contain no NCU or per-kernel timing tables. Use loaded-kernel metadata, PTX structure and GPU probes for the checks below.

Hardware specification [ESTIMATE inputs] NVIDIA B200 Blackwell, compute capability 10.0 (SM100), with 32 lanes per warp, 65,536 32-bit registers per SM, up to 228 KiB shared memory per SM and 227 KiB per CTA. The oracle sizes its spread for approximately 148 SMs. HGX B200 ratings are about 75 TFLOP/s FP32 and 7.7 TB/s HBM per GPU. B200 L2 is about 126 MB. Use the card's B200 clock settings in the Worked Example for timings. This row-reduction uses CUDA-core FP32 arithmetic and reciprocal square root. MMA tile and atom budgets are inapplicable. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/12.9.2/blackwell-tuning-guide/index.html) · [NVIDIA HGX B200 specifications](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf) · [B200 memory hierarchy](https://cvw.cac.cornell.edu/gpu-architecture/gpu-memory/memory_levels)

## 1. Problem contract (Math Spec)

The input `hidden_states` is a dense row-major BF16 matrix of shape `[B,H]`, `weight` is a dense BF16 vector of shape `[H]), and `output` is dense row-major BF16 of shape `[B,H]`. Row stride is H elements and the feature stride is one. Dense views can have a nonzero storage offset. The definition fixes H and epsilon to the values in the Worked Example.

For each row r, the mean square is m(r) = Σ_c FP32(X[r,c])² / H. The inverse scale is a(r) = 1 / √(m(r) + epsilon). The result is the BF16 rounding of (FP32(X[r,c]) × a(r)) × FP32(weight[c]), with both multiplications and the mean square evaluated in FP32. Each row has its own scale and all rows use the same feature weight. An empty input has an empty output. Write into the supplied destination on the current stream and preserve both inputs.

## 2. Decision DAG + phase order

M0 → M1. M0 fixes the fused row-local dataflow, the tiered launch and register-resident activation path. M1 measures the launch-stage keyword and load eviction hints inside that topology, then closes on the architecture timing anchor. D0.1 ⇒ D0.2 ⇒ D0.3 ⇒ D0.4. D0.2 ⊗ D0.3 couples the rows/warp geometry to the packed memory path. The larger tile creates useful per-thread memory parallelism when D0.3 lands with it. D1.1 follows M0 and D1.2 measures against the resulting retained stage setting.

M0 build order. Wire the DPS interface and mount the actual row geometry, fused in-program work and full/tail forms. Compile each specialization and use local coverage and footprint self-checks as each part lands. After the real forms are mounted, run a whole-machine launch smoke at the frozen shapes before submitting the M0 finish row. Any launch-risk mechanism added during assembly gets its own smoke before the next such mechanism is mounted.

Evidence basis. Oracle locations below are the local MIT-licensed `ako4x-rmsnorm-h128-triton_tiered_rows/kernel.py`. [MEASURED, job local SM100 offline compile] Triton 3.6.0 compiled the oracle's five frozen geometry/mask variants with the usual 16-byte pointer divisibility. The resource and PTX observations below are compiler observations. The timing archive has no matching GPU topology signature. The run can recheck the oracle-derived expectations on a loaded student kernel and can price changes with the native device timer. Keep load/store width, mask and policy evidence on their own axes.

## 3. Decision details

### M0 — Fused row-local reduction and tiered direct launch

### D0.1 — Fused dataflow and precision

- Action — Compute the complete normalization and weighted write-back within each row's owning program. [VERIFY: correctness]
- Purpose — Keep the row statistic private to the program and write each valid output element exactly once. The math and DPS interface freeze here.
- Trigger condition — Every call with rows to process. Use the oracle's FP32 square, sum, inverse square root and scale products, with one BF16 conversion at the store. Specialize the fixed width, reciprocal width and epsilon from the Worked Example as compile-time scalars, as the oracle call site does. Keep the trained weight as an input and broadcast by feature within the program.
- Cost — [ESTIMATE] The device dataflow is one X read and one Y write per element, plus one logical weight vector load per program. The row statistic stays FP32 and local. A saved inverse RMS or squared-activation ABI would add traffic and another consumer where the oracle already has the live row. Host-folded weight or an input-derived host scalar would depend on the call's data. Reduced-precision intermediates would change the FP32 contract.
- Depends on — entry contract ⇒ D0.2

Source locations are the oracle normalization body at lines 226–239 and launch at lines 260–277. Intermediate MMA consumption-path ledger is **none**. All intermediates are SIMT values. D0.3 accounts for compiler-local weight distribution separately. [SYNC: none] The same CTA performs the load, reduction and output; any compiler CTA synchronization belongs to weight layout conversion. [GATHER: none] X, W and Y addresses are affine. [PHASE: none] Warps run the same row-normalization role with no staggered consumers.

### D0.2 — Tiered CTA geometry

- Action — Assign each program a contiguous group of complete rows with a compile-time feature extent and a batch-selected row/warp pair. [VERIFY: correctness] Launch probe checks actual grid, block and launch count.
- Purpose — Keep a broad grid for latency-sensitive batches and increase per-CTA memory-level parallelism for streaming batches. Use the actual oracle `_pick` and launch branches in the Worked Example.
- Trigger condition — Select the tier by B before launch. Grid axis zero indexes successive disjoint row tiles, with the exact ceiling grid in the Worked Example. Warps share a single role and each activation row is reduced inside a warp under the starting layout.
- Cost — [ESTIMATE] The live activation count grows with rows per thread. The largest tier budgets up to 64 registers per thread in the loaded-kernel report and zero compiler spills. With 128 threads per CTA this cap allows up to eight CTAs per SM by registers alone before allocation rounding and other residency limits.
- Depends on — ⇐ D0.1 ⊗ D0.3 ⇒ D0.4

Oracle `_pick` is at lines 242–257 and the ceil-grid launch is at lines 260–274. The shape-keyed pair is part of M0. No persistence loop, cross-program reduction or separate tail grid is needed.

### D0.3 — Packed row access and register lifetime

- Action — Keep activation fragments and row scales in registers and distribute the feature weights into the same column ownership as the activation path. [VERIFY: correctness] Use a loaded-kernel resource and packing probe.
- Purpose — Keep X and Y coalesced and retain the X fragment through its last use. The benefit of D0.2 ⊗ D0.3 is realized when the tiered tile and packed load/store layout are both present, especially on the largest tier.
- Trigger condition — Use affine contiguous column addressing in every tier. Preserve the compiler-visible alignment warranted by each actual pointer and use the packed starting layout in the Worked Example. Divisibility of B determines row-mask elision. Pointer divisibility independently determines legal access width.
- Cost — [ESTIMATE] Per-lane activation residency scales from one small contiguous segment in the smallest tier to four packed segments in the largest. The row reduction uses lane exchanges, with no row partials spilled to a separate buffer. The compiler-local weight exchange and its costs are listed below.
- Depends on — ⇐ D0.1 D0.2 ⊗ D0.2 ⇒ D0.4

[EXPR: A=`tl.load(pointer, mask=..., other=...)` / `tl.store(pointer, value, mask=...)` with compiler-inferred contiguous columns and pointer divisibility; B=`tl.multiple_of(input, values)` / `tl.max_contiguous(input, values)` for provable index structure only; C=->]. Record the loaded specialization and observed PTX memory width in the job. If the inferred form loses the packed width on an aligned case, check the pointer specialization before adding index hints. An offset view with reduced divisibility must still compile and pass its own launch and value check.

Weight distribution topology. The only shared surface in the aligned oracle build is compiler-generated BF16 weight layout conversion, from the 1-D load into the feature ownership used for broadcast. It holds a single weight vector through the layout conversion and is CTA-private. Source boundary is oracle lines 228 and 233. [MEASURED, job local SM100 offline compile] Starting footprint and access families are transcribed in the Worked Example. The compiler emits one CTA synchronization in the multi-warp variants of this build for same-tile weight distribution. This is a layout conversion within the common consumer role. The activation tile and row sum have no shared exchange surface. The compiler owns the weight scratch and its access lowering.

Issue order and live-set account. Oracle lines 220–239 execute one tile per program with zero async prologue beats and no next- or previous-tile consumer wait. First load X and widen it, and load and distribute W. The weight rendezvous, where emitted, waits on the BF16 W vector from the same program's sole tile. The FP32 reduction consumes the current tile's X and produces a row scalar. The epilogue carries X, the row inverse and the needed weight fragments into the two products. End the squared-fragment live range at the sum and the FP32 result live range at its conversion to BF16. [ESTIMATE] The largest tier accounts for up to 32 activation words per lane, up to eight distinct feature weights per lane and up to four row scalars per lane, from the layout table. These are vector/live-value counts before compiler temporaries, not allocated register counts. If the budget misses, check X or weight reloads and duplicate address vectors, then shorten the square and cast live ranges. A spill persisting in the prescribed form falsifies the starting resource account and goes to meta for an M0 correction.

### D0.4 — Full-tile specialization and guarded tail

- Action — Specialize row predication on whether every CTA owns only valid rows. [VERIFY: correctness] Probe both compiled memory forms and guard the supplied destination.
- Purpose — Eliminate row-bound predicate work from the full-tile workload variants while preserving vector access and correctness on the remainder cases.
- Trigger condition — Use the oracle's constexpr full form when B is divisible by the selected row tile. Otherwise select the whole-launch masked form with a row-uniform X-load predicate and zero fill, and the matching destination-store predicate. W's feature load covers the same fixed valid columns in both variants.
- Cost — [ESTIMATE] Two mask forms of the same kernel and per-row predicate work within the masked specialization. The single launch covers the tail. The starting load policies come from the oracle and are tunable, measured round by round in M1.
- Depends on — ⇐ D0.2 D0.3 ⇒ D1.1

[EXPR: A=`ALIGNED: tl.constexpr` + `tl.load(pointer, mask=..., other=0.0)` / `tl.store(pointer, value, mask=...)`; B=alternative Triton specialization using a separate JIT entry for each memory form if constexpr folding fails; C=->]. Check the compiled X-load and Y-store predication directly, then run the full- and masked-case probe. The probe must show that input values in live tail rows are normalized and guard elements beyond the destination are preserved. Source is oracle lines 220–239 and 274. The job reports the selected constexpr value and whether X and Y accesses are row-predicated. The two masked workloads and their tail sizes are in the Worked Example.

### M0 Gate

- [ ] Entry. Whole-machine smoke certificate `PROBE PASS max_diff=n/a` on the real delivery kernel across the frozen shapes, with every launch synchronized and completed. Clear the placeholder ledger before submitting this row.
- [ ] Correctness [VERIFY: correctness] D0.1 and D0.4 pass the full card protocol in §5, including both remainder workloads.
- [ ] Architecture conformance [VERIFY: correctness] D0.1/D0.2. A CUDA launch probe records `kernel_count == 1` per nonempty call, `grid_size == (ceil(B / R), 1, 1)` and `block_size == (32 × num_warps, 1, 1)` [ESTIMATE from the D0.2 dispatch and tile counts]. Identify the kernel launch within `run` itself, and print the loaded specialization and observed launch tuple. The source-based expectation is distinct from the unavailable board launch signature. A mismatch falsifies the launch mapping and must be fixed in M0.
- [ ] Architecture conformance [VERIFY: correctness] D0.3. Under the aligned-pointer starting configuration use the compiled kernel's shared-byte report and the weight-layout probe. [MEASURED, job local SM100 offline compile] The oracle's starting `metadata.shared` equals the tier values in the Worked Example. The GPU probe tests these values on the mounted specialization and checks the weight exchange against that table. A different footprint requires attribution to layout conversion or compiler version before acceptance. Also verify `regs_per_thread <= 64` for the largest tier [ESTIMATE from D0.2] and `n_spills == 0` for the frozen starting variants [ESTIMATE from D0.3's resident live set]. Use the loaded Triton kernel resource report. The exact resource predicates are adjudicated once here.
- [ ] Mechanism-verification line [VERIFY: correctness] D0.3/D0.4. The B200 probe must produce packed X loads and Y stores at the expected starting width in the Worked Example, with the full form's X/Y accesses free of row predicates and the remainder form's X/Y accesses row-predicated. Print the actual PTX widths and predicate evidence and issue `PROBE PASS` only after the compiled footprint and the destination guard check agree. [ESTIMATE] In the aligned largest-tier layout the contiguous group is eight BF16 elements per lane, so the expected packed width is 128 bits for both streams and the analytic site count is four X loads and four Y stores per thread for a full program. Evidence in the Worked Example is the oracle offline corroboration. Width collapse or broken masking falsifies the mechanism even if the current time is fast.

### M1 — Price launch and load modifiers on the frozen kernel

Tune the exposed settings on the same compiled geometry and mask forms. A clock-controlled comparison can distinguish a codegen change from an unchanged starting form, and the retained kernel still has to pass the mechanism check.

### D1.1 — Stage-keyword check

- Action — Compare the exposed launch-stage settings only where they change the effective compiled kernel.
- Purpose — Preserve the short direct-load path and avoid spending timing rounds on identical binaries. Attribute a gain to the stage setting only when the lowering actually changes.
- Trigger condition — After M0. Start at `num_stages=2`, transcribed from the oracle launch at line 276 and confirmed in the local SM100 offline compile metadata [MEASURED, job local SM100 offline compile]. It is tunable, measured round by round in M1. [ESTIMATE] Compare candidates `1, 2, 3`, a one-step bracket of the oracle default for this loop-free path. On the mounted toolchain print each actual compiled setting, executable section fingerprint and resource tuple. If executable and resource results are identical, retain the oracle setting and record the positive evidence of equivalence. Otherwise price the distinct forms on the full card and keep only repeatable improvements beyond noise.
- Cost — No architectural supply ring or wait depth exists. If lowering changes, compare the shared footprint, spills and native device times with the rest of the tree held fixed. [MEASURED, job local SM100 offline compile] The three settings emitted identical executable text per variant in each of the five starting variants on the authoring compiler.
- Depends on — ⇐ D0.3 D0.4 ⇒ D1.2

[EXPR: A=`num_stages=...` on the Triton kernel launch; B=none(no pipelined loop or explicit staged supply in this topology); C=->]. Acceptance evidence is the compiled metadata value and a structural equivalence verdict or a timed A/B of genuinely different loaded forms.

### D1.2 — Eviction hints

- Action — Price the streaming activation and reusable weight eviction hints against default policy on the same memory accesses.
- Purpose — Preserve the tiny reusable weight working set while limiting any overhead of issuing hint-bearing loads in the cold-window protocol.
- Trigger condition — After D1.1. Start at the oracle's X `evict_first` and W `evict_last` from lines 220–228. Both are tunable, measured round by round in M1. Try default on X with W fixed, then default on W with the retained X setting. Compare the all-default form to the start if that combination has not been covered. Use the same mask, geometry, clock, scorecard and stream. Keep the incumbent when timing is within noise, and use per-workload SOL to diagnose a trade-off alongside the device geomean.
- Cost — The policies affect generated load modifiers and potentially load latency. Logical bytes and shared scratch ownership are the same. Record resource, compiled load-policy evidence and timing for each distinct candidate. A removed hint gets credit only with an observed modifier change and a correctness-preserving gain.
- Depends on — ⇐ D0.3 D0.4 D1.1

[EXPR: A=`tl.load(pointer, eviction_policy="evict_first")` / `tl.load(pointer, eviction_policy="evict_last")` / `tl.load(pointer, eviction_policy="")`; B=none(no separate policy formulation needed when these modifiers lower); C=->]. Print the selected policies and verify the actual compiler PTX load-policy footprint by stream. Read the emitted policy spelling from each compile. Use timing to price it. Changes in DRAM bytes alone do not establish the modifier.

### M1 Gate

- [ ] Correctness [VERIFY: correctness] Full frozen card PASS, with valid device timing on every workload in the retained configuration.
- [ ] Mechanism-verification line [VERIFY: correctness] D1.1/D1.2. Report the actual compiled stage keyword, executable/resource equivalence or measured variant comparison, and selected X/W modifiers in the compiled load instructions. Require a passing B200 probe that the retained large-tier packed X/Y width is still the Worked Example width and the loaded kernel reports `n_spills == 0` [ESTIMATE from the same packed row ownership and FP32 live set in D0.3]. Keep mask correctness on both remainder cases. Stage and eviction settings may drift from their starting values according to their measured verdicts.
- [ ] Device performance. Frozen-workload CUPTI geomean `<= target_ms` from §0 [MEASURED, job NVIDIA SOL-ExecBench public workload metadata, kernel 230]. This is the final architecture-anchored performance line. Record the retained board score and workload contributions from the same run for leaderboard diagnosis. If timing passes while the mechanism line misses, attribute the pass before closing. On exhaustion below target after the bounded comparisons, hand the measured workload and footprint gaps to meta for a milestone patch. If the gate still misses parity after the lever's full domain is tested and the oracle value lost the sweep, meta opens a joint verdict probe for the suspected coupling before accepting a structural re-ruling.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No measured failure has been harvested from this lineage. | — | — |

## 5. Global correctness / performance gate

Use the official card's eager definition, input generation and tolerances. The frozen card inherits the SOL defaults in `eval/leaderboard.py` [ESTIMATE inputs from the fixed judge configuration]. Require matching shape and BF16 dtype, finite tensors, and at least 99% matched elements per output under `abs(error) <= 0.01 + 0.01 × abs(golden)` over each of the 10 correctness rounds. The card also rejects all-zero output against a nonzero norm. Preserve the official integrity and fresh-input checks. Useful focused inputs are all-zero and near-epsilon rows, signed and zero weights, legal dense offset views with independently shifted pointers, and destinations with guards around the logical extent.

Use matched B200 clocks and the card's fresh shifted tensors and cold-L2 protocol to compare CUPTI device medians. Require complete workload timing before recording the aggregate. Keep raw device time for the driver target and KEEP. Report board score separately and retain per-workload rows so that a timing or runtime failure cannot disappear in a group result. Compare the library using its published device-window measurement from §0.

| Symptom | First check |
|---|---|
| Tail errors, corrupted output guard, or different results for legal dense views | D0.4 validity on both X and Y, then D0.3 actual base-pointer alignment. |
| Correct shape but normalization drift | D0.1 FP32 square/mean and scale products, epsilon under the square root, and BF16 conversion placement. |
| Tiny batches slow with scant CTA coverage | D0.2 dispatch tier and grid cardinality before considering load-policy effects. |
| Streaming tiers slow with scalar X/Y traffic or a live-set budget miss | D0.3 column packing, pointer specialization and cast lifetime. Apply the yield ladder before re-ruling the architecture. |
| Barrier delay if independently observable | Verify the rendezvous serves only the current tile's weight layout conversion. Inspect extra layout exchanges and synchronization before attributing the time to bandwidth. Barrier share is advisory. |
| Stage or eviction delta is inconsistent | D1.1 executable equivalence and D1.2 compiled policy by stream, then same-clock device measurements. |

## 6. Rules

Read the local oracle, operator prior, card and Triton SM100 KB. The local oracle is MIT-licensed per its `meta.json`; retain applicable attribution when reusing its source in the student implementation. `prior/kernel.py` supplies DPS and explicit-layout context. Its manifest lists the implementation license as unknown, so reuse its ideas and verify provenance before copying code from it. Public material may be studied for mechanisms. Online code must stay out of the milestone, KB and probes. Certify any new KB entry with the SM100 GPU probe ladder. The milestone contains architecture decisions and interfaces within L0. Submissions must implement the operator in Triton and honor the card's fresh inputs, output ownership and integrity rules.

Land decisions singly or in bundles subject to dependencies. Join bundled IDs with `+` and account for shared registers, memory, synchronization and launch knobs in the ledger. For stepwise companion delivery, start each change with `part k of n` (n ≤ 4, the driver protocol) and settle the shared benefit at the completed group. Sub-steps get construction self-checks. Before correctness green, the driver keeps them as NEUTRAL checkpoints and the mandatory whole-machine smoke precedes M0's standalone finish row. After green, each new committed tree is measured once, with structural regressions or correctness failures reverted. Apply the timing watermark ratchet outside a declared companion group's intermediate states. Treat approximately ±1% as the template's noise floor. A reverted bundle gets one dead-end record under the composite ID. Unbundle for member attribution, and retry the identical bundle only with a changed precondition.

If the same bundle FAILs whole-machine twice in a row, unbundle. You may temporarily downgrade the implicated memory access form to isolate the fault and get first green, then restore the real forms individually with smoke coverage. Mark any temporary form with `[PLACEHOLDER: D0.3 → packed row access]` or the corresponding decision and clear it with `[RESTORED: D0.3]` before the closing row. Any launch-only skeleton stub is tracked the same way. Mount launch-risk mechanisms one at a time and smoke after each mount. The frozen DPS signature and M0 resource topology persist through M1; only the declared lever values can drift.

Each finish row is submitted on its own, with no code changes bundled into it. After green a KEEP delivery tagged `[CLOSES: M1-gate]` can supply that separate row's evidence, or a notes-only finish can reuse the same tree's KEEP reading. Mark observations `[MEASURED, job …]`, and mark analytical expectations `[ESTIMATE]` with the derivation. Keep the evidence source, shape and clock with the reading. Use elapsed performance only within its named window.

Use the four-state ruling on each applicable line at closure.

- **PASS** records one measured line with the observed result and job.
- **DEFERRED** requires all of same-envelope reachability evidence, measured local insensitivity with mechanism attribution, and a named planned later receiver with a falsification clause. A receiving change that leaves its metric unmoved gives a final PASS or INFEASIBLE ruling and a contract correction goes back to meta. Correctness, structural completion and metrics whose lever is owned by the current phase are rigid. No M0 launch/resource predicate has a planned receiver in M1; finish it in M0 or send the falsification to meta.
- **INFEASIBLE** requires a metric-by-metric comparison to the reference or the calibrated analytic floor. A measured same-envelope reference pass rules out this claim. Only meta can enact the stop with `cause_class: INFEASIBLE`, after `reachability` is BLOCKED and `floor_opt > target × 1.20` under the policy's criterion.
- **N/A** removes a line only when it turns out to be structurally inapplicable at runtime. At the final gate rule every outstanding applicable line. If a higher-level metric absorbs a proxy, record the absorption. An applicable final miss that requires a new decision is handed to meta with evidence.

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

### Fixed shape and oracle dispatch

Configuration values transcribed from the oracle call site and card, used as [ESTIMATE] inputs for conformance. H = 128, epsilon = 1e-6, reciprocal width = 1/128 = 0.0078125. The host specializes these exact constants and uses the first matching tier in increasing batch order. The card specifies SM 1500 MHz and memory 3996 MHz for score comparisons.

| Batch predicate | Tile R × H | num_warps | Threads |
|---|---:|---:|---:|
| B ≤ 256 | 1 × 128 | 1 | 32 |
| 256 < B ≤ 1024 | 4 × 128 | 2 | 64 |
| 1024 < B ≤ 16384 | 16 × 128 | 4 | 128 |
| B > 16384 | 32 × 128 | 4 | 128 |

[ESTIMATE] CTA count = ceil(B / R). The mask column follows B modulo R. The frozen batches come from `eval/leaderboard/problem.json`.

| Workload | B | R | CTAs | Valid rows in last CTA | X/Y form |
|---|---:|---:|---:|---:|---|
| wl0 | 192 | 1 | 192 | 1 | full |
| wl1 | 24 | 1 | 24 | 1 | full |
| wl2 | 32 | 1 | 32 | 1 | full |
| wl3 | 4 | 1 | 4 | 1 | full |
| wl4 | 1088 | 16 | 68 | 16 | full |
| wl5 | 136 | 1 | 136 | 1 | full |
| wl6 | 2528 | 16 | 158 | 16 | full |
| wl7 | 316 | 4 | 79 | 4 | full |
| wl8 | 520128 | 32 | 16254 | 32 | full |
| wl9 | 65016 | 32 | 2032 | 24 | masked |
| wl10 | 396256 | 32 | 12383 | 32 | full |
| wl11 | 49532 | 32 | 1548 | 28 | masked |
| wl12 | 2048 | 16 | 128 | 16 | full |
| wl13 | 256 | 1 | 256 | 1 | full |

The derived result is 12 full and two masked workloads. In particular, B = 316 uses the two-warp branch and B = 1088 already uses the four-warp branch. Start smoke coverage with all distinct compiled forms, then exercise the real workload list through the card entry.

### Aligned-pointer starting footprint

[MEASURED, job local SM100 offline compile] Plain Triton 3.6.0, 16-byte pointer divisibility, stage keyword two. Observation comes from oracle TTGIR layout, PTX memory operations and the compiler shared-byte report. The PTX write/read families below describe the weight conversion the compiler actually lowered from the load and broadcast in oracle lines 228 and 233.

| Row tile | X/Y row ownership | Packed X/Y width | Shared scratch per CTA | Weight write / read |
|---:|---|---:|---:|---|
| 1 | 32 lanes per row, four features per lane | 64 bits | 0 B | register view |
| 4 | 16 lanes per row, eight features per lane, two rows per warp | 128 bits | 256 B | matrix shared store / vector shared load |
| 16 | same two-row warp access with two groups of rows per warp | 128 bits | 256 B | scalar BF16 shared store / scalar BF16 shared load |
| 32 | same two-row warp access with four groups of rows per warp, both mask variants | 128 bits | 256 B | scalar BF16 shared store / scalar BF16 shared load |

[ESTIMATE] Shared storage is one 128-element BF16 weight vector, giving 256 bytes with ownership confined to its CTA. X and Y move straight between global memory and lane fragments. The largest tile processes 4096 activation elements over 128 lanes, or 32 per lane. Four packed X vector loads expose those elements to the compiler and four packed Y stores retire them. Two-byte-only pointer divisibility is a legal offset case that can lower to narrower access. Judge its guard and numeric correctness with its real pointer attributes.

### Compulsory traffic and residency ruling

[ESTIMATE] For cold streams, compulsory traffic is 2BH bytes for X plus 2BH for Y plus 2H for W, or (512 × B + 256) bytes. Counting the square, reduction adds and two products gives about four operations per element, plus a few scalar operations per row, or approximately one FLOP per byte. The advertised FP32-to-HBM ridge is about 75 / 7.7 ≈ 9.7 FLOP/byte and is still about 7.4 FLOP/byte at the card SM clock, using 148 SMs × 128 FP32 lanes × two FMA operations × 1.5 GHz against the rated HBM ceiling. Thus the large workloads are intrinsically bandwidth-oriented, with small workloads dominated by launch and the latency of a few CTAs. For wl8, compulsory traffic is approximately 266.3 MB and its optimistic cold HBM transfer floor is about 34.6 µs using 7.7 TB/s.

[ESTIMATE] The largest activation input alone is about 133.2 MB, comparable to or larger than L2, and its equally large output is also a stream. CTA input slices are disjoint and outputs are written once. Reordering CTAs has no dominant activation reuse to recover. Only the 256-byte weight is shared across CTAs. Even fetching it once per largest-tier CTA instead of once per call adds at most 256 bytes to each tile's 16 KiB activation read/write bill, or 1.56% before transaction effects. Residency via dispatch order is therefore not load-bearing. The direct grid here is a work decomposition, and no residency gate is needed.

The board-score context is in `prior/board-evidence.md`. [MEASURED, job public B200 leaderboard snapshot recorded there] Its accepted leader entry #65331 is recorded at mean SOL 0.768526. This dated score is a ranking comparison, independent of the `target_ms` acceptance line. [Official B200 leaderboard](https://research.nvidia.com/benchmarks/sol-execbench/leaderboard/kernel/230/B200)
