# rsi-fb-024 milestone

## 0. Problem statement and target

Deliver destination-passing BF16 row RMSNorm in Triton for the fixed group in the Worked Example. Target NVIDIA B200 (SM100). The campaign product objective is top ten on SOL-ExecBench B200 v1.1, confirmed through an official evaluation. Maximize the evaluator's arithmetic mean of per-workload SOL scores with every workload correct and timed. Use the group geometric mean of per-workload device medians for the driver's timing gate. The score and timing gate answer different questions. See `eval/leaderboard.py` and `eval/leaderboard/problem.json`.

target_window: device
target_ms: 0.0044

**Timing anchor.** [MEASURED, job unrecorded] `arch_baseline.json` records SOL-ExecBench scoring baseline T_b at **0.009170267872262413 ms**, the group geometric mean of CUPTI device spans. The archive separately lists the same numeric value in its end-to-end field. The configured native device target is **0.0044 ms**. Compare group CUPTI device spans to that internal threshold. The campaign admits an exact candidate after it meets the live top-ten SOL cutoff in the complete locked benchmark and passes every workload in evaluator replay. The archive has timing only. The topology below comes from the oracle source, with no measured ARCH_REF launch signature available.

**Product comparison.** [MEASURED, job 1796497492] `ref_baseline.json` records the exact seed #106629 on the repaired group card at **0.0052 ms** device and **0.0271 ms** end to end. Compare device spans to device spans for the library product metric. The seed and oracle source are byte-identical. This explains why a faithful rebuild can already beat the timing anchor and still have a leaderboard gap. Use `prior/official-feedback.json` as a historical board snapshot and the standalone evaluator for a rank claim.

**Window.** `window.toml` gives both sides the same inputs and output boundary, one call per sample. The harness supplies the student's destination. There is no preprocessing tax or per-kernel reference table. The timing observable is the card's CUPTI device span. This card supplies neither an NCU signature nor a Triton SASS census for acceptance. The definition in `eval/leaderboard/problem.json` supplies the eager FP32 golden reference.

**Hardware envelope.** [ESTIMATE, nominal specs rather than card measurements] SM100 has 32 lanes per warp, 65,536 32-bit registers per SM, a 255-register architectural thread limit, and 228 KiB shared memory per SM with up to 227 KiB per CTA. B200 SXM advertises up to 8 TB/s of HBM bandwidth and nominal FP32 compute is 80 TFLOPS. RMSNorm uses SIMT FP32 arithmetic and a CTA reduction. MMA atoms, tensor accumulators and asynchronous operand staging are inapplicable. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [NVIDIA HGX B200 specifications](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [Lenovo B200 GPU specifications](https://lenovopress.lenovo.com/lp2226)

## 1. Problem contract (Math Spec)

The entry is `run(hidden_states, weight, output)`. The activation and destination are BF16 matrices of shape `[B,H]` and weight is a BF16 vector of shape `[H]`. The card uses contiguous tensors. The source also accepts strided views with addressable elements and disjoint destination elements. Write the supplied destination in place and leave the inputs intact. An empty batch has no elements to write.

For each row r, form q(r) = Σⱼ FP32(hidden_states[r,j])² / H. Its inverse RMS is s(r) = 1 / √(q(r) + ε), using the fixed ε in the Worked Example. Each output element is the BF16 rounding of the FP32 product (FP32(hidden_states[r,c]) × s(r)) × FP32(weight[c]). The arithmetic uses the uncentered second moment. Multiplying every element of one row by its single inverse RMS gives the row normalization, and the column weight is shared across rows.

Check the reduction covers the entire row, epsilon is inside the square root, each output column uses the corresponding weight, and the final partial row tile leaves out-of-range memory untouched.

## 2. Decision DAG + phase order

**M0 · Build the complete fused architecture.** Establish precision and the DPS contract, then attach the row-shard and streaming specializations. D0.1 ⇒ D0.2 and D0.3. D0.3 ⇒ D0.4, with D0.3 ⊗ D0.4 for the packed-path benefit. Mount the real row specialization, then the packed streaming companion. Give the aligned packed load and store their own launch smoke coverage when mounted. Before submitting M0-gate, smoke all graded shapes including the singleton and the odd streaming tail.

**M1 · Tune coordination and cache policy within the frozen topology.** D0.2 ⇒ D1.1. D0.3 and D0.4 ⇒ D1.2. Visit the short path first since it changes the coordination cost across most of the scored cases. Then evaluate streaming cache policy with the short-path winner held fixed. Each lever can be priced independently. D1.1 and D1.2 ⇒ D1.3, which verifies the D0.1 issue order and live-set ledger on the retained build. Close with the full group and the M1 gate verdicts.

## 3. Decision details

### D0.1 Fused row invariant and precision

- **Action** — Fuse the row statistic and weighted output in one direct-write kernel for each nonempty call. [VERIFY: correctness]
- **Purpose** — Keep the inverse RMS local to the CTA that uses it and eliminate a statistics buffer and an extra launch.
- **Trigger condition** — This DPS contract exposes only the normalized destination. The source entry and both device bodies complete it in a single launch.
- **Cost** — [ESTIMATE, oracle `kernel.py` `run`, `_rms_rows` and `_rms_stream`] `kernel_count == 1` for a nonempty timed call, with zero explicit global intermediate bytes. Freeze FP32 statistics and scaling, BF16 input and final round-to-nearest BF16 output. Use the fixed source constants in the Worked Example as specialization literals. Reject a cross-kernel numeric domain, a materialized weight broadcast, a host-generated row statistic and an intermediate BF16 rounding because the source does the whole operation inside the launch and the precision contract needs the FP32 intermediate.
- **Depends on** — Root ⇒ D0.2 D0.3

**Topology inventory.** Intermediate MMA consumption-path ledger: none. Both paths use affine addressing and SIMT collectives. [SYNC: none] [GATHER: none] [PHASE: none]. The algorithm owns no shared buffers. Any compiler-generated intra-CTA scratch serves only the row reduction. The schedule is input → row statistic → weighted epilogue, with the live sets in D0.2 and D0.4. Each CTA consumes its current tile's statistic, no previous tile, asynchronous wait depth or prologue prewarm. No residency-driven rasterization contract is required by the Worked Example's traffic analysis.

### D0.2 Sharded rows for latency and general strides

- **Action** — Assign each short-batch CTA a row and one contiguous output shard, with a full statistic replicated across the row's shards. [VERIFY: correctness]
- **Purpose** — Increase independent CTAs on short batches and retain the CTA's output values while it reduces the statistic. The same path handles arbitrary supported strides.
- **Trigger condition** — Follow the source dispatch table in the Worked Example. Apply the strided launch configuration when its fallback predicate holds.
- **Cost** — [ESTIMATE, oracle `_rms_rows` and `run`] Grid axes are row then shard. Own H/S output columns for S shards. Read only the owned weight stripe. Accumulate square contributions from every stripe at matching lane offsets, starting with the owned stripe and visiting the others in the source's XOR shard order. Before `tl.sum`, the owned FP32 input, owned FP32 weight and FP32 square accumulator coexist with the current stripe's converted input. Retire each temporary stripe after adding its square. The sum consumes the accumulator, and the epilogue retains the row scale, owned activation and owned weight through the BF16 store. Replication costs S full activation reads per logical row at the CTA request level and adds no inter-CTA handoff. Source launch sizes are the M0 starting configuration, tunable, measured round by round in M1 for the graded short path. `num_stages=1` is the source setting for this statically unrolled SIMT path, with no software pipeline to tune.
- **Depends on** — ⇐ D0.1 ⇒ D1.1

### D0.3 Packed vectors and row tiles for throughput

- **Action** — Stream independent aligned row tiles with a single read of each valid activation and a weight stripe shared by the CTA's rows. [VERIFY: correctness]
- **Purpose** — Amortize memory instructions and weight requests across row work while keeping activation and output requests coalesced.
- **Trigger condition** — Use the source's contiguous, pointer-aligned, large-batch SM100 dispatch in the Worked Example. Specialize full tiles and odd tails separately.
- **Cost** — [ESTIMATE, oracle `_load_16_bf16`, `_rms_stream` and `run`] Vector width and ownership are fixed in the Worked Example. The unmasked full-tile path loads and stores each vector once. The odd specialization clamps invalid-row load addresses to the last valid row and predicates invalid-row stores, so its only extra activation request is one duplicate row. Start with source streaming cache policy in the Worked Example, tunable, measured round by round in M1. The fixed streaming block and vector ownership give one packed activation vector per lane. `num_stages=1` has no asynchronous stage ring or software-pipelined row loop.
- **Depends on** — ⇐ D0.1 | ⊗ D0.4 | ⇒ D0.4 D1.2

[EXPR: A=tl.load / tl.store with mask and cache_modifier; B=tl.inline_asm_elementwise for ld.global.v8.u32 / st.global.v8.u32 and predicated tail store; C=->]. The oracle uses rung B for the exact vector footprint and cache decorations. Verify the compiled variant through its PTX and the tail through a device probe. Use the SM100 KB `masked_vector_load_store.md` for alignment and `gpu_probe_ladder.md` for evidence.

### D0.4 Packed FP32 arithmetic and live ranges

- **Action** — Consume the packed words in independent FP32 pair accumulators, then scale and round the packed result in the same CTA. [VERIFY: correctness]
- **Purpose** — Shorten the serial FP32 square-sum chain, reduce issued arithmetic instructions per pair and keep packed data available for the output. The D0.3 ⊗ D0.4 benefit is realized when the packed load, pair arithmetic and packed store connect end to end.
- **Trigger condition** — The large path exposes adjacent BF16 pairs with the source's vector layout and supports SM100 pair arithmetic.
- **Cost** — [ESTIMATE, oracle `_rms_stream` body and its square and scale helpers] For the sum segment, the logical lane retains up to eight packed activation words and eight packed weight words and two independent FP32x2 accumulators (four 32-bit words). Each vector's eight words feed alternating chains. The pair sum and horizontal fold collapse the four partials to one scalar per vector, and the row reduction yields one scale per row. The fold ends both pair-accumulator live ranges. In the output segment the packed input and weight, row scale and accumulating packed output coexist. Transient unpacked FP32 operands live for the current pair and die after rounding. The conservative persistent-data budget is 25 words in the output segment, from 8 activation + 8 weight + 1 scale + 8 output, before reduction scratch, addressing and temporary pair operands. These are source-level budgets, independent of compiler physical allocation. If compilation spills, first shorten unpacked lifetimes, then consume and retire each input word and weight word with its result. If spills persist, report the budget as falsified for meta diagnosis.
- **Depends on** — ⇐ D0.3 | ⊗ D0.3 ⇒ D1.2

[EXPR: A=tl.float32 operations and tl.sum; B=tl.inline_asm_elementwise for fma.rn.f32x2 / add.rn.f32x2 / mul.rn.f32x2 / cvt.rn.bf16x2.f32; C=->]. Use native scalar FP32 operations for the row path and the oracle's rung B on the aligned streaming path. Check the compiled PTX and the resulting numeric contract. Source launches use `enable_fp_fusion=False`, with the deliberate packed FMA inside the streaming square accumulation.

### M0 Gate

- [ ] Entry prerequisite — a whole-machine smoke certificate shows that each real-shape specialization lowers and completes its launches. Include the strided fallback in local probe coverage. Clear the placeholder ledger before submitting M0-gate.
- [ ] [VERIFY: correctness] D0.1 and §5 pass on the entire group. Correctness probes cover full-row normalization in both paths, distinct column weights and the fallback and odd-tail cases.
- [ ] Architecture conformance via launch probe — [ESTIMATE, D0.1–D0.3 and source call sites] CUPTI attributes exactly one compute launch to each nonempty call, and the launch probe confirms the exact starting grid and block sizes in the Worked Example. Check no scratch allocation or secondary launch is made by the algorithm. Shared memory reported by the compiler can include the reduction lowering. D0.2's launch-size equality is a starting-configuration check at M0.
- [ ] Mechanism-verification line via compile and launch probe — [ESTIMATE, D0.3–D0.4 and Worked Example traffic and live-set accounts] Compiled streaming PTX contains 32-byte activation loads and output stores and packed FP32 square accumulation and paired BF16 rounding. Check the even specialization and verify the predicated odd-tail store using a destination canary and a golden comparison. Require compiler-reported `regs_per_thread <= 255` and zero allocated spills for the graded specializations. The packed-width check detects instruction scalarization that plain correctness tolerates. Record a `PROBE PASS` for the mechanism with the job and compiled facts.

### D1.1 Narrow the short-path collective

- **Action** — Measure smaller cooperative widths on the short path with the same output shards and full-row replica per CTA.
- **Purpose** — Reduce cross-warp coordination, especially when launch-scale latency dominates. A single warp can reduce without a cross-warp handoff.
- **Trigger condition** — Once M0 is green, test the source width against one warp on each short-batch dispatch band. If the one-warp candidate loses or spills, try two warps. If the shortlist remains near the source, check the untested alternative from the source's four- and eight-warp settings. [ESTIMATE, bounded trial set from the source variants and the intra-warp reduction limit] Candidate widths are 1, 2, 4 and 8 warps. Use the same setting for all workloads in a dispatch band.
- **Cost** — [ESTIMATE, fixed H/S] Reducing warps saves reduction coordination and increases per-lane work roughly in inverse proportion to thread count. Print the compiled warp count and for the single-warp case verify that the reduction has no CTA-wide barrier. Retain a correctness-passing speedup outside noise whose full-group measurement improves device time and whose board score improves. Otherwise restore the prior width.
- **Depends on** — ⇐ D0.2

[EXPR: A=num_warps; B=triton.Config(num_warps=...); C=->]. Record the launch setting used by the compiled candidate in the probe job.

### D1.2 Price the streaming cache split

- **Action** — A/B the cache policy of each streaming operand class with the packed width and arithmetic held fixed.
- **Purpose** — Distinguish reuse of the common weight from the activation and output streams. The historical prior observations make the retained-weight policy the first candidate to keep.
- **Trigger condition** — After the short-path choice, test default coherent allocation on activation loads and output stores separately against their source no-allocate forms. If both look equivalent within noise, price the paired default choice once to account for shared L1 pressure. Test default coherent weight loads against the source retained-weight form once on both streaming sizes if the streaming comparison remains inconclusive or needs confirmation. Use the source variants as the initial incumbent.
- **Cost** — [ESTIMATE, Worked Example] Cache allocation may displace common weights or change stream service time while valid activation payload and output payload remain fixed. Print the actual cache opcode variant in the compiled PTX and confirm vector width survives. Keep a correctness-passing, outside-noise win on device time and full-group score. Restore the source policy for every losing or unpriced switch.
- **Depends on** — ⇐ D0.3 D0.4

[EXPR: A=tl.load(cache_modifier=..., eviction_policy=...) and tl.store(cache_modifier=..., eviction_policy=...); B=tl.inline_asm_elementwise for ld.global.L1::no_allocate.v8.u32 / ld.global.nc.L1::evict_last.v8.u32 / st.global.L1::no_allocate.v8.u32 and their undecorated vector forms; C=->]. The measuring job should report the compiled form, including the source form when it remains the winner.

### D1.3 Complete the D0.1 issue-order and live-set ledger

- **Action** — Verify the matched issue-order and fragment-retirement ledger for the retained row and packed specializations with a GPU probe.
- **Purpose** — Preserve the current-row statistic handoff and bound the payload that survives into the epilogue so reducing one live range does not open another.
- **Trigger condition** — After the coordination and cache choices are settled, inspect each retained dispatch specialization against the measured ordering in the Worked Example. For a single-warp candidate the collective is warp-local. The consumer always uses the statistic from the current row of the current CTA tile. Asynchronous waits and prologue prewarm are inapplicable.
- **Cost** — [ESTIMATE, paired segment ledger below] Count non-accumulator payload in logical 32-bit words per lane. Address, predicate and compiler-introduced shuffle or scratch temporaries have a separate compiled-resource account. If a retained variant violates the ledger or spills, use the candidate below for the affected path and remeasure against the retained build before changing it.
- **Depends on** — ⇐ D1.1 D1.2

| Path and segment | Issue order, coexisting fragments and retirement | Non-accumulator payload cap [ESTIMATE] |
|---|---|---|
| Row · activation supply and square updates | The owned activation survives the statistic calculation. Other stripes may issue ahead of their uses, with the FP32 square updates following the D0.2 order. Retire each converted temporary stripe at its last square update. In the unsharded fallback the owned input alone supplies the squares. | Owned activation plus the current decoded stripe. Pending BF16 load results are tracked separately in the compiled live counts. |
| Row · collective and scale | Issue the owned weight load during the same-row reduction. The owned activation and weight can coexist with the departing square partials. The collective consumes the vector partials and the reciprocal square root consumes the row statistic. | Owned activation, owned weight and one row scalar. |
| Row · scale, round and write | Scale the owned activation, apply the owned weight, and round for the destination. Each operand fragment retires at its last multiply, the final FP32 result retires at conversion, and the BF16 fragment retires at its store. End the scale lifetime at its last multiply. | Owned activation, owned weight, one row scalar and one output fragment. |
| Packed · supply and pair squares | Issue packed activation first. Keep it packed for the eventual epilogue while the current FP32 pair feeds the alternating square chains. Retire each decoded pair at its last square use and both square chains at the fold. | One packed activation vector and one decoded activation pair. |
| Packed · fold, collective and scale | Fold the chain partials, reduce the same row across lanes, then form the row scale. The packed activation survives. The vector partial and row statistic retire as the collective and reciprocal square root consume them. | One packed activation vector and one row scalar. |
| Packed · weight, pair output and write | Issue packed weight after scale formation in the measured order. Keep the remaining packed operands and scale alongside the built output words. Each pair's decoded operands and FP32 result retire by its BF16 pack, and the output words retire at the vector store. The odd path applies the existing validity guard to that store. | D0.4's persistent payload cap plus one pair each of decoded activation, decoded weight, duplicated scale and FP32 result. |

[EXPR: A=tl.load / tl.sum / tl.rsqrt / tl.store; B=tl.inline_asm_elementwise; C=->]. Rung A is observed on the row lowering and rung B on the packed vector and pair lowering in the Worked Example. Report the active API and compiled supply order in the probe, including where the weight load falls relative to the current row's reduction and scale. Use the compiled data dependencies and last uses to verify the retirement points directly. The issue-order check uses a probe verdict, with SASS as report evidence.

[ESTIMATE] If the issue or live-set check fails, a candidate is to express the weight load at its ledger segment and shorten each decoded operand's last use to its consuming operation. On the packed path, retire each packed input and weight word after producing its output word if an unpack lifetime change alone leaves spills. Recompile, rerun the probe, and compare full-group correctness and device timing to the retained build. If the compiled schedule still defeats the contract, report the first mismatched segment with its observed live count and spill evidence for a priced follow-up.

### M1 Gate

- [ ] [VERIFY: correctness] The retained configuration passes §5 across the full group.
- [ ] Mechanism-verification line via compile and launch probe — confirm the retained D1.1 warp count and D1.2 cache opcodes directly from the tested configuration and compiled PTX, plus the source-equivalent packed vector width and zero allocated spills. If a single-warp reduction wins, confirm CTA-wide reduction synchronization is absent in that specialization. [ESTIMATE, D1.1–D1.2] A cache-only change should leave one activation vector read and one output vector stored per valid row vector, plus the same clamped odd-tail load. Require a `PROBE PASS` on the selected variant even when it is the incumbent.
- [ ] D1.3 mechanism-verification line via GPU probe — report `PROBE PASS` for the measured supply-order relations and segment retirement points on the retained row launches, strided fallback and even and odd packed launches. Pair each issue observation with the live payload and peak observed live count for that segment. Check the logical payload caps and zero allocated spills separately. Include the GPU job, compiled specialization and correctness result in the report.
- [ ] [ESTIMATE, acceptance threshold set by §0] Full-group device geomean ≤ **0.0044 ms** at the frozen card settings, using `cupti_kernel_span`. Record per-workload SOL scores and their mean separately for the product objective.
- [ ] Dispose of any received deferred lines. If the graph is exhausted below the timing gate or short of the product objective, send meta the selected variants, paired readings, and the largest remaining per-workload SOL gaps for diagnosis. A fully swept lever that loses at the source value while the gate still misses triggers a meta joint-coupling probe before any topology amendment.

**Four-state ruling for both gates.** Record each clean `PASS` on one line with the measured job and observation. For a missed mechanism row with timing PASS, attribute the timing gain and resolve the mechanism before closing. `DEFERRED` requires all three conditions together: reference reachability within the same envelope, measured local non-response with a mechanism explanation, and a named receiving decision and gate. The receiving gate falsifies the attribution if its lever lands and the metric still fails to respond. It must issue PASS or a final INFEASIBLE ruling. Correctness and structural completion are rigid throughout. `N/A (workload-structural)` removes a line whose inapplicability only surfaces at runtime. `INFEASIBLE` follows §6. The last gate closes every deferred line.

## 4. Known dead ends

| Decision / bundle | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student attempts banked for v1 | — | — |

## 5. Global correctness / performance gate

Apply the unchanged SOL-ExecBench checker to every workload. [ESTIMATE, exact evaluator contract from `SOL_TOLERANCE_DEFAULTS` and `sol_sanity`] A matched element has absolute error ≤ 0.01 + 0.01 × |golden| and matched fraction must be at least 0.99 in every correctness round. Reject nonfinite results under the card policy. Require every workload to pass and have a valid timing sample. Score with the card's per-workload T_b and T_SOL and the arithmetic mean of scores. Retain the raw CUPTI geomean for the gate.

| Symptom | Diagnosis order |
|---|---|
| Singleton or short case incorrect | Check full-shard coverage, row-versus-shard axes, epsilon and FP32 accumulation. Check each shard writes only its output stripe. |
| Even case passes and odd case crashes or writes a canary | Inspect real pointer alignment, last-row load clamp and store predicate, in that order. |
| Short path slow with clean output | Check initial grid first, then D1.1's compiled warp count and synchronization. If an optional diagnostic shows substantial barrier stalls, inspect the current row's reduction handoff first. |
| Streaming time high | Check packed access width, duplicated valid requests, tail specialization and spills before D1.2 cache A/B. Use compulsory payload divided by device time as an effective-bandwidth diagnostic. |
| Timing passes with weak board score | Use the per-workload score deficits. The short cases are latency limited and the large cases carry most traffic. Rank is established by standalone board-compatible replay. |

## 6. Rules

- Deliver any dependency-respecting slice or bundle. Substeps have no acceptance gate. Before first green, compile and locally probe each delivered contract and record the build round as NEUTRAL. For a risky launch feature, smoke it before mounting another. After green, record one measurement per changed tree and require correctness on every KEEP.
- Submit the milestone gate as its own row, with no delivery attached. `[CLOSES: M<k>-gate]` on a kept delivery allows the driver to file a separate gate row with the same tree and evidence. A notes-only gate row can reuse that tree's KEEP evidence after green.
- Keep the speed watermark outside noise. Use the template noise scale [ESTIMATE, §A.6] of about ±1%. For stepwise companion delivery, begin each change with `part k of n` (`n ≤ 4`, policy limit) and record the shared packed I/O, register and reduction budget. Join bundle decision IDs with `+`. Attribute a REVERT to the composite ID and unbundle for member attribution.
- If the same bundle fails whole-machine twice in succession, unbundle it. A temporary conservative variant is permitted only as that failure response. Record `[PLACEHOLDER: decision → real form]` first in the change and `[RESTORED: decision]` on restoration. Clear all placeholders before the gate row. Freeze signature and topology at M0. Measure only declared levers in later phases.
- Mark reference and job readings `[MEASURED]` with provenance. Mark analytic bounds, expected compiler readings and nominal-model projections `[ESTIMATE]` with derivation. Source constants and card parameters are transcriptions. Preserve the harness, timing window and launch accounting.
- Allowed reads include the open oracle, the card's frozen evaluator and reference material, local `prior/`, and the `hw_kb/triton/sm100/` tree. The campaign-supplied seed is already checked in. `prior/SOURCES.json` records its license as unknown, so verify reuse permission before taking code from a prior source. Online material is for facts and mechanisms. Reject copied online code in milestone, KB or probes. Keep kernel bodies out of the milestone and require independent on-GPU certification for new KB examples.
- Declare INFEASIBLE only with a metric-by-metric reference comparison and a reachability counter-proof. Under template A.6 the driver stops through meta's `cause_class: INFEASIBLE` only for BLOCKED reachability and an optimized floor above `target × 1.20` (policy threshold). A metric the reference meets in the same envelope requires continued diagnosis. The driver owns stopping and routes exhaustion to meta.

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

**Scope and source dispatch.** [ESTIMATE, deterministic launch transcription from `eval/leaderboard/problem.json` group and oracle `kernel.py` lines 8–16 and 168–196] H = 2048, ε = 1e-6, reciprocal H = 1/2048, BF16 throughout the tensor ABI. The row path uses `grid=(B,S)` and contiguous shards of H/S columns. On the contiguous branch the inclusive limits B ≤ 6, ≤ 34, and ≤ 79 select (S, warps) = (4,8), (4,4), (2,4) in order. With B > 79, all three pointers at least 32-byte aligned, all tensors contiguous and capability major ≥ 10, select the streaming tile of two rows, eight warps, and 128 vectors per row. The grid is the ceiling of B/2. Each vector spans 16 BF16 elements, eight 32-bit words or 32 bytes. If the streaming predicate fails for a larger batch, or any input or output is strided, use the one-shard, four-warp row fallback. Empty B returns without launching. Both launches use stage count 1 and disable automatic FP fusion. The starting cache split is input and output `.L1::no_allocate`, and weight `.nc.L1::evict_last`, from `_rms_stream` and `_load_16_bf16`.

| Workload | B | Mode | Starting tile | Grid | Threads per CTA | Board T_b ms [MEASURED, board archive] |
|---|---:|---|---|---|---:|---:|
| wl0 | 6 | row | 512 columns per shard | (6,4) | 256 | 0.005184 |
| wl1 | 1 | row | 512 columns per shard | (1,4) | 256 | 0.006272 |
| wl2 | 34 | row | 512 columns per shard | (34,4) | 128 | 0.0051045 |
| wl3 | 79 | row | 1024 columns per shard | (79,2) | 128 | 0.005088 |
| wl4 | 16254 | stream even | 2 full rows | (8127,) | 256 | 0.0401125 |
| wl5 | 12383 | stream odd | 2 full rows | (6192,) | 256 | 0.03184 |
| wl6 | 64 | row | 1024 columns per shard | (64,2) | 128 | 0.0050565 |

**Traffic and resources.** [ESTIMATE] A cold input/output pass with one compulsory weight read costs `4BH + 2H` bytes. Standard RMSNorm work is about `4BH` FLOPs plus row scalar work, counting one square, a reduction contribution and two scaling multiplies per element. Large-shape intensity approaches 1 FLOP/byte, below the nominal scalar ridge of 10 FLOP/byte (80 TFLOPS ÷ 8 TB/s). The two stream shapes require 133,156,864 and 101,445,632 compulsory bytes, giving optimistic traffic floors of 16.64 µs and 12.68 µs at the nominal bandwidth. These are payload floors, not measured latency targets. The weight occupies 4 KiB, and the CTA reuses it across its two rows. At the CTA request level the streaming activation payload is `2BH` bytes plus 4 KiB in the odd specialization, stores are `2BH` bytes and weight requests are 4 KiB per CTA. Under sharding, activation CTA requests are `2BSH` bytes, plus `2BH` each for weights and stores. Even the largest short case has only 316 KiB of unique activation, and the duplicated reads address the same data. For large cases the activation stream has no multi-CTA reuse beyond the odd-tail same-CTA clamp. The dominant repeated footprint is the 4 KiB weight, which fits in cache. Thus no load-bearing inter-CTA dispatch order or residency gate is justified. Neither branch allocates an algorithm-owned shared buffer. A warp reduction with cross-warp partials can use compiler scratch and a CTA handoff, whose resource cost is checked from the actual compiled launch.

**D1.3 ledger readings.** [MEASURED, B200 jobs 1796498526 and 1796498586 for the row source pages, job 1796498673 for the even packed source page, and cached B200 cubins from the full-group job 1796498451 and row smoke job 1796498541] On the graded row launches the activation loads precede the first reduction shuffle. The owned weight load issues after that shuffle and before the shared reduction exchange. The strided fallback also issues weight during the reduction. In both packed launches the activation vector load precedes the paired square chain and horizontal fold. The same-row shuffle and shared reduction finish before reciprocal square root. The packed weight load then issues before weighted pair rounding and the vector store. The odd specialization lowers its store guard to a predicated exit.

| Starting specialization | Peak live GPRs during activation and local square work | Peak live GPRs from first reduction shuffle to reciprocal square root | Peak live GPRs from reciprocal square root through output packing |
|---|---:|---:|---:|
| Row with 4 shards and 8 warps | 16 | 12 | 10 |
| Row with 4 shards and 4 warps | 23 | 16 | 14 |
| Row with 2 shards and 4 warps | 23 | 21 | 20 |
| Strided row fallback | 26 | 42 | 42 |
| Packed even | 28 | 26 | 29 |
| Packed odd | 27 | 28 | 30 |

[MEASURED, `nvdisasm` live-register counts on the B200 cubins above] These are static live GPR peaks. They include accumulators and compiler temporaries, exclude uniform registers and predicates, and serve as report evidence. The row square-work interval ends at the first shuffle, so any weight-load overlap falls in the collective column. No local-memory load or store was present in the inspected cubins.

[ESTIMATE, logical payload caps] Let `L` be owned elements per lane at the launch width and `P` be packed words per activation vector. At the starting widths, `L = 2, 4, 8, 16` in the row table order and `P = 8`. The row caps in ledger order are `2L`, `2L + 1` and `3L + 1` words. The single-shard activation segment needs only `L` words. The packed caps are `P + 2 = 10`, `P + 1 = 9` and `3P + 1 + 8 = 33` words, including D0.4's 25 persistent words in the last segment. Recompute the row caps if D1.1 changes the launch width. Compare these logical caps to the fragment ledger and use the compiled peaks to account for overlap and temporary storage.

**Evidence boundaries.** Source launch facts are exact transcriptions. The `[ESTIMATE]` labels on the resulting grid, threads, traffic and compiled predicates mark derived expectations. No measured ARCH_REF launch signature is available to pose those predicates as reference fidelity. The M0 resource and launch probe instead checks the declared D0 values. Use the SM100 KB for probe technique and retain timing from the repaired card only.
