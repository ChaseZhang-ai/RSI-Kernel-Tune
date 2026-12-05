# rsi-fb-024 milestone

## 0. Problem statement and target

RMSNorm normalizes each hidden-state row by its own RMS and applies a shared elementwise weight. The SOL-ExecBench card times the full workload group in the Worked Example. The goal is first place on the B200 board, with full correctness and timing coverage. The driver threshold is the explicitly configured device target below.

target_ms: 0.0012134203
target_window: device

- **ARCH_REF.** [MEASURED] `arch_baseline.json` archives SOL-ExecBench T_b at **0.009170267872262413 ms** for the geomean of per-workload CUPTI device medians, with no job ID supplied. The archive lists the same numeric value for end-to-end timing.
- **Target provenance.** The run's `task.toml` sets `[target].ms` explicitly, which the launcher passes as `--target-ms`. This value takes precedence over the driver's baseline-to-target conversion using `--equivalence-ratio`. [ESTIMATE] Dividing ARCH_REF's device value by `target_ms` gives an implied throughput ratio of approximately **7.55737**. The quotient describes the relationship between the two thresholds.
- **REF_BASELINE.** [MEASURED, job 1796480023] The exact official #106629 seed records **0.0051 ms device** and **0.0255 ms end-to-end**, each a full-group geomean. Compare device medians when reporting improvement against this seed. The local starting source, `prior/kernel.py`, is byte-identical to the supplied ORACLE and the job's archived source digest. The dispatch and dataflow below come from that source. The board T_b archive supplies the performance anchor.
- **Window.** `window.toml` gives both sides one call per sample taking hidden states and weight and producing output. The student writes the harness-allocated destination. There is no rebuild segment or asymmetry tax. Use the card's cold-L2, fresh-address device samples in `eval/bench.py` and `eval/leaderboard.py`. The latter runs the definition's eager FP32 reference for correctness.
- **Hardware.** [ESTIMATE] The specification envelope is NVIDIA B200, CC 10.0 (SM100), 148 SMs, nominal 8 TB/s HBM bandwidth, and card locks of 1500 MHz SM and 3996 MHz memory. Each SM has 65,536 32-bit registers, up to 64 resident warps and 228 KiB shared memory, with limits of 255 registers per thread and 227 KiB shared memory per block. This operator uses SIMT FP32, so there is no MMA atom to specify. Sources are the card, `docs/target-hardware.md`, and the [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/13.0.0/blackwell-tuning-guide/index.html).

## 1. Problem contract (Math Spec)

For batch size B and hidden width H, `hidden_states` and `output` are BF16 tensors of shape (B, H), and `weight` is a BF16 vector of shape (H,). The graded layout is contiguous row-major. The local source also accepts valid strided views via its affine-stride path. The interface is destination-passing `run(hidden_states, weight, output)` and writes output in place.

For row r and column j, let x and w be the input and weight promoted to FP32. The row statistic is the mean of x[r,k] squared over all H columns. The output is the BF16 rounding of (x[r,j] × reciprocal_square_root(row statistic + epsilon)) × w[j], with the fixed epsilon in the Worked Example. The weight is broadcast across rows. Each row depends only on its own hidden states and the supplied weight. Check the full-width mean, epsilon placement inside the square root, weight indexing, and final BF16 conversion when diagnosing numerical errors.

## 2. Decision DAG + phase order

| Phase | Build or measurement order |
| --- | --- |
| M0 | D0.1 defines the fused dataflow and precision. D0.2 mounts the sharded and stride-aware routes. D0.3 ⊗ D0.4 mounts the aligned streaming route. Smoke all routes at real shapes, then submit M0-gate alone. |
| M1 | D1.1 measures the small-route launch lever. D1.2 measures the streaming cache levers. They can be measured independently after M0. D1.3 reconciles the best accepted tree's reading with the active target before the separate M1-gate row. |

D0.1 ⇒ D0.2 and D0.3. D0.3 ⇒ D0.4. D0.2 ⇒ D1.1. D0.3 and D0.4 ⇒ D1.2. D1.1 and D1.2 ⇒ D1.3. The signature and resource topology freeze at M0 closure. When M1 exhausts its candidates with device time above target, return the final readings and uncovered bottleneck to meta for diagnosis.

## 3. Decision details

### M0 — Fuse the operation and mount the source dispatch

Build the real forms against the DPS entry point. Each decision has a compile and local-contract self-check. The wide-memory path needs synchronized smoke at its first mounting, including both tail specializations.

#### D0.1 Fused row statistic and output

- Action: Write the complete normalized output in a single dispatch per nonempty call. [VERIFY: correctness]
- Purpose: Keep the activation, row statistic, and affine computation inside the CTA that owns each destination tile.
- Trigger condition: Every route, including the strided route. An empty batch returns without dispatch.
- Cost: [ESTIMATE] One device launch per nonempty call and zero bytes of global intermediate state, from the direct DPS dataflow in ORACLE `run` and both kernel bodies. Keep the square statistic and affine calculation in FP32 and round once to BF16. Reject pre-folding the weight on the host because it is a runtime input and the statistic is row-dependent. Reject a low-precision partial sum and an external inverse-RMS buffer because the source keeps the full statistic in FP32 inside each CTA.
- Depends on: ⇒ D0.2, D0.3

#### D0.2 Replicated reduction for sharded stores

- Action: Give each small-route CTA one row and one exclusive output shard, with a full row reduction in every shard. Keep the same row-reduction path with affine strides for the fallback. [VERIFY: correctness]
- Purpose: Expose more runnable CTAs when the batch alone offers little parallelism. Keep the output write disjoint without an intermediate or a second launch.
- Trigger condition: Use the batch cutoffs and ordered branch values from the Worked Example. Apply the source's full-width stride-aware fallback for noncontiguous views and ineligible large batches. Small contiguous inputs still use the batch-tier table if their bases lack the streaming alignment. [GATHER: none]
- Cost: [ESTIMATE] With S shards and Q = H/S, each CTA reads H activation elements, retains its own Q values and weights, and folds the other Q-wide slices into its lane-local FP32 sum before one CTA row reduction. Each row issues S full activation reads and one complete row of weight loads and output stores. On this route the source visits the owned shard first, then the other shards in XOR order, covering every column exactly once per CTA. There is no cross-CTA merge. No column mask is needed at the exact divisors in the Worked Example. The source `num_warps` values are the M0 starting values and are tunable, measured round by round in D1.1. Source is ORACLE `_rms_rows` and `run` (lines 19–40 and 185–197).
- Depends on: ⇐ D0.1 ⇒ D1.1

#### D0.3 Aligned streaming tile and boundary path

- Action: Stream consecutive rows through aligned packed vectors, with one CTA per row tile and a separate even/tail specialization. [VERIFY: correctness]
- Purpose: Reduce global instruction count on the large path and let the activation and output stream without interfering with reuse of the small shared weight vector.
- Trigger condition: The source's large-batch route with contiguous tensors, the specified base alignment on all three pointers, and the device capability guard in the Worked Example. Aligned full tiles have unmasked accesses. In the odd specialization, clamp the input row of the invalid slot to the last valid row before wide loads and predicate its output store. [GATHER: none]
- Cost: [ESTIMATE] Use the source's 32-byte per-lane activation and weight access and equally wide destination store. The row-local tile shares the same weight vector across its rows. The final odd tile may re-read one valid activation row, with zero out-of-range reads and zero writes for the invalid row. Cache starting values are activation load/output store `L1::no_allocate` and noncoherent weight load `nc.L1::evict_last`, tunable in D1.2. Source is ORACLE `_load_16_bf16`, `_rms_stream`, and `run` (lines 43–53, 102–165 and 173–183). [EXPR: A=tl.load(cache_modifier=..., eviction_policy=...) / tl.store(cache_modifier=..., eviction_policy=...) | B=tl.inline_asm_elementwise with .v8.u32 and the source cache modifiers | ->] The GPU job records the live specialization's access width and requested modifiers from its compiled PTX. Confirm width by the direct instruction footprint and boundary safety by probe. [EXPR: A=tl.load(mask=..., other=...) / tl.store(mask=...) | B=tl.inline_asm_elementwise wide store with a row predicate and a clamped source row | ->] Check the live even and odd forms and require the odd-tail canary probe.
- Depends on: ⇐ D0.1 ⊗ D0.4 ⇒ D0.4, D1.2

#### D0.4 Register-resident packed FP32 reduce and writeback

- Action: Preserve packed activation words through the row reduction, then consume them with the broadcast weights and the FP32 inverse RMS to produce directly storeable BF16 words. [VERIFY: correctness]
- Purpose: Convert each BF16 component exactly to FP32 where it is needed, shorten the square accumulation dependency chain, and keep the streaming path's memory and arithmetic packed end to end. The D0.3 ⊗ D0.4 benefit is realized when the packed arithmetic produces the packed wide-store payload, at completion of D0.4.
- Trigger condition: Every aligned streaming tile. [SYNC: none] All participating warps compute and reduce. The compiler's intra-CTA row reduction can exchange scalar partials between warps. [PHASE: none] There are no separate phased consumer groups.
- Cost: [ESTIMATE] Two independent packed FP32 accumulation chains per lane. Merge them to one scalar per vector before the row reduction. Use separate FP32 scaling and weight multiplication and one round-to-nearest BF16 packing at the end. The starting launch uses `num_stages=1` and `enable_fp_fusion=False` as in the source. Its static unroll has no asynchronous supply loop or wait depth to tune. Source is ORACLE `_accumulate_squares`, `_scale_bf16_pair`, `_rms_stream`, and `run` (lines 56–99, 118–165, 178–181). [EXPR: A=tl.sum(input, axis, keep_dims=False) with FP32 lane partials | B=tl.inline_asm_elementwise with packed FP32 square/accumulate and multiply, then tl.sum(input, axis, keep_dims=False) for the row | ->] Record the packed operation footprint from live compiled PTX. An alternating BF16 pair pattern with signed, varying weights checks lane order and final packing on GPU.
- Depends on: ⇐ D0.3 ⊗ D0.3 ⇒ D1.2

**M0 resource topology and falsification**

- **Intermediate consumption-path ledger:** none. The source has no MMA producer or consumer. There are no explicit operand exchange surfaces or global intermediate buffers. Inter-warp scalar reduction scratch is compiler-owned. The source has no async waits, prologue beats, or tensor chains to overlap.
- **Segment A, small-route reduction** (D0.2). [ESTIMATE] Keep the owned activation shard and its weights, the running lane partials, and at most one transient incoming shard in the logical live set. With v = Q divided by the starting CTA thread count at the dense mapping, reserve roughly 4v FP32 words per thread for those values before address and reduction temporaries. In the stream, the corresponding segment (D0.3–D0.4) may coexist with the packed activation and weight, two packed FP32 chains, and one current unpacked pair. The streaming payload and compiler inspection are itemized in the Worked Example.
- **Segment B, reduction to writeback** (D0.2 and D0.4). [ESTIMATE] Keep the row inverse RMS plus the owned activation and weight slice or packed vectors. The reduction collapses the partials, ending their live ranges before packing output. The streaming conversion to BF16 ends the corresponding expanded FP32 result's live range. The store consumes the packed result and ends that range. These orderings follow the ORACLE reduction-to-store boundaries.
- **Over-budget handling.** Inspect compiler scratch and spill indicators from the live specialization. If registers spill, shorten temporary address and unpack lifetimes first, then remove simultaneous expanded pairs. Persistent spills falsify the planned liveness budget and go to meta with the offending specialization and compiler report. Preserve the dataflow while diagnosing it.
- **Evidence and ruling.** The archives have no measured launch/resource signature for T_b and this run has no NCU collection path or automatic SASS census. The M0 starting launch expectations therefore come from the source dispatch and arithmetic below. Use a synchronized GPU probe of the actual specialization and its launch trace and compiled metadata. This checks the student launch and topology against the declared decisions. A mismatched launch or ownership result falsifies that topology item at M0 and requires repair and re-probe before closure.

### M0 Gate

- Whole-machine smoke prerequisite. The lineage must hold a passing GPU smoke for the real DPS launch on every graded shape, covering both packed specializations, plus a smoke of the affine fallback. Synchronize each launch. Exercise the singleton with fresh pointers before relying on coverage.
- Correctness and precision under §5 for the full group. [VERIFY: correctness] Check D0.1–D0.4, including weighted epilogue equivalence and odd-tail destination bounds.
- Architecture conformance against D0.1–D0.4. [ESTIMATE] Check the actual launch trace for one compute kernel per nonempty call and the Worked Example grid and starting CTA sizes. Confirm paired FP32 operations and 32-byte global load/store forms in the launched aligned specialization's compiled PTX. Record compiler register, spill, and shared-memory metadata for attribution.
- **Mechanism-verification line.** [ESTIMATE] In a focused restricted-grid GPU correctness probe of D0.2, only the first of S output shards may change, and every output it writes must reflect a statistic taken over H columns. Perturb the unowned columns and check both the owned output against the full-row formula and the unchanged sentinel in every unowned output. Expected touched width is exactly H/S, from the fixed shard ownership and replicated reduction. The equivalent independent row mapping and odd-tail guard for D0.3–D0.4 are checked with two deliberately different rows and an output canary. Require `PROBE PASS` on these local contracts. [VERIFY: correctness]

### M1 — Price source launch and cache variants within M0

Preserve sharding, streaming vector width, and precision while measuring the trade-off between small-row reduction overhead and contiguous per-thread work, and between streaming cache allocation and weight reuse.

#### D1.1 Small-route warp count

- Action: Compare the source's small-route warp counts at fixed output ownership, one batch tier at a time.
- Purpose: Reduce launch-bound and intra-CTA reduction overhead without giving up the replicated-reduction grid.
- Trigger condition: After M0 and while improving the full-group device reading. [ESTIMATE] Try `num_warps` in {4, 8}, the observed small-route source launch values, starting at the table entry. Measure the singleton tier first, then the other two tiers if the graph is still active. Leave the stride fallback and the large route fixed during each comparison.
- Cost: [ESTIMATE] Halving the warp count doubles logical items per thread at fixed Q and can increase register pressure. The smaller block reduces the number of warp partials and may widen contiguous per-thread memory ops. Log actual warp count from the launched specialization's metadata, plus compiler spills and the existing route coverage. Retain a change only when the affected workload device reading improves beyond noise, full coverage passes, and the full-group KEEP rule agrees. Use paired cold-L2 readings with order reversal for a disputed result. [EXPR: A=kernel[grid](..., num_warps=...) | B=triton.Config(kwargs, num_warps=...) passed as launch metadata for a separately compiled candidate | ->]
- Depends on: ⇐ D0.2

#### D1.2 Stream cache allocation and weight retention

- Action: Compare the source cache qualifiers with the default policy, on one stream at a time, holding the wide access form and odd-tail guard constant.
- Purpose: Determine whether activation and output bypass of L1 or weight retention explains part of the large-route device cost.
- Trigger condition: After M0 when the large-route device medians warrant bandwidth tuning. [ESTIMATE] Compare source against default first for activation load, then for destination store, then for weight load. Keep the best accepted tree between comparisons. For weight, compare default coherent load with the source's noncoherent retention choice as one access-policy variant.
- Cost: [ESTIMATE] Default allocation can occupy L1 with data touched once. Retention can help the same weight feed several CTAs, with no change in compulsory bytes. Check the live compiled access-policy form and width in the GPU job for each variant. Treat an identical lowering as a single candidate, and retain the M0 policy after a loss or tie. Verify all workloads and check both streaming forms in each kept comparison. [EXPR: A=tl.load(cache_modifier=..., eviction_policy=...) / tl.store(cache_modifier=..., eviction_policy=...) | B=tl.inline_asm_elementwise with the same .v8.u32 form and source or default cache qualifier | ->]
- Depends on: ⇐ D0.3, D0.4

#### D1.3 Reconcile the final device reading with the active target

- Action: Record the final-rung comparison for the best accepted tree using §0's `target_ms` and `target_window`.
- Purpose: Make milestone closure and the driver stop condition use the same device threshold.
- Trigger condition: After D1.1 and D1.2 have been adjudicated, use a correctness-PASS job with complete per-workload CUPTI device timing for the kept tree.
- Cost: Reuse that tree's full-group device geomean and record its job, timing coverage, and gap to the active target. If it exceeds the target, report the measured shortfall to meta.
- Depends on: ⇐ D1.1, D1.2

### M1 Gate

- Correctness and full timing coverage under §5 for the kept tree.
- Performance ladder, final rung. [MEASURED] Require the kept tree's `device_median_ms`, the geometric mean of CUPTI device medians across all graded workloads, to be ≤ §0's `target_ms` in its declared `device` window. Use §0 for the measured ARCH_REF anchor and the explicit target's provenance.
- **Mechanism-verification line.** [ESTIMATE] For D1.1 each compared specialization must show its intended observed `num_warps` with the same grid. For D1.2 the live compiled PTX must show the intended cache form and preserve exactly 32 bytes per wide access for both streaming routes, as derived from 16 BF16 elements per vector. Require a job record of the selected values and the direct artifact result. Identical cache lowering provides no variant evidence and leaves the source setting selected. A speed reading with a mismatched footprint requires attribution before this phase closes.

**Four-state ruling (both gates).** PASS records one line per item with its measured value and job or probe evidence. N/A removes a line only when runtime uncovers structural inapplicability. DEFERRED requires all three conditions together: reachability in the same resource envelope, measured nonresponse to local levers with an explanation, and a named later milestone and mechanism that can falsify the explanation. Where rules permit degraded reachability evidence, identify it as first-principles [ESTIMATE] and require the receiver's falsification experiment. Correctness, structural completion and lines owned by local levers require resolution at their own gate. The final gate resolves every previously deferred line as PASS or INFEASIBLE. A falsified hand-down cannot be deferred again. INFEASIBLE follows §6.

## 4. Known dead ends

No student trajectory at v1.

| Decision or bundle | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |

## 5. Global correctness / performance gate

- **Correctness.** [ESTIMATE] Apply the fixed SOL judge contract in `eval/leaderboard.py`: at least 0.99 of elements within absolute error 0.01 + 0.01 × |reference| per output and round, with the card's shape, dtype and finite-value rules. Apply the card's active precision and integrity checks as shipped. Exercise signed nonuniform weights, zero rows, large and small magnitudes, strided views and misaligned contiguous bases in local checks. The shipped harness owns acceptance tolerances.
- **Performance.** Use the geometric mean of all per-workload device medians for the driver. Read the per-workload medians and the mean of the card's per-workload SOL scores for leaderboard diagnosis. A missing workload timing invalidates a full-card claim. The library timing in §0 is the product comparison. End-to-end timing is reported with its own window.
- **Coverage evidence.** [MEASURED] `prior/official-feedback.json` records latest completed #106672 at 0.574485 SOL with 6/7 timings and a singleton RUNTIME_ERROR. The highest reported incomplete archived trial is #106598 at 0.608457 SOL with 6/7 timings and no identified failure in its receipt. The fully timed #106629 scored 0.677491 SOL, versus the archived December 5 public snapshot at 0.804199. Use D0.2 and D1.1 to establish fresh-pointer singleton correctness and timing before judging small-route gains. Exercise both large routes before promotion. These archived scores motivate coverage and prioritization.
- **Diagnosis.** For missing timing, check synchronized completion, chosen grid and the activity record. For a slow small route with valid coverage, check launch parallelism, global-memory vector width and reduction overhead in that order. For a slow stream with valid coverage, check actual wide accesses, tail predicate, spills and the requested cache policy. No reference stall, tensor, or DRAM measurement is available for this card.

## 6. Rules

- Deliver any dependency-closed slice or bundle, with the `+`-joined decision IDs and shared budget/knob ledger for a bundle. A REVERT applies to that bundle. Record the composite dead end and retry a smaller bundle unless a changed precondition justifies the same combination.
- When splitting a companion group, begin the change with `part k of n` (n ≤ 4, policy limit). Before whole-machine green, keep local compile/probe evidence and record build substeps as NEUTRAL. After green, intermediate companion commits require compile and correctness PASS, with the performance bill settled at group completion or the milestone gate. Submit finish rows alone. After green a KEEP with `[CLOSES: M<k>-gate]` can file the gate separately with the same result. A notes-only gate can reuse the same tree's last KEEP.
- Measure each post-green commit once and label the evidence. Hold the accepted device-time watermark against clear regressions [ESTIMATE] outside the policy noise allowance of about ±1%. Mount first-time high-risk runtime mechanisms individually with a smoke after each mount. After the same bundle fails whole-machine twice, unbundle and isolate the failing mount. Only under that failure trigger may a conservative diagnostic form be used temporarily. Declare it with `[PLACEHOLDER: D<x>.<y> → <real form>]`, restore the real form using `[RESTORED: D<x>.<y>]`, and clear the ledger before submitting the gate.
- Label reference observations [MEASURED] with their job or archive and analytic expectations [ESTIMATE] with the derivation. Source parameter transcriptions and hardware specifications are identified as such. Preserve probe job evidence and distinguish compiler output, timings and structural estimates.
- Open references in `loop.toml`, the local `prior/` and starting tree, card inputs and `hw_kb/triton/sm100/` are readable. Reuse source where the licence permits it and preserve attribution. `prior/SOURCES.json` lists the exact seed licence as unknown. Use public material to learn mechanisms. The harness forbids copying code seen online into this milestone, the KB, or a probe. Use original probes and certify new KB entries on GPU. Keep implementation bodies and hardware usage recipes out of milestone text. Respect evaluator fences and the run's read-set restrictions.
- For INFEASIBLE, present a metric-by-metric comparison and a reachability counter-proof to meta. The driver stops through `cause_class: INFEASIBLE` only when reachability is BLOCKED and `floor_opt > target × 1.20` (policy threshold). If reachability remains OPEN, return the measured gap and remaining attribution to meta.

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

**Shape and initial dispatch.** [ESTIMATE] The shape constants are exact card inputs from `eval/leaderboard/problem.json`, with H = 2048 and epsilon = 1e-6. The branch parameters are exact source transcriptions from ORACLE `_ROW_CONFIGS`, `_STREAM_CONFIG`, `_STRIDED_CONFIG` and `run` (lines 8–16 and 168–197). Grid and thread footprints are derived from those values (32 threads per warp).

| Workload | B | Route | Rows/CTA | Output cols per row/CTA | Grid | Starting warps / threads |
| --- | ---: | --- | ---: | ---: | --- | --- |
| wl0 | 6 | Sharded | 1 | 512 | (6, 4) | 8 / 256 |
| wl1 | 1 | Sharded | 1 | 512 | (1, 4) | 8 / 256 |
| wl2 | 34 | Sharded | 1 | 512 | (34, 4) | 4 / 128 |
| wl3 | 79 | Sharded | 1 | 1024 | (79, 2) | 4 / 128 |
| wl4 | 16254 | Stream, even | 2 | 2048 | (8127,) | 8 / 256 |
| wl5 | 12383 | Stream, odd | 2 | 2048 | (6192,) | 8 / 256 |
| wl6 | 64 | Sharded | 1 | 1024 | (64, 2) | 4 / 128 |

[ESTIMATE] Use the first applicable contiguous small-route tier at B ≤ 6, B ≤ 34, or B ≤ 79. The shard counts are 4, 4 and 2 respectively. The small grid axes are row then output shard. The stream activates for B > 79 with all three tensors contiguous, all bases 32-byte aligned, and device capability major ≥ 10. Its CTA owns two consecutive full rows, or 128 aligned vectors per row, one vector per lane at the source launch. The strided/default path uses one full-width shard, grid (B, 1), and four warps. For a large contiguous tensor that fails the aligned route's guards, use that default path as well. Both launches in the source use `num_stages=1` and `enable_fp_fusion=False`.

**Resource bill.** [ESTIMATE] In the stream, 16 BF16 elements occupy eight 32-bit words per vector. The logical live set before row reduction holds eight activation and eight weight words per lane, four words for the two FP32x2 chains, and two FP32 words for a current widened pair, about 22 data words before compiler temporaries. At writeback, the retained inputs and packed result occupy up to 24 words, plus the inverse and transient unpack/multiply state. In the sharded route the three dense mappings give v = 2, 4, 8 respectively in D0.2's logical accounting. Packed input and weight retention avoid an additional global pass. [MEASURED] `prior/sm100-dense-resources.json` records offline compiler outputs for the exact source. It reports 16 or 32 bytes of reduction scratch for these starting variants and 32/39 registers per thread for the even/odd stream. These are inspection observations without a GPU job ID. Compiler allocation may vary and the gate does not pin these readings.

**Compulsory traffic and dispatch classification.** [ESTIMATE] The minimum bytes are 2BH to read activations, 2BH to write the result and 2H for weights. The bulk math is about 4BH FP32 operations (a square, a reduction add and two multiplies per element, plus lower-order scaling, epsilon and inverse square root per row). That is approximately 1 FLOP/byte for the large batches. A nominal FP32 FMA peak of 56.8 TFLOP/s at the card clock (148 SMs × 128 FP32 lanes × 2 FLOP × 1.5 GHz) gives a ridge around 7.1 FLOP/byte at 8 TB/s. The large cases have 133,156,864 and 101,445,632 compulsory bytes, corresponding to HBM-only transfer estimates of 16.64 and 12.68 μs. Compare these as diagnostics for the cold stream. The large activation alone is about 66.6 or 50.7 MB versus roughly 126 MB of aggregate B200 L2, and is consumed once per row tile. The output stream can push the total through cache capacity without introducing any repeated read of the large working set. The only repeatedly referenced input on the stream route is the 4 KiB weight. The shard-route activation rereads are confined to small footprints, at most 316 KiB. The large case is bandwidth-oriented and the short cases are launch/parallelism-sensitive. Cache-sensitive inter-CTA rasterization is non-load-bearing because there is no large reused input to make resident. Hardware sources are the card clock, the [B200 SM description](https://cvw.cac.cornell.edu/gpu-architecture/horizon-gpus-blackwell-b200/b200_sm), and the [B200 memory hierarchy figures](https://github.com/jax-ml/scaling-book/blob/main/gpus.md).


**Coverage and timing context.** [MEASURED, job 1796480023] The archived seed's device medians are 2.7, 2.9, 2.8, 2.9, 25.3, 20.5 and 2.9 μs in card order. The seed shows a full-coverage starting point and puts the singleton and the even/odd stream in separate diagnostic regimes. Use the card's per-workload score readback to track leaderboard progress. The driver's threshold is §0's explicit device target. The official rank comes from the board score.
