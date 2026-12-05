# Causal paged MLA prefill milestone v1

## 0. Problem statement and target

Compute causal MLA prefill over a ragged batch with a page-indexed shared latent KV cache. The frozen workload and starting launch table are in the Worked Example. Grade on NVIDIA B200, compute capability 10.0 (SM100), with the frozen SOL-ExecBench card and its B200 clock settings. The hardware envelope is 64 Ki 32-bit registers and 228 KiB shared memory per SM, 255 registers per thread and 227 KiB shared memory per CTA. Nominal dense BF16 peak is about 2.25 PFLOP/s and HBM bandwidth is up to 8 TB/s per GPU [ESTIMATE: specification envelope at nominal clocks]. [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/archive/12.9.2/blackwell-tuning-guide/index.html), [NVIDIA DGX B200 datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/h226p7256j0xwmhmx4qqc1t3dv4jqg2m.pdf)

target_ms: 0.0011783232
target_window: device

- ARCH_REF is the frozen board scoring baseline T_b, group geometric mean 1.9569179874062397 ms device [MEASURED, frozen card / arch_baseline.json, job ID unavailable]. The dispatcher sets an explicit device stop target in `task/task.toml`, equivalent to about 1660.77× the ARCH_REF device throughput [ESTIMATE: divide the archival device time by the configured target]. The target also matches the frozen group geometric mean of T_SOL to the task file's precision [ESTIMATE: aggregate the card's per-workload SOL times]. Use the override as written. The source architecture comes from the oracle call sites and the exact deployed control. The archive contains timing for the board baseline and no hardware signature connecting that baseline to the source.
- REF_BASELINE is the B200-validated deployed control, revision `6d68303`, with 0.0467 ms device and 0.0932 ms end-to-end [MEASURED, job 1796488358]. Use the device reading for a separate product comparison. For board rank use the official mean SOL score. The teacher's frozen review records leader 103897 at 0.992937 SOL and 15.986 µs board latency, and warmstart 107558 at 0.970082 SOL and 48.527 µs [MEASURED, official submission results]. Board latency and local device time have separate clocks and aggregation.
- `eval/bench.py` and `eval/leaderboard.py` run the frozen definition reference, judge both outputs, and time the complete call via CUPTI. The `window.toml` ledger has symmetric inputs and outputs and zero asymmetry tax. Every gather, partition and merge launched by the student belongs to that call. Both baseline archives lack per-kernel and NCU tables. Topology checks below use launch and compiler evidence or GPU probes, with analytical bounds where labeled.

## 1. Problem contract (Math Spec)

The module-level positional interface is `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Both trailing destinations are preallocated. Write in place and return nothing. Let `Q` denote total query tokens, `R` requests, `P` allocated pages, `I` page-index entries, `H` query heads, `Dc` latent width and `Dp` positional width.

| Tensor | Shape | Type |
|---|---|---|
| q_nope, q_pe | [Q,H,Dc], [Q,H,Dp] | BF16 |
| ckv_cache, kpe_cache | [P,page_size,Dc], [P,page_size,Dp] | BF16 |
| qo_indptr, kv_indptr | [R+1] each | INT32 |
| kv_indices | [I] | INT32 |
| sm_scale | scalar | FP32 |
| output, lse | [Q,H,Dc], [Q,H] | BF16, FP32 |

Use the card's contiguous layout, with feature contiguous in the feature-bearing tensors. For request `r`, take its query and page-list intervals from adjacent indptr entries. For local query `i`, with query length `q` and KV length `k`, visible page-list positions are `0 ≤ j < k` with `j ≤ k − q + i`. Use the page ID at that list position for both cache tensors. Duplicate page IDs preserve multiplicity and list position determines causality.

The scaled score is `sm_scale × (〈q_nope, CKV[j]〉 + 〈q_pe, KPE[j]〉)`, where the brackets contract the respective features for one head. Output is the softmax-weighted sum of the visible CKV vectors. LSE is the natural log of the sum of their exponentiated scores divided by `ln(2)`. A request with zero KV length writes the zero output and negative-infinity LSE. For a nonempty KV interval with an entirely masked row the frozen definition's softmax yields NaN output and negative-infinity LSE. The board judge rejects NaNs and the frozen workloads must meet its finite-output requirement. Zero query length has no destination rows.

## 2. Decision DAG + phase order

**M0 → M1 → M2.** M0 fixes the hybrid architecture from the existing workspace kernel, beginning with split producer-to-merge dataflow. First verify D0.1, then mount D0.2–D0.3, then D0.4 ⊗ D0.5. The split producer and merge must agree on the ABI from the first launch. The wide CKV reuse and accumulator orientation earn their benefit when the guarded gather pipeline mounts in D0.5. D0.6 establishes the tiny single-launch route within the same dispatch. M0 self-checks are route-local compile and contract probes. Run a whole-machine smoke at real shapes after mounting each new launch-sensitive mechanism and before the M0 finish row.

M1 prices staging and one-tile issue overhead within the existing dispatch. M2 prices the split work/merge balance. Finish each phase at its own gate. Group exhaustion with a missed line goes to meta diagnosis under §6.

## 3. Decision details

### M0 — Freeze the source-backed hybrid architecture

#### D0.1 Split dataflow and numeric ABI

- **Action** — Wire split producer to merge end to end using normalized FP32 partial vectors and base-two FP32 LSE. Use one fused launch on the other routes.
- **Purpose** — Expose independent tile ranges for long prefixes with few queries and combine them stably without a second score pass.
- **Trigger condition** — Establish on entry to M0. Dispatch to split by the rule in the Worked Example.
- **Cost** — One extra launch and `4·Q·H·S·(Dc+1)` bytes of scratch [ESTIMATE: one FP32 element per feature and one statistic per split]. The producer partitions the **live causal tile count** into ceil-divided contiguous ranges. Empty ranges overwrite scratch with neutral values.
- **Depends on** — root.
- [VERIFY: correctness] Test the producer scratch and the final outputs with split-empty and split-nonempty partitions. Use `warmstart.py` lines 97–105, 133–161 and 181–197 as source transcription.

| Producer / intermediate | Location and layout | Allocation and initialization | Consumer and traffic | Dependency |
|---|---|---|---|---|
| Tiled split / partial mean | GPU FP32 [Q·H,S,Dc], feature contiguous | `run` allocates empty. Producer overwrites every live row and partition, zero vector for an empty part. No zeroing launch. | Merge uses plain global loads after producer plain stores. | Producer then merge on the same current stream. |
| Tiled split / partition LSE | GPU FP32 [Q·H,S], split contiguous | `run` allocates empty. Producer overwrites every live row and partition, negative infinity for an empty part. No zeroing launch. | Merge uses plain global loads after producer plain stores. | Same ordered launch pair and scratch lifetime through merge. |

Fix the merge domain now. For each row take the maximum partition LSE, use base-two differences for the weights, renormalize the partial means by the sum of those weights, and add the base-two log of that sum back to the maximum. Mask an all-empty maximum before subtraction. The external LSE and the split statistics use base two. Raw numerator/max/sum triples and natural-log scratch would change both sides of the ABI and are rejected. Fold the live host scalar with `log2(e)` once per call. An operator-wide gathered-cache tensor or persistent metadata cache is rejected because the source gathers in place from live inputs and the symmetric window grants no prepared tensor.

#### D0.2 Request ownership, routing and launch geometry

- **Action** — Map flattened query/head rows to request-local query tiles. Dispatch on host-visible extents and resolve all request bounds from device indptr.
- **Purpose** — Fill query/head tiles while preserving request boundaries and avoiding a preprocessing launch or device-to-host metadata read.
- **Trigger condition** — Every nonempty call, using the ordered source branches in the Worked Example.
- **Cost** — One masked power-of-two request scan per tiled CTA in a multi-request batch. A single request uses its live start and end directly. The medium and wide routes may launch tail CTAs without owners.
- **Depends on** — ⇐ D0.1.
- [VERIFY: correctness] Probe request-edge coverage and compile the dispatch signatures with their actual `num_warps`. Tile prefix sums are over the ceiling of each request's token count divided by tokens per CTA. Map each tile to its owner before touching pages, and mask padded query rows and tail CTAs. Source: `warmstart.py` lines 14–43 and 164–209. The Worked Example records the concrete block and grid choices.

#### D0.3 Live page supply

- **Action** — Load a masked vector of current logical page IDs, then gather feature-contiguous CKV and KPE rows from the same IDs. Derive the load limit from the last valid query in the tile and the score mask from each row's own causal limit.
- **Purpose** — Give all heads in a tile the same physical rows and stream only its visible prefix.
- **Trigger condition** — Every direct or tiled KV feed, including the split producer.
- **Cost** — One INT32 page ID and one CKV/KPE row payload per live position per tile visit [ESTIMATE: one shared pair of gathered rows per offset]. The gather still has an index-to-address dependency.
- **Depends on** — ⇐ D0.1 ⇐ D0.2.
- [VERIFY: correctness] [GATHER: serial] This is a vector of indices followed by dependent vectorized loads. The oracle supplies no independent index-prefetch queue ahead of an empty-buffer wait. In staged wide lowering the **next tile's gather chain** can run under the current value dot. In the direct and single-stage schedules vector lanes issue the batch in parallel, with the dependency on the current tile's critical path. Probe repeated and shuffled IDs and mutate IDs at unchanged addresses. Source: `warmstart.py` lines 55–66 and 97–111, deployed `kernel.py` lines 54–67 and 141–151. Use a validity mask on both index and row loads. Keep feature alignment and `other=0` on invalid lanes. No cache modifier is pinned by the source.

#### D0.4 Score, softmax and value-dot layout ⊗ D0.5

- **Action** — Keep the queries stationary across KV trips. Fuse FP32 online softmax and reuse each CKV operand for both score and value contractions. Keep one loop-carried FP32 numerator, feature-major on the wide route and row-major on the other tiled routes.
- **Purpose** — Reuse gathered rows, avoid materializing scores or probabilities in global memory, and give the wide value dot a transposed CKV view without a standalone transpose.
- **Trigger condition** — All tiled routes. The wide benefit is realized when D0.5 protects the shared CKV tile's lifetime across both dots and subsequent supply.
- **Cost** — BF16 dot operands, FP32 score and numerator accumulators, FP32 row maximum and mass, then one BF16 probability tile per trip. The conversion ends the FP32 probability tile's live range. Use the Worked Example for the logical payload and compiled shared footprint.
- **Depends on** — ⇐ D0.2 ⇐ D0.3 ⊗ D0.5.
- [VERIFY: correctness] Test both outputs across multiple trips and at the causal diagonal. Carry the old mass and numerator rescaled by the change in maximum. Keep the wide score's positional dot as the initializer of the latent score dot. For the narrow forms sum the two FP32 scores. Apply scale and causal mask before updating row statistics. Retain FP32 throughout the scalar route. The external stores and the split ABI are the only visible reductions. Source: `warmstart.py` lines 89–139.
- `tl.dot` defaults already implement the BF16/FP32 pairing in the oracle. The deployed form spells it out. [EXPR: A=tl.dot(..., out_dtype=tl.float32) with BF16 operands | B=tl.dot with a FP32 accumulator and the default out_dtype | C=->] Record types on the actual compiled dot chain. `input_precision` controls FP32 operand products and is outside this BF16 decision.

| MMA-produced value / consumer | Actual producer orientation and operand needed | Verdict, access atoms and falsification |
|---|---|---|
| Narrow score → mask/normalize/cast → value dot | Score owns query/head × key. The BF16 payload has the same axes and supplies A in query/head × key order. | [SOURCE: smem] Stock lowering exchanges through the BF16 probability tile. The score MMA output ownership does not survive as an alias of the A dot-operand layout through the row reduction and cast in the compiled path. Matrix store then matrix load. Falsified by a recompile demonstrating a pure per-thread layout view into the consumer fragment with numerical parity and a viable register budget. |
| Wide score → mask/normalize/cast → value dot | Score owns query/head × key. The value dot wants CKV as A in feature × key order and BF16 probabilities as B in key × query/head order. | [SOURCE: smem] Triton stores the converted probability tile to its shared layout through a matrix-store lowering. The value dot reads its transposed B view through a shared MMA descriptor. A stock trace with a different operand path falsifies this source correspondence. |
| Wide positional score → latent score dot | Query/head × key in both phases. | The positional score is the **accumulator** input, outside the A/B consumption set above. The compiler trace shows one shared logical FP32 score accumulator for the two dots, with no independent BF16 exchange. |

The exchange atoms are compiler readings from the exact deployed control under stock Triton, using representative compiled short, medium and wide calls with their real tensor types. Their source expressions are the BF16 conversion and value `tl.dot` in `warmstart.py` lines 124–129 and deployed `kernel.py` lines 164–173. The compiler owns the layout and selected instruction grouping. Hand-allocated data exchange is limited to the probability paths in the ledger. The following source-backed feed inventory accounts for the other **compiler-owned** shared allocations. They stage input operands and do not create extra MMA-result exchange faces.

| Feed and ownership | Write side → read side | Lifetime / evidence |
|---|---|---|
| Query and positional query | Global vector loads, matrix/vector shared stores → narrow matrix loads or wide direct shared MMA descriptor | CTA-live, one source load for each tiled input, `warmstart.py` lines 89–90. Compiler admission and aggregate footprint in Worked Example. |
| CKV / KPE | Staged routes lower eligible gathers to vector `cp.async` → narrow matrix loads or wide direct shared MMA descriptor. Single-stage lowering may use vector/global load and compiler stores; some narrow KPE uses direct operand conversion. | One logical pair per trip; CKV covers both contractions on the wide path. `warmstart.py` lines 109–116, 124–129. Compiler trace of the starting wide shape shows two CKV slots and one KPE slot. |
| Probability | Matrix stores → narrow matrix loads or wide shared B descriptor | One tile per CTA, overwritten after its previous consume completes. Endorsed by the two rows above. |

#### D0.5 Guard and schedule the source pipeline ⊗ D0.4

- **Action** — Use the tile loop with a single wide numerator and guard the wide score chain by the live trip predicate. Let Triton schedule masked gather supply around the current consumer and retain the previous-PV dependency for numerator reuse.
- **Purpose** — Keep the compiler's wide pipeline launchable under stock Triton while leaving a cover window for new page supply.
- **Trigger condition** — Tiled routes. The wide guard is required for the deployed two-stage starting form. The table supplies the stage starting values, tunable and measured round by round in M1.
- **Cost** — Source guard and compiler-managed waits. The wide two-stage lowering has two CKV slots, one KPE slot, and a single probability tile. The eight-warps-wide schedule is restricted to one CTA per SM by shared memory at the starting configuration [ESTIMATE: twice its measured allocation exceeds the SM limit]. The loop carries a single logical numerator.
- **Depends on** — ⇐ D0.3 ⇐ D0.4 ⊗ D0.4.
- [VERIFY: correctness] [SYNC: none] [PHASE: none] The source uses a single CTA program with compiler-managed copy and dot dependencies, no separately specialized producer role or independently phased consumer groups. Check the following data dependencies with a compiler trace, and launch both the minimum and multi-trip wide cases on B200. `warmstart.py` lines 106–130 give source order. Deployed `kernel.py` lines 141–174 add the live-trip guard. The guarded build and smoke are documented in `reference-review.md` and job 1796487585 [MEASURED].
- [EXPR: A=tl.range(..., disallow_acc_multi_buffer=True) and launch num_stages=2 on wide | B=tl.range with a guarded live-trip body and num_stages=1 for the D1.1 comparison | C=->] Print the actual launch stage setting and inspect the compiled accumulator multiplicity and waits. Explicit wait immediates are compiler-managed in this Triton form.

| Segment | Source-backed ordering and live-set constraint |
|---|---|
| Prologue and score | The wide stock starting trace peels one live trip [compiler observation]. The gather wait covers that first tile's own CKV/KPE copy. Later warm iterations consume the tile supplied across the previous PV, with the copy wait on that incoming tile. Positional MMA and its dependent latent MMA both use the current tile. The score ready wait precedes the current tile's scalar normalization. Query sources, row state, resident numerator, incoming CKV/KPE and one wide FP32 score tile coexist. Medium has one compiler slot per feed at the source stage setting and consumes the matching tile. Stage-one paths supply and consume the current tile directly. |
| Softmax → pack → PV | Current max, carry, probabilities and incoming row state are live. Cast ends the upstream FP32 probability lifetime. Wide waits for previous-trip PV before overwriting its probability landing or reading/rescaling the single numerator. Issue this trip's value dot against the same CKV tile read by its score dot. Next tile's index/address/copy segment can run with this trip's value dot in flight. Row sums are part of the CTA's per-trip recurrence and there is no cross-group rendezvous. |
| Drain and yield | Wait for the last issued PV before normalization/store and drain outstanding copies at loop exit. Keep the non-accumulator logical temporary budget to one score/probability tile evolving through the scalar segment plus per-row and per-key temporaries (Worked Example). If pressure exceeds the budget, first shorten address lifetimes, then eliminate duplicate FP32 softmax views, then inspect spill and report a falsified budget to meta if it persists. Retain the source orientation and the guard during that diagnosis. |

#### D0.6 Direct tiny route

- **Action** — Use a single FP32 reduction program per query/head for the tiny KV band.
- **Purpose** — Cover the shortest calls in one launch with no tensor-dot padding across heads.
- **Trigger condition** — The first nonempty dispatch branch in the Worked Example.
- **Cost** — CKV/KPE are reread across heads and there is no tensor-core score or value dot. Limit the duplication to the source's tiny band.
- **Depends on** — ⇐ D0.2 ⇐ D0.3.
- [VERIFY: correctness] [GATHER: serial] Current-tile index vector precedes its dependent row loads. Parallelize the feature reads and reductions across CTA lanes. Source: `warmstart.py` lines 46–72 and 176–180. Validate tiny empty and partially visible prefixes and finite nonempty results against the frozen definition.

### M0 Gate

- [ ] Admission. Whole-machine B200 smoke certificate for the actual direct, split + merge, short, medium and wide variants used by the group. Each real-shape launch completes. Clear the placeholder ledger before submission.
- [ ] Correctness and continuity [VERIFY: correctness] D0.1–D0.6. Pass the frozen judge on both destinations across the group. The producer writes every split cell consumed by merge. With the same scratch layout and live metadata, changing a visible CKV row must change the end-to-end value against the golden output, and changing a visible score must change its LSE. Poison the probe scratch with distinct values before launch to expose incomplete writes. Bit-identical failed diffs route back to the ABI.
- [ ] Architecture conformance [VERIFY: correctness] D0.1/D0.2/D0.6. In a launch-trace and numerical probe, `kernel_count` is one on each unsplit nonempty route and two on split, with `block_size` and `grid_size` from the Worked Example [ESTIMATE: source dispatch and launch arithmetic; ARCH_REF has no launch signature]. Confirm no cross-request writes and match the probe's launch trace to the callable that produced the validated outputs. A count or shape mismatch falsifies the delivered dispatch.
- [ ] Mechanism-verification line [VERIFY: correctness] D0.3/D0.4/D0.5. Probe PASS for a changed page vector on the same allocation and the guarded multi-trip wide recurrence. Use compiled IR on that probe's actual launch to confirm three logical BF16-to-FP32 tensor dots per live wide trip, one loop-carried FP32 numerator, a single probability exchange tile, and tile-addressed wide supply/consumer dependencies from D0.5 [ESTIMATE: three contractions from the source and the Worked Example resource account]. Verify positive work through the tensor path as the substitute for unavailable `tensor_pct`. The live-page mutation and compiled dependency check stand in for the unavailable `stall_long_sb` signature. No NCU threshold applies. An extra global exchange, scalarized dot or a wrong tile wait falsifies this mechanism.
- [ ] Resource conformance [VERIFY: correctness] D0.4/D0.5. Read the compiled launch metadata in the smoke job. Preserve the wide starting inventory in the Worked Example and test shared allocation against the hardware cap, with observed registers bounded by the device limit [ESTIMATE: hardware specification]. Report spill count where the compiler exposes it; the guarded stock baseline already spills in a measured synthetic probe, so spill presence is a tuning input. For a different shared footprint, reconcile each delta against the feed/exchange inventory before acceptance. Freeze topology at M0 acceptance. Later drift due to a planned stage value is governed by its own A/B.

### M1 — Price stage depth and one-tile issue cost

Keep the same live operands, numerics, and launch families. Price the two levers independently.

#### D1.1 Gather staging depth

- **Action** — Compare one vs two compiler stages on medium and wide, separately, using the same tile, warp count, precision, guard, output orientation and scratch contract.
- **Purpose** — Trade latency overlap against shared storage and spill pressure. Use the wide guarded schedule as the live control and directly price the one-stage alternative.
- **Trigger condition** — M0 passes and a route has multiple live trips. Begin with the wide route, where exact B200 job 1796487585 recorded spills [MEASURED]. Compare on the Worked Example workloads.
- **Cost** — One supply unit remains one consumer KV tile. Changing the stage setting may reduce overlap and change compiler storage. One-stage wide compiler observations and the two-stage resource bill are in the Worked Example. Reject a compiler failure or incomplete CUPTI coverage before pricing.
- **Depends on** — ⇐ D0.4 ⇐ D0.5.
- [EXPR: A=launch num_stages=1 or num_stages=2 | B=tl.range(..., num_stages=1) or tl.range(..., num_stages=2) with the same tile loop | C=->] Log the actual setting on the timed specialization and compare emitted shared bytes, stage slots and wait dependencies. Test one lever at a time. If the same topology cannot lower the reference setting, retain a working legal setting and route the coupling case to meta as in §6.

#### D1.2 One-trip short specialization

- **Action** — Compare the short route's existing dynamic tile loop with a guarded one-trip form using the same short tile when its entire page list fits in that tile.
- **Purpose** — Remove loop backedge and setup cost where one tile covers the call, while retaining device-side live metadata and the same one-launch budget.
- **Trigger condition** — On the existing short route with total page entries no greater than its chosen key tile. Leave larger page lists on the proven loop. The zero-visible case still requires the empty epilogue.
- **Cost** — One additional compile-time form. It is admissible only when the paired short-route device time improves, both outputs pass, and timed coverage holds across the group.
- **Depends on** — ⇐ D0.2 ⇐ D0.3 ⇐ D0.4.
- [EXPR: A=tl.range with an existing constexpr key tile and a constexpr one-trip specialization | B=tl.static_range(0, 1) under the live-trip guard | C=->] Read the compiled short-path control flow for zero taken loop backedges [ESTIMATE: the host extent bounds every live short request to one tile]. Print the selected variant and verify that the alternate path remains available for larger page lists. This prices the short path proposed in `reference-review.md`; it carries no claimed GPU gain.

### M1 Gate

- [ ] Correctness and valid device timing on every frozen workload. Keep each independent winning lever through paired B200 measurements with the unchanged card and cold-L2 timing.
- [ ] Mechanism-verification line [VERIFY: correctness] For a retained D1.1 change the actual compiled stage setting must differ and its resource report must show fewer staged bytes or a different live supply-slot/wait count in the direction the changed stage implies. For D1.2, a retained one-trip form must compile without a taken tile-loop backedge and its masked outputs must pass [ESTIMATE: D1.1 tile payload and D1.2 extent account]. A mechanism loss retains that lever's proven control when the paired A/B confirms the loss. Record candidate reports and timings even when the starting candidate wins.
- [ ] Performance ladder. Group device time ≤ 0.04801959875986138 ms [ESTIMATE: geometric midpoint of ARCH_REF's 1.9569179874062397 ms device measurement and configured stop target]. This relaxed line catches a broad performance loss and admits control-class times while the last route lever is priced. The KEEP watermark and correctness still apply.

### M2 — Balance split waves and merge work

#### D2.1 Partition fan-out

- **Action** — Compare the source split count with smaller powers of two, preserving one split producer and one merge on the same grid axes and using the same normalized scratch ABI.
- **Purpose** — Reduce empty and underfilled partitions and their scratch and merge traffic without starving the producer on the long-prefix regime.
- **Trigger condition** — The existing split branch and its B200 timings indicate underutilization or expensive merge. Work through the Worked Example's split candidates and probe a mixed request length with empty parts.
- **Cost** — Scratch, producer grid size and merge work scale linearly in split count. Halving fan-out halves the materialized partial bytes, while each nonempty partition may take twice as many tile trips [ESTIMATE: D0.1 allocation and ceil-divided split sizes]. Retain the best legal device-window result by paired comparison of the full callable and card score, including merge.
- **Depends on** — ⇐ D0.1 ⇐ D0.2 ⇐ D0.3 ⇐ D1.1 ⇐ D1.2.
- [EXPR: A=launch grid (Q,S) and constexpr PARTS | B=power-of-two active split mask with the same split-major ABI within each row | C=->] Print effective `PARTS`, the two launch grids and the actual scratch sizes in a GPU contract probe. Use the exact sized allocations for timing.

### M2 Gate

- [ ] Both outputs pass and all frozen workloads have valid device samples.
- [ ] Mechanism-verification line [VERIFY: correctness] D2.1. Probe the timed split specialization against the unchanged work partition and merge contract. Its measured scratch allocation and producer launch extent must equal the declared split count's analytical bill, and reducing that count by a factor must cut the materialized scratch by the same factor [ESTIMATE: D0.1 ABI]. Validate an empty part and a perturbed live part. If the control wins, retain it with candidate evidence and confirm the same predicates at the retained count.
- [ ] Final performance line. Group device time ≤ 0.0011783232 ms, the explicit configured threshold [ESTIMATE: ARCH_REF device time divided by the effective configured ratio in §0, using the exact task override]. Close all deferred items with final evidence. A miss with exhausted levers goes to meta with route-level attribution and the complete score and timing record.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No trajectory of this run has been harvested for v1. Historical toolchain observations are cited in the relevant decisions. | — | — |

## 5. Global correctness / performance gate

- Score both outputs with the frozen SOL judge and unchanged DPS entry across the whole group. Card defaults are `max_atol=0.01`, `max_rtol=0.01`, matched ratio ≥0.99 per tensor per round with bound `atol + rtol·|reference|`, and the card allows matched negative infinity [source: `eval/leaderboard.py` and workload tolerance overrides]. The harness rejects unmatched infinities, NaNs and degenerate zero output against nonzero reference.
- Record finite CUPTI samples and full pass/timed counts. Diagnose per workload and compare mean board score using `S = 1/(1 + (T_k − T_SOL)/(T_b − T_SOL))` [frozen card rule]. Use the device geomean for the driver. The official board judges rank. The historical leader provides the ranking comparison; REF_BASELINE provides the local product comparison.

| Symptom | Diagnosis order and owner |
|---|---|
| Missing activity or launch crash | Recheck the last mounted launch path and whole-machine smoke. Treat the wide `ttng.wait_barrier` compile failure separately from runtime failures. Check the live-trip guard in D0.5 first. |
| Good LSE with wrong output, or constant failed diff | For tiled outputs verify probability orientation, carry axis and CKV reuse. For split outputs check scratch addressing, overwrite coverage, stream order and merge weights in D0.1. |
| Wide lag, high resource use | Read compiler metadata and stage-lowering differences first, then trace duplicate live fragments in D0.4/D0.5. Price stage depth in D1.1. |
| Barrier share high if separately profiled | Check whether the wait refers to the incoming gather, current score or previous PV, and whether next supply issues while that PV is live. Barrier share is advisory. |
| Long scoreboard dominant if separately profiled | Check live page-vector feed, contiguous feature reads and next-gather placement in D0.3/D0.5. If shared-memory traffic is high with conflicts, inspect layout conversion and compiler swizzle. If traffic is high with clean banks, check for scalarized copies, duplicate landing or an extra staging tile. |
| Split overhead | Compare active split count, empty partitions and the merge scratch bill in D2.1. |

## 6. Rules

- Use the run's own `kernel.py` as the B200-validated control and reference for edits. Read the declared oracle material and `prior/` for mechanism comparison when available to the role. `prior/SOURCES.json` and the prior manifest report unknown licensing for the archived warmstart. Use its ideas and measured results; copying its source into a submission requires affirmative license permission. The teacher-only inputs remain in their designated read set. Public material is for design context. Code seen online must stay out of the milestone, probes and KB. Use only `hw_kb/triton/sm100/` for interface guidance and certify new KB mechanisms on GPU under its probe rules. Keep protected harness/eval paths unchanged. Reject unauthorized code reuse and benchmark manipulation.
- Submit one Python file with the positional DPS entry, using the task manifest's allowed dependencies. FlashInfer, FlashAttention, FlashMLA and DeepGEMM imports are prohibited. Respect the no-background-work, no hidden stream, no lazy outputs, live-input and timed-window rules. The board judges every call.
- Delivery granularity is free. Sub-decisions have no acceptance gates. During the build phase record NEUTRAL with compile/probe self-checks. After green, measure each commit once and mark its provenance. Revert clear regressions beyond the roughly 1% noise convention [template A.6]. Record bundles using joined decision IDs and list the shared resources and knobs. An unchanged failed composite requires changed evidence to retry, while member attribution requires smaller bundles or single-decision readings. For split delivery of a companion group start the change field with `part k of n`, with n ≤ 4 [driver ledger rule]. Settle its performance at the completed group. Submit each milestone gate alone, or have an eligible after-green measured delivery emit a separate gate row using the driver's `[CLOSES: M<k>-gate]` mechanism.
- Mount new launch-sensitive mechanisms individually with smoke coverage. If the same bundle FAILs twice, unbundle, isolate the last launch-sensitive mechanism with a temporary conservative lowering if needed, and restore the real form before M0 closure. Record `[PLACEHOLDER: D<x>.<y> → <real form>]` and then `[RESTORED: D<x>.<y>]`. M0's signature and topology freeze at acceptance. If a lever sweep loses at the reference setting and the phase still misses, ask meta for a same-job joint verdict on the coupled change before reconsidering M0.
- Mark measurements with job/source and estimates with derivation. A clean PASS takes one evidence line. N/A removes a structurally inapplicable line discovered at runtime. DEFERRED requires same-envelope reachability, measured local non-response with attribution, and a named receiving gate with a falsification test. Each hop must reprove all three. The terminal gate resolves all open lines. Correctness and structural completion are binary. A timing PASS with a mechanism miss calls for re-attribution before closure.
- INFEASIBLE requires metric-by-metric comparison and a reachability counter-proof. Submit to meta for `cause_class: INFEASIBLE` only with reachability BLOCKED and `floor_opt > target × 1.20` [driver rule]. If reachability is OPEN, the driver continues. The phase order ends at M2. An exhausted decision graph below target is a milestone diagnosis input.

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

### Card and actual call sites

The frozen `eval/leaderboard/problem.json` group lists wl0–wl37, with H=16, Dc=512, Dp=64, page size=1 and P=989,669 on each card workload. The varying device requests are Q=1–16,384, R=1–56, I=5–17,759 and each workload's runtime indptr/page list [card shape facts]. Use the full card table and actual indptr values. Representative cases follow.

| Case | Q / R / I (frozen card) | Starting route |
|---|---|---|
| wl1 | 1 / 1 / 34 | Short, 64-key band |
| wl9 | 3 / 1 / 5 | Direct, 8-key band |
| wl0 | 33 / 1 / 34 | Short, 64-key band |
| wl21 | 199 / 1 / 203 | Medium |
| wl4, wl5 | 376 / 1 / 381 and 287 / 1 / 288 | Medium |
| wl7 | 1187 / 3 / 1205 | Wide |
| wl16 | 22 / 22 / 17759 | Split plus merge |
| wl25, wl37 | 16384 / 1 / 16387 and 10870 / 2 / 10875 | Wide |

Use the first matching branch. These are **read values**, from the oracle dispatch table and call sites (`warmstart.py` lines 14–26 and 164–209), confirmed by the deployed manifest and `kernel.py` lines 15–27 and 211–274. Stage column is a starting value, tunable and measured round by round in M1 where a dynamic tile pipeline exists. A warp is 32 threads [hardware spec].

| Route / predicate | Query/head rows × keys | Warps / starting stages | Grid |
|---|---|---|---|
| Empty / Q=0 | — | — | No launch |
| Direct / I≤16 | 1 × max(4,next_pow2(I)), bands 4, 8, 16 | 4 / 1 | (Q,16) |
| Split / Q≤128 and I>256 | 16 × 32 | 4 / 1 | (Q,S), token axis then partition |
| Split merge | 1 head-row × S splits | 4 / 1 | (Q,16) |
| Short / Q≤128 | 16 × clamp(next_pow2(I),32,128) | 4 / 1 at 32 keys, 8 / 1 at 64 and 128 | (Q,) |
| Medium / Q<512 | 32 × 32 | 4 / 2 | (ceil(Q/2)+R−1,) |
| Wide / remaining | 64 × 64 | 8 / 2 | (ceil(Q/4)+R−1,) |

Split starts at `S=min(32,next_pow2(max(2,ceil(4·target_sms/Q))))`, using actual device SM count with the source's optional bounded `FK_TARGET_SMS` override. Use the default machine setting for the control. On wl16 the starting count is 32 and the producer grid is (22,32), with D2.1 candidates 16, 8, 4, 2 in descending order [ESTIMATE: powers of two under the source cap]. Starting scratch is `22·16·32·513·4 = 23,113,728` bytes [ESTIMATE: producer/merge ABI]. Price the full pair in the device window. For D1.1 prioritize wl7, wl25 and wl37 on wide and wl4, wl5 and wl21 on medium. For D1.2 screen wl0, wl1, wl17 and wl23, then check the entire card with the unchanged harness.

### Resource and traffic account

- The source exposes BF16 `tl.dot` with FP32 accumulation and preserves row-major narrow and feature-major wide accumulator orientation. In stock Triton 3.5.0 spot compiles of the exact deployed control, short and medium lower to BF16 `mma.sync` with 16×8×16 atoms. The wide trace uses the compiler's SM100 BF16 fifth-generation tensor dot, with logical score tile 64×64 and logical PV tile 512×64. These are compiler observations, with physical instruction shapes chosen by the compiler. Verify on the target specialization before claiming a specific physical atom.
- Wide live Q/KPE-query payload is `64·(512+64)·2 = 73,728` B, one CKV/KPE beat is `64·(512+64)·2 = 73,728` B. Two CKV slots, one KPE slot, the query pair and one BF16 probability exchange account for 221,184 B before compiler padding and synchronization [ESTIMATE: `2·64·512·2 + 64·64·2 + 73,728 + 64·64·2`]. Exact control stock Triton compile reports 221,712 shared bytes. Job 1796487585 records that allocation and 70 reported spills for the synthetic guarded wide launch [MEASURED]. Stock one-stage same-width compile reports 147,712 bytes [compiler observation; `reference-review.md` and local replay]. A wide block is 256 threads [ESTIMATE: 8 warps × 32], with a single logical 32,768-word FP32 numerator and a 4,096-word score. These are logical payloads, not register allocations. At the scalar peak, budget the softmax transient at one FP32 score/probability tile plus six row vectors and two key vectors, or 4,608 words [ESTIMATE: 64×64+6×64+2×64, excluding queries, streaming operands and the persistent numerator]. BF16 packing retires the FP32 tile and carries one 8,192 B BF16 tile across the PV handoff. Compiler scratch and transient fragments are additional. The narrow flow has separate positional and latent score fragments where both are live, with at most two logical M×N FP32 score tiles before projection. Read the actual compiler report when pricing pressure.
- Stock deployed control compile footprints for representative calls are 83,968 / 149,504 / 215,040 B for short keys 32 / 64 / 128 respectively, 75,776 B for the medium example, 83,968 B for the split producer at wl16 and zero for its merge [compiler observations, exact-control SM100 replay]. Historical oracle job 1796479994 measured 149,504 dynamic shared bytes on wl0 [MEASURED]. Use those source/control readings to explain probe differences. They are not board ARCH_REF resource signatures.
- Intrinsic residency check [ESTIMATE]. Each visible query/key/head pair costs `2·(512+64+512)=2176` FLOPs. Compulsory bytes are `34,880·Q + 1152·unique_pages + 4·(I+2·(R+1))`, counting Q, output, LSE, one fetch per unique page and metadata. Nominal ridge is about 281 FLOP/B from the §0 peaks. Frozen card metadata gives about 16 FLOP/B on wl1, 29 on wl16 and 7,918 on wl25. The largest referenced payload is below 20.5 MB (`17,759·1152`), even though the allocated cache is about 1.14 GB. Only referenced rows participate. Query/outputs stream while the repeatedly read KV footprint fits in the B200 L2 envelope. CTA-level traffic without reuse can still be large, for example about 38.7 GB on wl25 from 4096 wide CTA prefixes averaging about 8197 rows. The referenced KV occupies less than even the roughly 63 MB half-GPU L2 scale [ESTIMATE: half of the documented dual-die Blackwell GPU L2 total]. The available archives show no residency signature that would make inter-CTA rasterization load-bearing in M0. Retain the source grid and keep traffic attribution advisory. [Blackwell cache specification summary](https://wilwan01.github.io/ai/nvidia-en.html)
