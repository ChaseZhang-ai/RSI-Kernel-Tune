# rsi-fb-018 milestone

## 0. Problem statement and target

- Operator — paged multi-head latent attention for one decode query per sequence. The card supplies the fixed workload group and the destination-passing `run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale, output, lse)` interface. The workload manifest is in Worked Example.
- Correctness reference — the FP32 eager definition in `eval/leaderboard/problem.json`, judged by `eval/bench.py`. The performance denominator is the board's B200 `T_b` in `arch_baseline.json`. `window.toml` defines the call boundary and `eval/ncu_run.py` provides workload-scoped launch evidence.
- Architecture evidence — this run's D0.1 checkpoint `fe626b87a98d` is the local architecture reference. Job 1795812865 passed the whole card [MEASURED]. The B200 timing archive contains no launch census or counters. The scoped GB300 profile and SM100 compile readings in Worked Example establish topology and resource bounds. Official B200 evaluation determines SOL and full timed coverage.
- Hardware — B200 SM100/SM100a is the target. GB300 SM103 is the local development device. Apply the B200 limits in `prior/HARDWARE.md`, including the memory budget and `FK_TARGET_SMS` clamp, to all configurations. Use the clamp for SM-derived scheduling and scratch heuristics. The CSR-owned work grids can span multiple waves.
- Target — match the configured board SOL time scale on the full-group device window. Use the official B200 SOL score to compare with the campaign seed and public leader. Worked Example gives the baseline derivation and current scores.

target_window: device
target_ms: 0.0008546855

## 1. Problem contract (Math Spec)

| Tensors | Logical shape | Type and layout |
| --- | --- | --- |
| `q_nope`, `q_pe` | `[B,H,Dc]`, `[B,H,Dp]` | BF16, batch/head/feature |
| `ckv_cache`, `kpe_cache` | `[P,S,Dc]`, `[P,S,Dp]` | BF16, page/token/feature |
| `kv_indptr`, `kv_indices` | `[B+1]`, `[T]` | Int32, CSR boundaries and page IDs |
| `sm_scale` | Scalar | FP32 |
| `output`, `lse` | `[B,H,Dc]`, `[B,H]` | BF16 output and FP32 base-two log-sum-exp, written in place |

- The CSR interval `[indptr[b], indptr[b+1])` lists the eligible cache pages for sequence `b`. Use the listed order and IDs with their multiplicity. Let `c_i` and `k_i` be the compressed and positional vectors for a listed entry.
- For each batch row and head, `z_i = sm_scale · (dot(q_nope, c_i) + dot(q_pe, k_i))`. The output is `sum_i(exp(z_i) · c_i) / sum_i(exp(z_i))`. The reported `lse` is `ln(sum_i(exp(z_i))) / ln(2)`.
- An empty interval writes a zero output and negative infinity LSE. Keep the card's tensor layouts, scalar input and output destinations.

## 2. Decision DAG + phase order

- M0 delivers and certifies the full per-dispatch topology through **D0.1 → M0-gate**. All active routes must be represented at gate closure.
- M1 entry requires the closed M0 gate. Follow-on decisions derive from D0.1 and keep its signature, dispatch ownership, data flow and scratch ABI fixed.

## 3. Decision details

### D0.1 Per-dispatch decode topology

- Action — freeze dispatch ownership, producer-to-consumer paths, and precision at the parameters and measured footprints in Worked Example. [VERIFY: ncu-direct]
- Purpose — keep independent head work for the tiny route, reuse each gathered cache tile across heads for the tiled routes, and expose parallel KV work through a split producer when the route needs it.
- Trigger condition — select from batch size and total index count. Follow the ordered route table in Worked Example. Use each row's CSR interval to mask the tail and to bound the merge.
- Cost — the tiny route repeats the gather across head CTAs. Fused all-head decode pays for operand and weight exchange. Split decode adds a launch and global scratch traffic in exchange for distributing KV work. Worked Example quantifies the resource footprint.
- Depends on — none (root).

| Route | Ownership and inter-kernel data flow | Feed and control |
| --- | --- | --- |
| Tiny fused | Each CTA owns a query head and both destination slices. It performs FP32 reductions within the CTA. | [GATHER: serial] Index-address-payload dependency within the current tile. The CTA gathers the tile in parallel and independent head CTAs provide concurrent work. |
| Direct tiled | A CTA owns the entire row and shares the compressed and positional tile across its heads. Carry FP32 maximum, denominator and value accumulators across tiles. Write both destinations directly. | [GATHER: prefetched] Tiled gather with CTA-local asynchronous copy on the compiled loop. |
| Single-row split, one tile per CTA | Each producer CTA owns one slot containing all heads for its KV slice. The merge owns a row, head and contiguous output-column tile. | [GATHER: serial] The single producer tile loads its indices before the dependent cache rows. Concurrent split CTAs cover the dependency across slots. |
| Looped split | Each producer CTA owns a slot containing all heads for a contiguous KV chunk. The merge consumes the row's live slots. | [GATHER: prefetched] Tiled gather with CTA-local asynchronous copy on the compiled loop. |
| Merge | Each CTA combines the FP32 statistics and rescaled partial values for its coordinate. The first column tile owns the LSE store. | [GATHER: none] Scratch addresses are contiguous within the logical slot and output tiles. |

- [SYNC: none] [PHASE: none] Cooperating warps share CTA-local layout conversions, reductions and compiler-inserted waits. The producer and merge handoff is ordered by successive launches on the same stream.
- Loop issue order [MEASURED, job 1795814543 specialization disassembly and lowering] — the lowered direct and looped-split prologue fetches the current page IDs, then issues the two dependent cache payload copies and batches the next tile's page IDs before the current consumer wait. The consumer uses the current operand tile for both score products and then the value product. The loop waits for current operands and lookahead indices before consuming them. The next payload fills the reused cache faces after the current value product consumes them. The one-tile specialization cuts the loop and its lookahead. Record compiled issue order as report evidence.
- Segmented live set — supply holds stationary query operand faces plus current cache operands and any loop lookahead IDs. Score evaluation consumes the positional operand by the second score product and retains compressed values through the value product. The softmax segment replaces the FP32 score fragment with BF16 value-product weights while preserving the FP32 statistics. Release the score fragment at conversion and weight/cache fragments after the value product. Persistent value accumulators and statistics stay FP32 until the route's epilogue. Use one logical non-accumulator tile of cache operands at a time [ESTIMATE from the lowered buffer inventory]. Use the measured scratch and spill checks at M0.

| Intermediate consumer | CTA buffer owner, lifetime and access atoms |
| --- | --- |
| Content and positional score products | [SOURCE: smem] Query faces belong to the tiled CTA from prologue through the final score product. Shared vector stores feed matrix loads. The looping cache faces use cooperative async copies into shared memory and matrix loads out. The one-tile producer stages compressed values for reuse via shared vector stores and matrix loads. Its positional operand uses shorter-lived shared stores and loads for dot layout conversion. |
| Gather address calculation in looped tiled routes | [SOURCE: smem] CTA-private page-index faces serve the compressed and positional load layouts. Async copies populate each face and ordinary shared loads feed dependent addresses. Lookahead reuse starts after the current IDs are consumed. |
| Weighted value product | [SOURCE: smem] A CTA-owned BF16 weight face lives from softmax conversion to the value product. Matrix stores publish the weight face and matrix loads feed the value product, along with the retained compressed cache face. |
| Tiny and merge reductions | CTA-private compiler exchange scratch lives through each local reduction or layout conversion. Load/store atoms are listed in Worked Example. |
| Split epilogue and merge | Global scratch `partial[slot,head,feature]` carries the unnormalized numerator, FP32 for single-row dispatch and BF16 for multi-row dispatch. Contiguous FP32 maxima followed by denominators form `stats[slot,2H]`. A live slot has one producer. The merge reads only live slots and combines them against a common maximum before normalization. The buffers live through the ordered merge launch. |

- Split range ABI — for a split chunk size `C`, row `b` starts at slot `floor(indptr[b]/C)+b` and owns `ceil((indptr[b+1]-indptr[b])/C)` live slots. Allocate `B+floor(T/C)` slots. Mask unused slots, tails and the empty-row merge. The first and last row may each have a partial KV tile, and multiple rows may have equal CSR boundaries.
- Launch parameters and accounting — Worked Example records launch order, grid dimensions, thread count and per-kernel dynamic shared memory. Stage counts are starting settings. Resource metadata must satisfy the B200 budget, including static and dynamic shared memory, allocated registers, and simultaneous residency. Compile the SM100 specializations for export.

### M0-gate — Gate

- Whole-machine smoke prerequisite [VERIFY: correctness] — synchronized successful launches on representative inputs for every active dispatch specialization, including the producer and merge where present. Check each expected grid and stage order against Worked Example.
- Correctness and data-flow continuity [VERIFY: correctness] — both outputs pass the unchanged full-card judge. Check split ownership, valid-slot masks and the producer-to-merge handoff if consecutive failed attempts return identical tensor diffs. Use the integrity checks and edge semantics in §5.
- Mechanism-verification line [VERIFY: ncu-direct] — collect launch evidence with the card profiler and `FK_LB_WORKLOAD_SCOPE` set to each example, or with an equivalent launch probe. Use the whole card for the gate's correctness and timing. Match the exact per-call kernel groups, launch order, `grid_size` and `block_size` in the launch table. The tiled direct and split producer must show tensor-pipe activity on their nonempty examples. This distinguishes fused head work, fused all-head work and split partial production plus merge from an aggregate timing pass.
- Mechanism-verification line [VERIFY: ncu-direct] — compare `stall_long_sb` for each cache reader to its own scoped baseline in Worked Example, with a ceiling of the measured median × 1.25 [ESTIMATE, policy band]. Shared-memory footprint must match the starting specialization in the launch table. Check local-load and local-store spill sectors are zero on each sampled launch. A miss falsifies the applicable route until attributed to that route's feed, exchange or resource usage.
- Record the full-card CUPTI device geomean against the archived B200 `T_b`. Treat absolute performance as a reading at M0. The architecture and correctness lines control closure.
- Close M0 only after its mandatory lines pass or receive an applicable ruling under §5. Recheck the failing dispatch path when timing passes and its mechanism misses.

## 4. Known dead ends

- The earlier widened direct route spilled in the B200 compiler and the full-card official trial scored below the campaign seed. See the campaign evidence in Worked Example. A new trial of that mechanism needs different resource evidence.

## 5. Global correctness / performance gate

- Use the card's original input generation, fixed inputs, full workload group, per-output tolerance, integrity checks and timing window. Tolerances and the official score anchors are in Worked Example.
- Route health — a launch mismatch points to dispatch or ownership. High long-scoreboard stalls point to page-index issue order and dependent loads. Local-memory traffic points to register live ranges or tile pressure. Unexpected shared-memory growth points to staging duplication or lifetimes. Treat the measured SM100 compiler allocation as budget evidence.
- Gate rulings — **PASS** records one line with the measured reading and job. **N/A** removes a line only when runtime evidence proves structural inapplicability. **DEFERRED** requires measured reference reachability in the same resource envelope, measured local nonresponse with an explanation, and a named receiving milestone and lever with a falsification test. **INFEASIBLE** requires the metric-by-metric reference comparison in §6. Correctness and structural completion stay mandatory at their own gate. Reissue all three conditions at each permitted handoff. Resolve deferred lines at the last structural gate as PASS or INFEASIBLE.

## 6. Rules

- Deliver one or more decision steps in a commit with a build self-check. Commit each gate row on its own. A post-green delivery with `[CLOSES: M<k>-gate]` may reuse its KEEP reading in its own gate row.
- Measure each commit once, with the build-phase NEUTRAL exception. Label measurement provenance with [MEASURED] and derivations with [ESTIMATE]. Keep the performance watermark after green, within the runner's noise tolerance. A declared companion group's performance account is settled at the end of its bundle or at its milestone gate.
- For a bundle ledger, join all decision IDs with `+` and record shared tile, memory and synchronization budgets. Record one aggregate reading and one composite dead-end entry on REVERT. Retry a smaller bundle for attribution. Retrying the same bundle requires changed preconditions.
- Smoke-test each newly mounted high-risk mechanism individually before gate submission. If the same whole-machine bundle fails twice, unbundle it and use a simpler form for the failing mechanism until correctness is green, then remeasure its restoration under a declared step package if the gain is coupled.
- Read the card, run artifacts, checked-in implementation, permitted `prior/` material and certified Triton SM100 KB. Reuse prior code only with a permitting license. Keep sealed or held-out reference implementations out of the student workspace. Internet sources may inform original mechanisms, with GPU certification under the KB rules. Copied online code, oracle implementation bodies and harness-integrity changes invalidate delivery.
- INFEASIBLE requires measured metric-by-metric reference comparison and a reachability counterproof. The meta diagnosis is the stop channel, with `reachability` BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].
- Preserve the verified D0.1 topology after M0. Tune within it through an explicit follow-on decision and use full-card official B200 results to rank correct submissions.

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

### Workload and target anchors

- [MEASURED, card manifest] The official group has 47 workloads, `H=16`, `Dc=512`, `Dp=64`, `S=1` and `P=989669`. CSR has `B+1` boundaries and exactly `T` listed pages. The fixed workload ranges below are in card order.

| Workload range | B | T in workload order |
| --- | ---: | --- |
| wl0–wl14 | 1 | 8, 108, 208, 308, 408, 508, 608, 708, 808, 2708, 1908, 1008, 2408, 1108, 1208 |
| wl15–wl30 | 16 | 2757, 1857, 3557, 4357, 7257, 8057, 5057, 9657, 5857, 10857, 6657, 12857, 457, 14857, 17257, 8857 |
| wl31–wl46 | 64 | 27545, 30745, 33945, 37145, 40345, 44845, 48045, 51245, 54445, 57645, 75145, 9945, 62345, 16345, 22745, 68745 |

- [MEASURED, `arch_baseline.json` and card] B200 full-group `T_b` geomean is 0.39674568938812643 ms in the CUPTI kernel-span device window. The card's `T_SOL` geomean is 0.0008546854779116817 ms. The registered run target in `task/task.toml` is 0.0008546855 ms, rounded from the same device-window scale [ESTIMATE, configured equivalence ratio approximately 464.20× vs `T_b`].
- [MEASURED, `prior/B200_CAMPAIGN.json`] Official full-card seed submission 106586 scored 0.941304 SOL. The public leader scored 0.994987. The latest recorded trial, submission 107550, timed all 47 workloads and scored 0.940219. That trial widened wl1 to 64 pages, reported 94,720 shared bytes per CTA and compiler spills.
- [MEASURED, job 1795812865] The local checkpoint passed all 47 workloads and recorded 0.0222 ms full-group CUPTI device geomean at the runner's locked clocks. This is a GB300 reading for `fe626b87a98d`. Final B200 assessment uses full official coverage and official SOL.
- [MEASURED, `eval/leaderboard.py` and card] The judge requires at least 0.99 matched fraction for each output by `abs_error <= 0.01 + 0.01 × abs(ref)`. Matching negative infinities are allowed. The card uses ten correctness rounds, ten warmups and fifty timed iterations.
- [MEASURED, `target/B200.json` and `prior/HARDWARE.md`] B200 policy budgets are 148 SMs, 8.0 TB/s peak HBM bandwidth, 48 KiB default or 227 KiB opt-in shared per CTA, 228 KiB shared and 65,536 registers per SM, 255 registers per thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads per CTA, a portable cluster cap of 8 CTAs, 512 TMEM columns per SM, and 180,000,000,000 bytes HBM. The runner locks SM and memory clocks to 1500/3996 MHz. Use the stricter residency bound across resources.

### Ordered D0.1 dispatch parameters

- [ESTIMATE, transcribed from the profiled checkpoint's dispatch and validated on the active examples below] `T` is the total number of page indices. Use the first matching producer route. Starting tile, merge and launch parameters are in the table.

| Predicate | Producer grid | KV tile and chunk | Follow-on launch |
| --- | --- | --- | --- |
| `B=1, T<=16` | `(H,1,1)` | Tile is next power of two of `max(T,1)` | Fused |
| `B=1, 16<T<=128` | `(B,1,1)` | 32 per tile, unpartitioned CSR row | Fused |
| `B=1, 128<T<=1024` | `(B+floor(T/32),1,1)` | 32 per tile, 32 per split | FP32 single-row merge |
| `B=1, T>1024` | `(B+floor(T/64),1,1)` | 32 per tile, 64 per split | FP32 single-row merge |
| `B>1, T<9000` | `(B+floor(T/64),1,1)` | 32 per tile, 64 per split | BF16-partial streaming merge |
| `B>1, T>=9000` | `(B+floor(T/128),1,1)` | 32 per tile, 128 per split | BF16-partial streaming merge |

- [ESTIMATE, dispatch parameters from checkpoint] All stages start at 4 warps. The tiny, direct, split producer and streaming merge start at `num_stages=3`. For a single-row merge, take the next power of two of `ceil(T/C)`. Buckets 8, 16, 32 and 64 use a one-pass FP32 merge, 64 output columns per CTA and `num_stages=1`. Other single-row buckets use a streaming merge in groups of 8 slots and 128 output columns per CTA. The multi-row streaming merge consumes groups of 8 slots and 512 output columns per CTA. Merge grid is `(B,H,Dc/output_tile)`. The single-row streaming fallback has SM100 compile evidence and lies outside this card's shape set.
- [ESTIMATE, scratch size from ABI] Each split slot occupies 32,896 bytes for FP32 partials or 16,512 bytes for BF16 partials, including 128 bytes of FP32 statistics. The largest official input, wl41, reserves 651 slots, or 10,749,312 scratch bytes. This allocation uses the PyTorch budget including inputs, reference and allocator headroom.

### D0.1 launch and resource anchors

[MEASURED, job 1795814543] Scoped GB300 NCU launches at the card's locked clocks. All blocks are `128×1×1`. Each profile contains eight calls in launch order. Static shared memory and local-load/store sectors were zero on every sampled launch. A split row launches the listed producer followed by the listed merge. The scoreboard ratio and tensor-active percentage are medians across the cache-reading kernel's sampled launches.

| Workload | Cache-reader kernel, grid / dynamic shared bytes | Merge grid / dynamic shared bytes | Reader `stall_long_sb` | Reader `tensor_pct` |
| --- | --- | --- | ---: | ---: |
| wl0 | `_small`, `16×1×1` / 8,192 | — | 3.545 | 0 |
| wl1 | `_decode`, `1×1×1` / 56,576 | — | 1.365 | 0.05 |
| wl2 | `_decode`, `7×1×1` / 83,968 | `1×16×8` / 1,024 | 7.465 | 0.13 |
| wl4 | `_decode`, `13×1×1` / 83,968 | `1×16×8` / 1,024 | 7.33 | 0.24 |
| wl6 | `_decode`, `20×1×1` / 83,968 | `1×16×8` / 1,024 | 7.295 | 0.35 |
| wl9 | `_decode`, `43×1×1` / 56,576 | `1×16×8` / 1,024 | 1.79 | 1.43 |
| wl10 | `_decode`, `30×1×1` / 56,576 | `1×16×8` / 1,024 | 1.795 | 1.015 |
| wl19 | `_decode`, `129×1×1` / 56,576 | `16×16×1` / 4,096 | 1.96 | 3.805 |
| wl22 | `_decode`, `91×1×1` / 56,576 | `16×16×1` / 4,096 | 1.61 | 3.8 |
| wl41 | `_decode`, `651×1×1` / 56,576 | `64×16×1` / 4,096 | 1.885 | 12.295 |

- [MEASURED, job 1795814543 specialization lowering and disassembly] The tiled products use BF16 warp MMA with FP32 accumulators and a 16×8×16 instruction atom. For the looped producer, one query face for each component uses 16,384 + 2,048 bytes, cache faces use 32,768 + 4,096 bytes, two page-index faces use 256 bytes and the weight face uses 1,024 bytes. Those faces total 56,576 bytes of dynamic shared memory. The binary shows vector shared stores and LDSM for query staging, LDGSTS for index and cache staging, and STSM/LDSM for the weight exchange. The one-tile producer has no LDGSTS lookahead and uses 83,968 bytes including Triton layout conversion scratch. Tiny reduction and conversion scratch uses STS/LDS and STSM/LDSM. Merge scratch uses STS/LDS. These are report observations for the profiled specialization.
- [MEASURED, SM100 offline compile of `fe626b87a98d`] The tiny route used 56 registers per thread, the one-tile producer 106, the direct and looped producer 204–206 and the merges 29–56. Compiler resource output showed zero local bytes and zero stack bytes. Triton reported zero TMEM columns. For the largest compiled CTA, budget the 83,968 bytes of dynamic shared plus the cubin's 1,024 bytes of reserved shared metadata conservatively [ESTIMATE]. The one-tile CTA is limited to at most two resident CTAs by shared memory. Direct and looped producers are limited to at most two by the register budget [ESTIMATE, using the measured SM100 allocations]. Both bounds remain subject to the target's allocation granularity. These readings certify compilation and inform budgets. The SM100 runtime and SOL reading come from official evaluation.
