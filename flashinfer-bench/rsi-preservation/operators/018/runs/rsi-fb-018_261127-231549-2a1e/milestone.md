# rsi-fb-018 milestone

## 0. Problem statement and target

- Operator — paged multi-head latent attention for one decode query per sequence. The card supplies the fixed workload group and the destination-passing `run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale, output, lse)` interface. The workload manifest is in Worked Example.
- Correctness reference — the FP32 eager definition in `eval/leaderboard/problem.json`, judged by `eval/bench.py`. The performance denominator is the board's B200 `T_b` in `arch_baseline.json`. `window.toml` defines the call boundary and `eval/ncu_run.py` provides workload-scoped launch evidence.
- Architecture evidence — the archived D0.1 checkpoint and current starting kernel match official seed 107617 [MEASURED]. The archived whole-card check, scoped GB300 profile and SM100 compilation supply the topology and resource anchors in Worked Example. Official B200 evaluation determines SOL and full timed coverage.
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

- M0 delivers and certifies the full per-dispatch topology through **D0.1 → D0.2 → M0-gate**. All active routes must be represented at gate closure.
- M1 compares batch-one split merge tiling with the verified seed through **D1.1 → M1-gate**. Enter after M0-gate. D1.1 derives from D0.1 and keeps the seed's dispatch families, producer, precision, scratch ABI and launch order.

## 3. Decision details

### D0.1 Per-dispatch decode topology

- Action — adopt the already provisioned official seed and freeze its dispatch ownership, producer-to-consumer paths and precision at the parameters in Worked Example. [VERIFY: ncu-direct]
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

### D0.2 Certify the tiled schedule and live-set budget

- Action — certify the wait targets, copy overlap and fragment lifetimes of the provisioned D0.1 seed against the segmented schedule and bounds in Worked Example. [VERIFY: ncu-direct]
- Purpose — preserve the seed's page-ID lookahead and safe cache-face reuse while bounding register pressure through the score-to-weight conversion and value product.
- Trigger condition — once D0.1 is delivered, audit every tiled specialization before closing M0 and starting M1. Use nonempty inputs for the handoffs and include the masked tail and empty interval in the correctness check.
- Cost — the audit needs SM100 lowering and disassembly with live ranges plus the scoped tensor-activity reading. Each looping CTA carries resident FP32 state, shared query faces, one cache payload tile, and the next tile's page IDs. Worked Example bounds the remaining live register words.
- Depends on — ⇐ D0.1.

| Segment | Wait target and work in flight | Coexisting fragments and release point |
| --- | --- | --- |
| Loop prologue | Wait for the first tile's page IDs issued by the prologue before forming dependent cache addresses. Prime the first payload and the adjacent tile's IDs before entering the consumer loop. | Stationary query faces, index and address temporaries, the first cache payload and lookahead IDs. The first IDs are consumed before their shared faces are reused. |
| Content score | At consumer iteration `i`, wait for payload `i` and IDs `i+1` issued by the previous iteration's refill, or by the prologue for the first tile. The wait and CTA handoff release both deliveries. The warp MMA consumes the current content operands with no younger copy group left pending. | FP32 value state and row statistics coexist with the current content operands and score fragment. Retain the compressed cache face for the value product. |
| Positional score | The same consumer wait covers the positional payload of `i`. The positional product takes the content score through the synchronous warp MMA dependency. | The positional operand and shared query face feed the score, with FP32 value state, row statistics and the compressed cache face still available. Release the current positional cache operand after its last score use. |
| Softmax and rescale | The current tile's score dependencies and CTA reduction handoffs release FP32 softmax work. The copy groups have drained, and the score MMA chain has completed for each consuming warp. | Current FP32 scores and then FP32 weights coexist with row statistics, reduction and rescale temporaries, the compressed cache face, and FP32 value state. |
| Weight pack and publish | Finish the FP32 weight consumers and publish BF16 weights through the CTA shared-memory handoff for tile `i`. | Conversion ends the upstream FP32 tile lifetime once its reduction and pack consumers finish. Keep one BF16 weight tile for the value product, along with the retained compressed cache and the FP32 value state. |
| Value product and refill handoff | The weight handoff releases tile `i` to warp MMA. Refill may start after the CTA handoff past the last shared cache read of `i`. Where the compiler starts refill during trailing value HMMA issue, those instructions consume register fragments of `i`. | Current BF16 weight and compressed operands coexist with FP32 value state and row statistics. Release each operand fragment after its last value use and reuse shared cache faces only after their readers finish. |
| Refill and backedge | Read the already released IDs for `i+1`, issue payload `i+1`, then issue IDs for `i+2`. The next iteration consumes these groups. On exit, drain remaining groups issued by the final iteration, with the invalid future tiles masked. | Updated FP32 value state and statistics, shared query faces, address and mask temporaries, the refilled cache faces and lookahead IDs. The epilogue consumes the FP32 state after the drain. |

- The one-tile producer uses same-tile load dependencies and CTA layout handoffs at gather, score and value publication. The score, softmax and pack retain the lifetimes above with a zero-initialized value product and a split-store epilogue. It has zero asynchronous copy groups in flight and zero prologue lookahead [MEASURED, seed SM100 static trace]. The merge waits on the stream-ordered producer launch. Within each merge tile ordinary load dependencies release current-slot statistics and partials to the reduction. A streaming merge carries the FP32 result and statistics across slot tiles and retires the current tile's weights and partial fragments before the next reduction.
- Compile the exact seed and the delivered specialization for SM100. Report the producer's prologue, steady-state and drain wait targets, the pack's last FP32 use, and the per-segment live counts against Worked Example. If a segment exceeds its cap or spills, first shorten duplicate FP32 or converted operand lifetimes, then shorten address and mask lifetimes around their consumers. A persistent miss falsifies the candidate schedule. [ESTIMATE] A different refill or lifetime schedule is a candidate for a separately priced reopen.

### M0-gate — Gate

- Whole-machine smoke prerequisite [VERIFY: correctness] — synchronized successful launches on representative inputs for every active dispatch specialization, including the producer and merge where present. Check each expected grid and stage order against Worked Example.
- Correctness and data-flow continuity [VERIFY: correctness] — both outputs pass the unchanged full-card judge, including the runtime-error regression case in Worked Example. Check split ownership, valid-slot masks and the producer-to-merge handoff if consecutive failed attempts return identical tensor diffs. Use the integrity checks and edge semantics in §5.
- Mechanism-verification line [VERIFY: ncu-direct] — collect launch evidence with the card profiler and `FK_LB_WORKLOAD_SCOPE` set to each example, or with an equivalent launch probe. Use the whole card for the gate's correctness and timing. Match the exact per-call kernel groups, launch order, `grid_size` and `block_size` in the launch table. The tiled direct and split producer must show tensor-pipe activity on their nonempty examples. This distinguishes fused head work, fused all-head work and split partial production plus merge from an aggregate timing pass.
- Mechanism-verification line [VERIFY: ncu-direct] — compare `stall_long_sb` for each cache reader to its own scoped baseline in Worked Example, with a ceiling of the measured median × 1.25 [ESTIMATE, policy band]. Shared-memory footprint must match the starting specialization in the launch table. Check local-load and local-store spill sectors are zero on each sampled launch. A miss falsifies the applicable route until attributed to that route's feed, exchange or resource usage.
- Mechanism-verification line [VERIFY: ncu-direct] — for the looped split overlap checks named in Worked Example, require median producer `tensor_pct` of at least the stated fraction of each matched scoped seed reading. This catches a large loss of tensor activity from a lost refill window and allows ordinary run-to-run variation. A miss calls for the wait-target and live-set report from D0.2 to attribute the failure.
- Record the full-card CUPTI device geomean against the archived B200 `T_b`. Treat absolute performance as a reading at M0. The architecture and correctness lines control closure.
- Close M0 only after its mandatory lines pass or receive an applicable ruling under §5. Recheck the failing dispatch path when timing passes and its mechanism misses.

### D1.1 Batch-one split merge tiling comparison

- Action — compare the seed with a wider output tile for the smallest existing one-pass merge buckets, with the split producer and scratch ABI held fixed.
- Purpose — test whether fewer merge CTAs and fewer repeated reads of per-head statistics reduce merge latency enough to improve the official workload scores. Measure producer and merge separately because the score gap alone leaves the bottleneck unresolved.
- Trigger condition — M0 has closed, the official seed trails the leader, and a single-row input uses an eligible one-pass merge bucket in Worked Example. Select by batch size and the derived bucket.
- Cost — wider CTAs reduce launch parallelism and double the per-CTA partial tile [ESTIMATE]. Check SM100 compiler resources before GPU evaluation. Reject a candidate that exceeds the Worked Example bounds or spills.
- Depends on — ⇐ D0.1.
- [SYNC: none] [GATHER: none] [PHASE: none] The changed merge consumes the same live slots after the producer launch and reduces within its own CTA.

### M1-gate — Gate

- Correctness and compatibility [VERIFY: correctness] — require the unchanged full-card judge, including the recorded runtime-error case, and an SM100 compile/resource check for the changed merge specializations. Preserve the verified seed as the fallback artifact for official evaluation and retain it if the candidate loses.
- Mechanism-verification line [VERIFY: ncu-direct] — same-workload seed/candidate launch trace shows two ordered launches [ESTIMATE from D0.1], with the same producer grid and block and half as many merge CTAs for affected cases [ESTIMATE from the tile-width change]. Report the producer and merge launch medians separately and the full-call device span, including the inter-launch gap. Use a matched GB300 trace for diagnostics. Record B200 per-launch evidence if available and mark B200 launch attribution unresolved when the official result supplies only whole-call timing.
- Official performance [MEASURED, submission 107617 baseline] — collect per-workload B200 device latency and SOL beside the matching card reference and seed readings. Require full official timed coverage and a full-card SOL improvement over the seed for promotion. The merge-overhead hypothesis is falsified by a matched B200 trace with no merge saving, or by a correct candidate with no repeatable official workload-level benefit on the changed route. Record the verdict and keep the seed when the comparison does not justify promotion.

## 4. Known dead ends

- The earlier widened direct route spilled in the B200 compiler and the full-card official trial scored below the campaign seed. See the campaign evidence in Worked Example. A new trial of that mechanism needs different resource evidence.
- The prior direct-copy depth probe emitted the same whole-payload stage at each tested depth [MEASURED, prior D1.1 iteration 2]. D1.1 tests merge tiling.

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
- [MEASURED, prior/B200_CAMPAIGN.json and matching local SHA-256] Official seed 107617 scored 0.942347 SOL with 47/47 workloads timed. The current kernel, provisioned prior seed and archived D0.1 commit fe626b87a98d all have SHA-256 6188a4876296420fd9bf3afa10789fce3ffb4ab3d0b0e8c5e98f6ead8f5e8c12. Public leader 104749 scored 0.994987 [MEASURED, prior/baseline-b200.json], a 5.264 percentage-point gap [ESTIMATE, subtraction].
- [MEASURED, prior/B200_CAMPAIGN.json] Submission 107550 scored 0.940219 with 47/47 timed. It widened the wl1 direct tile to 64 pages, used 94,720 shared bytes per CTA and reported SM100 compiler spills. Submission 107429 scored 0.921771 with 46/47 timed and RUNTIME_ERROR on wl37 (f4367b30-b3e2-4e11-8554-e10602245b1d, B=64, T=48,045 [MEASURED, card]). Seed 107617 passed wl37. Both gates retain wl37 in the full-card check.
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

### D0.2 SM100 schedule and live-register anchors

- [MEASURED, offline SM100a cross-compile of the SHA-matched seed 107617, Triton 3.6.0 and CUDA 13.1 disassembly] The loop prologue primes one payload tile and one lookahead ID tile. The initial ID dependency wait drains two copy groups for tile 0, one per ID face. The first consumer wait drains four groups, two payload groups for tile 0 and two ID groups for tile 1. The steady-state wait drains the same four groups for payload `i` and IDs `i+1` from iteration `i-1`. The exit wait drains any predicated groups committed by the last iteration. The static copy wait is `DEPBAR.LE SB0, 0x0` at these sites. No asynchronous MMA wait is used. Direct issues the next cache copy after the last value HMMA issue. The looped split specializations can start it after the last shared cache read and CTA barrier while trailing value HMMAs still issue.
- [MEASURED, same SM100a disassembly with register live ranges] Each looping specialization carries 64 FP32 value words per thread through the body. The hot peak is the compressed-cache matrix load in the value segment. The total live GPR peaks per thread are 186 direct, 181 single-row looped split, 177 multi-row looped split at `B=16`, 183 at `B=64`, and 97 one-tile. The one-tile peak includes 48 already produced value words. These are live counts from the instruction trace. The compiler allocation is recorded separately above.
- [ESTIMATE, segment caps from the measured live ranges] Entries are 32-bit live GPR words per thread. Charge row statistics, score accumulators, weights, operands and address temporaries to the working set. Subtract the FP32 value words only where their live ranges were identified. Prologue and epilogue use the full measured segment peak as an upper bound. The one-tile producer's initial segment includes same-tile gather and layout staging.

| Segment | Direct | Single-row looped split | Multi-row looped split, B=16 | Multi-row looped split, B=64 | One-tile split |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prologue or one-tile gather | 132 | 117 | 120 | 118 | 92 |
| Content score | 87 | 69 | 70 | 67 | 87 |
| Positional score | 87 | 69 | 70 | 67 | 33 |
| Softmax and rescale | 78 | 59 | 61 | 58 | 21 |
| Weight pack and publish | 78 | 58 | 74 | 58 | 19 |
| Value product through last HMMA | 122 | 117 | 113 | 119 | 70 |
| Refill after last HMMA through backedge | 89 | 61 | 74 | 60 | — |
| Drain and epilogue, or one-tile split store | 95 | 76 | 79 | 72 | 80 |

- [MEASURED, same SM100a merge traces] The one-pass, multi-row streaming, and single-row streaming merges use ordinary load dependencies with zero asynchronous copy groups. Their respective full-kernel peaks of 42, 53 and 30 live GPR words per thread are conservative caps for each merge segment [ESTIMATE, full peak includes the merge accumulators].
- [ESTIMATE, M0 overlap health band] Require at least 75% of the matched job 1795814543 producer `tensor_pct` medians [MEASURED] for wl9, wl19 and wl41 (respectively 1.43%, 3.805% and 12.295%). Use the same workload scopes and clocks. These GB300 readings diagnose the feed schedule. Official submission 107617 scored 0.942347 SOL with 47/47 timed workloads [MEASURED, prior/B200_CAMPAIGN.json].

### D1.1 comparison parameters

- [ESTIMATE, seed dispatch and one-variable A/B] For the existing one-pass merge with batch one and split buckets 8 or 16, compare the seed's 64 output columns per CTA with 128. Keep 4 warps, one merge stage, FP32 partials and statistics, and the seed producer configuration. The merge grid changes from (1,16,8) to (1,16,4), or 128 to 64 CTAs. Each fits within a single B200 SM-count wave. Each head issues half as many CTA requests for the same statistics. Producer launches, scratch allocation and logical partial-value bytes are identical. Keep all other buckets on the seed settings.
- [ESTIMATE, B200 candidate budget] Bound the merge to 48 KiB total shared per CTA, 32,768 allocated registers per CTA after allocation rounding, and zero TMEM or local spill bytes. Check the strictest residency constraint, with a minimum resource capacity of two CTAs per SM [ESTIMATE]. The larger tested partial tile holds at most 16 × 128 FP32 elements, or 8,192 logical bytes per CTA [ESTIMATE]. Compiler metadata determines physical allocation. Use the B200 limits and normalized BF16/FP32 capacity throughout.
- [MEASURED, archived job 1795814543] On GB300 the seed's separate producer/merge active-time medians are 10,064/5,424 ns for wl2 and 9,984/5,808 ns for wl4. These readings support separate launch accounting. B200 launch shares and the candidate's official benefit remain to be measured.

| Affected workload | Split bucket [ESTIMATE, seed dispatch] | B200 T_b (ms) [MEASURED, card] | B200 T_SOL (ms) [MEASURED, card] |
| --- | ---: | ---: | ---: |
| wl2 | 8 | 0.089056 | 0.0000358004 |
| wl3 | 16 | 0.110944 | 0.0000508251 |
| wl4 | 16 | 0.127904 | 0.0000658497 |
| wl5 | 16 | 0.150592 | 0.0000808744 |

- Compare each affected workload with the exact 107617 seed under the official protocol. Keep all remaining official workloads in the submission and treat wl37 as the named compatibility control. Use official B200 results for promotion and GB300 traces for diagnosis.
