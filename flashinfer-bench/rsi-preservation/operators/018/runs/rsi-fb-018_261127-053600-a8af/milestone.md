# rsi-fb-018 milestone

## 0. Problem statement and target

- **Operator.** Batched paged multi-head latent attention decode for a single query per sequence. One compressed cache supplies the content keys and values, and a separate cache supplies the positional keys. The fixed workload set and axis values are in Worked Example.
- **Reference and judge.** The eager FP32 math in `eval/leaderboard/problem.json` is the correctness reference. The frozen SOL-ExecBench B200 scoring baseline `T_b` in `arch_baseline.json` is the latency reference. Use the existing `eval/bench.py`, `eval/ncu_run.py`, and `window.toml`. The candidate takes destination-passing outputs allocated by the harness.
- **Timing and success.** Use the card's cold-L2 CUPTI device window, from first to last activity within one call, including inter-kernel gaps. The loop target is the configured device geomean derived from the board's per-workload SOL values. Report official mean SOL and coverage alongside the geomean. Worked Example gives the measured reference, configured ratio, and recorded official comparator.
- **Hardware.** Target B200 SM100/SM100a, 148 SMs and 8 TB/s HBM peak [ESTIMATE, published bandwidth ceiling in the B200 profile]. Develop on the locked-clock GB300 SM103 runner [MEASURED, job 1795758007]. A local mechanism or timing comparison is directional until official B200 evaluation.

target_ms: 0.0008546855
target_window: device

## 1. Problem contract (Math Spec)

Let `B` be the batch size, `H` the number of query heads, `D` the compressed-KV width, `R` the positional width, `P` the allocated page count, and `T` the total number of selected page entries. The card selects a singleton page axis.

| Tensor | Logical shape | Dtype and layout |
|---|---|---|
| `q_nope`, `q_pe` | `[B,H,D]`, `[B,H,R]` | BF16, feature dimension contiguous |
| `ckv_cache`, `kpe_cache` | `[P,page_size,D]`, `[P,page_size,R]` | BF16, feature dimension contiguous |
| `kv_indptr`, `kv_indices` | `[B+1]`, `[T]` | Contiguous int32 row offsets and page IDs |
| `sm_scale` | scalar | FP32 value supplied by the caller |
| `output`, `lse` | `[B,H,D]`, `[B,H]` | Contiguous BF16 and FP32 destinations, respectively |

For sequence `b`, take the page IDs in the half-open interval `[kv_indptr[b], kv_indptr[b+1])`, preserving multiplicity. Let `C_j` and `K_j` be the compressed and positional vectors for selected page `j`. The logit for head `h` is `z_j = sm_scale × (q_nope[b,h] · C_j + q_pe[b,h] · K_j)`. The output is the softmax-weighted sum of `C_j), and `lse[b,h] = ln(Σ_j exp(z_j)) / ln(2)`. An empty row writes zero output and negative-infinity LSE for every head. Each head uses the same row's page list.

Frozen interface: `run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale, output, lse)`.

## 2. Decision DAG + phase order

| Phase | Delivery order | Closing gate |
|---|---|---|
| M0 | D0.1 short direct path → D0.2 shared tiled decode → D0.3 split producer and merge → D0.4 tiled schedule and live-set check | M0-gate |

**First runnable decision: D0.1.** Start from the checked-in `kernel.py`. Its short dispatch already exists, so request the GPU smoke through `PROBE_REQUEST` and exercise that path through `run`. Once the probe passes, submit the D0.1 record with the job evidence. An unchanged decision record is valid for any seed path the probe certifies.

**Evidence anchors.** B200 `T_b` measures time only. The GB300 NCU preflight in `.jobs/1795758007/log.txt` profiles the checked-in short path only, with no full-operator correctness or timing verdict. Target-10.0 and target-10.3 offline compilation of representative seed specializations supplies the resource and lowering observations in Worked Example. The split topology and its dispatch thresholds come from the checked-in seed source. Use the on-runner probe to certify launch and split/merge behavior.

## 3. Decision details

### M0 — Architecture and first runnable version

#### D0.1 Short direct dispatch

- **Action:** Keep the short single-sequence specialization as one direct launch that assigns a CTA to each head and writes both destinations. [VERIFY: ncu-direct] [SYNC: none] [GATHER: serial] [PHASE: none]
- **Purpose:** Expose head parallelism and avoid merge traffic and another launch when the query has few selected pages.
- **Trigger condition:** First M0 task. Exercise the short dispatch at the input-derived cutoff in Worked Example. Fetch the current tile's indices before its dependent page loads. Independent lanes, heads, and CTAs can cover that latency.
- **Cost:** Heads independently gather cache vectors. FP32 reductions and compiler-owned CTA exchange carry the local working set. No global partial workspace [MEASURED, job 1795758007 for the launch footprint].
- **Depends on:** none ⇒ D0.2
- **Build self-check:** Launch the checked-in specialization through the card ABI with real short inputs and synchronize. Log its device launch grid and block. Report the launch certificate with `max_diff=n/a`. Numerical equivalence belongs to the gate.

#### D0.2 Tiled shared-head decode

- **Action:** Keep one cooperative CTA per direct row or active split, reuse each gathered cache tile across the row's heads, and carry FP32 score statistics and output accumulators over successive tiles. [VERIFY: ncu-direct] [SYNC: none] [GATHER: serial] [PHASE: none]
- **Purpose:** Amortize page metadata and compressed-cache loads across heads and across the score and value uses of each tile.
- **Trigger condition:** All workloads outside D0.1. Direct-write when the dispatch predicate in Worked Example holds. Under D0.3 the same tile path produces partials. For each current tile, the index load precedes its dependent cache loads. Multiple rows within a tile and independently scheduled CTAs supply memory-level parallelism.
- **Cost:** Query operands stay CTA-local and cache operands live for one tile. A shared weight exchange converts the score-fragment layout into the value MMA A layout. The dependent score, softmax and value stages retire in order within the CTA [MEASURED, offline seed lowering]. See Worked Example for the starting tile, CTA resources and occupancy bound.
- **Depends on:** ⇐ D0.1 ⇒ D0.3

| CTA-local exchange or live range | Producer → consumer and lifetime | Exchange basis and falsifier |
|---|---|---|
| Content and positional query operands and compressed cache tile | Cooperative input loads → score MMA, with the compressed tile also feeding value MMA | [SOURCE: smem] Compiler-owned operand staging, tile-local for the cache and CTA-local for query. Seed lowering shows shared stores and matrix loads [MEASURED, offline target-10.0 compile]. Inspect the actual allocation and reuse in the paired compile if the resource budget misses. |
| Softmax weight tile | Head-by-token score ownership → head-by-token A operand of value MMA, with a fragment-layout change | [SOURCE: smem] Compiler-owned BF16 shared exchange. Matrix store and matrix reload feed the value MMA [MEASURED, offline target-10.0 compile]. Absence of the exchange or a global weight buffer falsifies this starting topology. |
| Score and value schedule | Complete current-tile content and positional scores before row statistics. Consume current-tile weights in the value MMA before reusing the weight/cache staging for another tile. | CTA-local synchronous dependency chain [MEASURED, offline target-10.0 compile]. FP32 row max, denominator and output accumulator persist. Score temporaries die at the softmax and weight conversion once their statistics are consumed. The FP32 score tile and its BF16 conversion may coexist across that boundary. |

- **Working-set budget [ESTIMATE]:** Separate the persistent FP32 output accumulator from the transient budget. Allow one head-by-token FP32 score tile, one BF16 weight tile, per-head FP32 statistic and rescale vectors, and one tile's indexing state. Keep queries and cache payload in the CTA-local operand budget above. If the compiled path spills, shorten address and mask lifetimes first, then release converted score temporaries earlier and recompile. Persistent spills or a resource-cap breach falsify this build.
- **Build self-check:** Compile and launch the direct tiled route. Inspect compiled resource metadata and the weight exchange. Report observed lowering in the probe log.

#### D0.3 Split-KV producer and merge

- **Action:** Partition each CSR row into contiguous, independently scheduled KV tiles grouped into chunks and merge valid chunk statistics to write the two destinations. [VERIFY: correctness]
- **Purpose:** Increase runnable CTA count for longer or batched inputs while bounding global scratch by input size.
- **Trigger condition:** Inputs outside the two direct predicates. Use total index count and batch metadata for the dispatch. Count active splits per row against the effective target SM count. The aggregate nonpersistent producer grid may span multiple waves.
- **Cost:** A producer slot holds the unnormalized value numerator plus a pair of FP32 base-two statistics per head: max and shifted exponential sum. The numerator is FP32 in the single-sequence regime and BF16 in the batched regime [ESTIMATE, seed parameters pending full correctness]. The merge consumes valid slots only, rescales the numerator and sum by the differences of partial maxima to the row maximum, then normalizes in FP32. One CTA owns each LSE store. The producing launch precedes merge on the same stream.
- **Depends on:** ⇐ D0.2
- **Build self-check:** Exercise a partial last chunk, a multi-split row, and an empty row in a GPU probe. Check slot ownership and mask unused slots across the handoff. Changed input must reach both outputs through the merge.

#### D0.4 Tiled schedule and live-set check

- **Action:** Certify the compiler-pipelined tile issue order and segmented live set on the direct tiled route and each split producer route. [VERIFY: ncu-direct] [SYNC: none] [GATHER: prefetched] [PHASE: none]
- **Purpose:** Cover part of the indirect gather latency with tile lookahead while keeping the shared staging and register live set within the measured envelope. The page-ID-to-payload dependency in D0.2 applies within each tile.
- **Trigger condition:** After the tiled and split routes are available through `run`, exercise full tiles and a masked tail using the Worked Example routes. When the delivered lowering matches the measured schedule, record the decision with the probe evidence. If it differs, treat the measured issue order as an [ESTIMATE] candidate for that route and report a same-tree, same-input A/B to meta before any reopen.
- **Cost:** The pipeline carries a shared cache tile and prefetched page IDs alongside the CTA-resident query staging and FP32 row state. The value segment has the largest steady-state non-accumulator live set. The route-specific caps and B200 residency bound are in Worked Example.
- **Depends on:** ⇐ D0.2, D0.3

| Segment | Issue order, wait target, and overlap | Live fragments in addition to the carried FP32 output accumulator |
|---|---|---|
| Prime | Stage the query operands and issue the first tile's page IDs. Drain the page-ID copies before reading the IDs to issue the content and positional cache copies. Issue the following tile's IDs while the first tile's payload copies can still be pending. | Query staging, row bounds, page-ID and cache addressing and masks, first payload and following page IDs in shared memory. |
| Join and score | At the tile boundary, drain the current payload and prefetched next-page IDs together before consuming the payload. Issue content MMA followed by positional MMA into the score fragment, then consume the score in the row reduction through its register dependency. | Current shared payload, next IDs in shared memory, query fragments for the score operands, score fragment, masks and row state. |
| Normalize and pack | Apply row max and sum updates after the score dependency resolves. Convert the softmax weight for shared exchange and synchronize before the matrix reload. End the FP32 logit live range when normalization consumes it and end the FP32 weight live range at the last sum or conversion use. | Row max, sum and rescale, transient score or FP32 weights, packed BF16 weights at conversion, shared compressed tile and prefetched IDs. |
| Value | Reload the packed weights and compressed payload for the value MMA. Apply the accumulator rescale through its last use. The CTA's last shared-operand read must complete before the cache staging can be overwritten. | Packed weight and compressed-operand register fragments, rescale until consumed, row state, and the beginning of refill addressing where the schedules interleave. |
| Refill | Issue next-tile content from the prefetched IDs after staging is released. On split routes those copies interleave with the remaining value MMA issues from register operands. On the direct route they issue after the last value MMA issue. Issue the next positional payload and then the subsequent tile's page IDs before the loop returns to the join. Mask lookahead at the local row or chunk end. | Remaining value operands on split routes, gathered next IDs, refill addresses and masks, next payload and subsequent page IDs in shared memory, row state. |
| Drain and store | Drain outstanding copies on loop exit before reusing staging in the output epilogue. Write the route's direct output or partials using the final FP32 row state. | Final row state, output conversion or store fragments, destination addresses and masks. |

- **Build self-check:** Use the actual launched cubin for the issue-order and live-range report and check the exported source's SM100 lowering. Confirm the copy waits at the three boundaries in Worked Example and the split-route refill interleave. Record route-matched `stall_long_sb` as context. Require zero NCU local load and store sectors and a passing route correctness probe through `run`. If a segment exceeds its cap or spills, shorten page address and mask lifetimes first, then release consumed FP32 weight or score fragments sooner. If the overage persists, report the failing segment and live fragments for meta review.

### M0-gate

- [ ] **Entry prerequisite:** A passing whole-machine smoke on this tree covers every launch specialization in Worked Example. Use actual card inputs for each route and synchronize so every kernel lowers and completes. Record the smoke job before submitting the standalone gate row.
- [ ] **Correctness and continuity** [VERIFY: correctness]. The unchanged group eval passes both destination tensors for every official workload. Probe the empty-row contract and perturb a selected cache input on the split path, checking both outputs against the reference for the original and perturbed inputs. Identical diffs across consecutive failed evals trigger a probe of producer slot ownership and merge addresses.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct]. On one synchronized invocation per representative route, inspect actual device activities with NCU or a runner probe collecting CUDA launch records. Both direct routes must match the short seed's single compute launch [MEASURED, job 1795758007 for short]. Split dispatch must add exactly one merge launch after its producer [ESTIMATE, seed topology]. Use the route table for expected launch grids. There must be no launch for full-cache conversion or dense-logit materialization. Timing alone cannot close M0 when this check misses.
- [ ] **Indirect-feed check** [VERIFY: ncu-direct]. Compare short-path `stall_long_sb` to the same-case GB300 preflight band in Worked Example. The board latency reference has no counter for this metric. Certify each route's indirect path with a GPU probe that selects different pages while holding query and CSR offsets fixed and checks both outputs against reference [VERIFY: correctness]. Report matched-route scoreboard readings when collected.
- [ ] **Resource conformance** [VERIFY: ncu-direct]. Confirm launch/resource metadata for each compiled route, including thread count, static plus dynamic shared memory, register and spill usage, and TMEM where applicable. Use compiler metadata where direct counters are unavailable. Apply the B200 bounds in §5 and compare the CTA footprint with Worked Example. Verify the seed's shared weight exchange from the compiled tile path as probe evidence.
- [ ] **Timing record.** Record the whole-group device geomean and its ratio to the measured B200 `T_b`, with full coverage and the same timer basis. M0 closes on correctness and mechanism. The configured target is the run stop threshold.

**Per-line ruling.** PASS records the observed value and job once. DEFERRED requires a measured reference pass within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate and falsification experiment. M0 has no receiving gate, so applicable lines must be resolved here. INFEASIBLE requires the metric-by-metric comparison and reachability case in §6. N/A removes a line only when runtime evidence shows structural inapplicability. Correctness and structural completion are binary.

## 4. Known dead ends

Empty. The student stopped at entry with an empty trajectory. The seed preflight and archived official submission have separate provenance and supply no student KEEP or REVERT rows.

## 5. Global correctness / performance gate

- **Correctness.** Use the SOL-ExecBench per-output matched-ratio test in `eval/leaderboard.py`, with `abs(error) ≤ atol + rtol × abs(reference)` and the card's configured matching fraction in Worked Example. The card allows matching negative infinities. Check finite values, masked tails, disjoint CSR row ownership, duplicate page IDs, and complete destination writes. Check base-two LSE independently of the BF16 output.
- **Performance health.** Compare with the measured `T_b` in the same device window and aggregate every official workload. Representative smoke and profiler scopes serve the mechanism checks. Normalize timing to the matching workload before aggregating. Judge official SOL and coverage on B200.
- **Resource health.** Keep static/default shared memory within 48 KiB per CTA and opt-in within 227 KiB per CTA, with at most 228 KiB per SM. Include padding and concurrent CTA allocations. Budget 65,536 registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs and 1,024 threads per CTA. The SM100 TMEM ceiling is 512 columns per SM with allocation granularity and concurrent allocations accounted for. This topology uses no clusters. The HBM budget is 180,000,000,000 bytes including reference/harness, PyTorch and native scratch, with runtime headroom. These are B200 limits from the supplied hardware contract. Apply the strictest effective residency bound to compiled allocations. Distinguish extra CTA waves from spills and inspect local sectors if the latter are suspected.
- **Scheduling health.** Query the real SM count and clamp it to the framework's `FK_TARGET_SMS` override when present. Apply the result when sizing persistent grids, splits, and per-SM workspace. Keep the target-specific lowering portable and cross-compile exported source for SM100. The B300 runner measures local correctness and directional performance.

## 6. Rules

- **Delivery and smoke.** Choose commit granularity within the DAG. Build sub-steps compile and get a local GPU probe but receive NEUTRAL whole-machine bookkeeping. Submit `M0-gate` as its own row. Mount new high-risk launch mechanisms one at a time with a whole-machine smoke after each. If the same bundle FAILs twice in a row, unbundle it. If a temporary conservative form is needed in response, mark it with the driver's placeholder tag and record each restored decision before closing the gate.
- **Measurements and watermark.** Record one measurement per eligible commit and cite its job as [MEASURED]. Mark projections and starting values [ESTIMATE]. After first green, revert clear regressions outside a declared companion group and leave differences inside the run's noise band alone.
- **Bundles.** Join co-delivered decision IDs with `+` and state their shared resource budget. A bundle has one ruling and one reading. Record a reverted combination under its composite ID and unbundle the retry unless the original failure precondition changes.
- **Freeze.** The DPS signature and resource topology freeze at M0 closure. Compiler knob starting points are levers. Further experiments require an authorized decision.
- **Read and reuse.** Read the card, checked-in `kernel.py`, `prior/` manifest and evidence, the public documentation and the allowed hardware KB. Use the existing checked-in implementation as the starting tree. The archived source's license is listed as unknown, so independent reuse from that archive requires license clearance. Sealed reference sources, binaries, caches and private optimized implementations are forbidden sources. Preserve the card fence, data, judge and timing. Reject copied online code and harness violations. The milestone carries contracts and parameter values under POLICY §4.
- **INFEASIBLE.** Compare each failed metric with the reference and its resource envelope, then supply a reachability counterproof. Stop through meta diagnosis only when reachability is BLOCKED and `floor_opt > target × 1.20` under POLICY. Reference parity within the same resources rules out an INFEASIBLE claim for that metric.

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

**Fixed axes and judge.** Card constants are `H=16`, `D=512`, `R=64`, `page_size=1`, `P=989669`, and `len_indptr=B+1`. The batch, row pointers, page IDs, scale and seeds come from the card. The card tolerance is `atol=0.01`, `rtol=0.01`, `required_matched_ratio=0.99` per output, with matching negative infinity allowed.

| Official workload group | B | Total selected pages T, inclusive range | Max pages in a row |
|---|---:|---:|---:|
| wl0–wl14 | 1 | 8–2708 | 2708 |
| wl15–wl30 | 16 | 457–17257 | 2316 |
| wl31–wl46 | 64 | 9945–75145 | 9197 |

The table is from `eval/leaderboard/problem.json` and the bundled `kv_indptr` tensors. Together the groups cover 47 workloads. The cache tensors occupy 1,140,098,688 bytes per unreplicated pair [ESTIMATE, shape × dtype].

**Starting parameters and expected launch evidence [ESTIMATE, from the checked-in seed].** D0.1 takes `B=1, T≤16`. D0.2 writes directly for the remaining `B=1, T≤128` cases. D0.2's tile spans all 16 heads, 32 selected pages, and the full feature widths. Start with four warps and the compiler's default stage and layout settings. D0.3 starts at a chunk of 64 pages for `B=1` or `T<9000`, otherwise 128. The producer reserves `B + floor(T/chunk)` slots. Ordering the slot bases by row and adding one row offset to each quotient keeps bases distinct even when neighboring rows are empty. Valid slot count per row is `ceil(row_length/chunk)`. The merge uses groups of 8 partials and output slices of width 128 for `B=1`, otherwise 512. Use a larger chunk if a row would exceed the effective SM cap. At the starting values, the maximum valid splits in any row in the supplied group is 72. The aggregate grid is a finite work grid with multiple waves.

| Probe case | Route | Expected grids in per-call launch order |
|---|---|---|
| wl0, `B=1, T=8` | Short | `(16,)` [MEASURED, job 1795758007] |
| wl1, `B=1, T=108` | Direct tiled | `(1,)` [ESTIMATE] |
| wl2, `B=1, T=208` | Split, FP32 numerator | `(4,)`, then `(1,16,4)` [ESTIMATE] |
| wl19, `B=16, T=7257` | Split, BF16 numerator, short chunk | `(129,)`, then `(16,16,1)` [ESTIMATE] |
| wl41, `B=64, T=75145` | Split, BF16 numerator, long chunk | `(651,)`, then `(64,16,1)` [ESTIMATE] |

- **Profile anchor.** Short path, GB300 at 1500 MHz SM / 3996 MHz memory, 128 threads per CTA and 8192 B dynamic shared, no local spill sectors. Median `stall_long_sb` was 3.555 stalled warps per issue-active reading [MEASURED, job 1795758007]. Profile `FK_LB_WORKLOAD_SCOPE=wl0` for a same-case median at or below 4.45 [ESTIMATE, 1.25× measured median rounded up]. The band admits the preflight spread. A miss warrants inspecting the index-to-page dependency and other long-latency loads on that route.
- **Compiled footprint.** Representative seed target-10.0 and target-10.3 compile checks produced four-warps specializations, 59,392 B shared for the tiled producer, zero shared for the merging kernels, and zero TMEM for the checked specializations [MEASURED, offline compiler metadata]. Three producer CTAs per SM fit by shared memory alone [ESTIMATE, 228 KiB divided by 59,392 B rounded down]. Actual residency is also constrained by register allocation and launch limits. Weight staging uses a 16 × 32 BF16 face, or 1024 B of logical data [ESTIMATE, tile × dtype].

**D0.4 route-matched schedule evidence [MEASURED, locked GB300 card runner, 2026-11-27 06:00:48 UTC].** The run used the checked-in seed and the official inputs from the route table. The matching cubins and NCU readings are in `/tmp/rsi-d02-route-evidence.BqNq1LzD/` (`profile.log`, the per-route disassemblies and `lives.log`). The earlier whole-group correctness reading on the same kernel is job 1795758673.

| Workload | `stall_long_sb` | Allocated GPRs per thread (observation) | Local load / store sectors | First refill copy / last value MMA SASS offset |
|---|---:|---:|---:|---|
| wl1 | 1.78 | 204 | 0 / 0 | `0x45c0` / `0x4580` |
| wl2 | 2.15 | 204 | 0 / 0 | `0x3df0` / `0x4310` |
| wl19 | 2.11 | 206 | 0 / 0 | `0x4740` / `0x4840` |
| wl41 | 1.70 | 206 | 0 / 0 | `0x4290` / `0x4840` |

- **Waits and resource bounds.** The JIT reports `num_stages=3`, four warps, 56,576 B dynamic shared and zero TMEM on these routes [MEASURED, matched GB300 launches and compiler metadata]. The lowering uses one cache slot and one page-ID slot per consumer layout. The prime waits for the first tile's ID groups. The loop-head wait joins the current content and positional payload groups and the next tile's ID groups. The exit wait drains all pending async copies. All three sites use a zero-pending-group wait (`DEPBAR.LE SB0, 0x0`), with CTA synchronization for shared handoffs and register dependencies for MMA consumers [MEASURED, matched TTGIR and SASS]. The SM100 cross-compile reproduces the schedule and the live-set caps below [MEASURED, offline]. At the measured launch footprint, allowing an extra 1024 B per CTA for cubin-reported shared allocation, the B200 upper bound is four CTAs by shared memory and two by registers [ESTIMATE, §5 limits divided by per-CTA use]. This requires shared-memory opt-in. Official B200 performance remains to be measured.

| Segment | wl1 | wl2 | wl19 | wl41 |
|---|---:|---:|---:|---:|
| Prime | 132 | 117 | 120 | 118 |
| Join and score | 87 | 69 | 70 | 67 |
| Normalize and pack | 78 | 59 | 74 | 58 |
| Value | 122 | 117 | 113 | 119 |
| Refill | 89 | 110 | 92 | 111 |
| Drain and store | 95 | 76 | 79 | 72 |

The caps are live 32-bit non-output-accumulator GPR words per thread [MEASURED, per-instruction cubin live ranges]. The steady-state counts exclude the 64 live FP32 output words identified by the value MMA's disjoint accumulator fragments. Prime and drain use the observed total live GPR count as a conservative cap because the output fragment is initialized or dismantled within those segments.

- **Ranked M0 hypotheses [ESTIMATE].** Short inputs favor a single launch because the split path adds a launch and a partial round trip. Multi-chunk inputs favor the tiled producer and merge because they expose more CTAs and share each gathered cache tile among heads. The largest listed workspace is 10,749,312 bytes of payload, or up to roughly 21.5 MB written plus read if every reserved slot were used. At peak B200 bandwidth that volume corresponds to 2.69 µs if it all reaches HBM [ESTIMATE]. Actual active slots and intra-call cache reuse determine realized traffic. Compare matched routes and verify both hypotheses with the locked GB300 runner and then the official B200 result. Missing launch structure, split/merge correctness failures, spills or a B200 ceiling breach falsify the proposed build.
- **Timing anchors.** B200 `T_b=0.3967456894 ms` device geomean [MEASURED, `arch_baseline.json` and board rows]. The configured target `0.0008546855 ms` is the rounded geomean of the card's published `t_sol_ms` values, approximately 0.2154% of measured `T_b` [ESTIMATE, configured target ratio]. That comparison uses the same device timing basis. The recorded public leader is June at 0.994987 official SOL [MEASURED, `prior/baseline-b200.json`, submission 104749]. The archived standalone submission timed 1 of 47 and has no verified group score [MEASURED, submission 106238]. The new M0 tree has yet to receive a full-group timing or official SOL reading.
