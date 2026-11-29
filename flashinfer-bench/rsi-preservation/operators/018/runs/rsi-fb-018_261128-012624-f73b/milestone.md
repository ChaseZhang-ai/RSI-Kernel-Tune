# rsi-fb-018 milestone

## 0. Problem statement and target

- Batched multi-head latent-attention decode over the card's CSR-indexed paged KV cache. The read-only workload table and eager correctness reference are in `eval/leaderboard/problem.json`. The frozen destination-passing boundary is in `window.toml`.
- [MEASURED, `arch_baseline.json`] The declared scoring reference is the official B200 geomean of the card's `T_b`, **0.39674568938812643 ms** in the device window. The definition's eager reference supplies correctness. The architecture seed is the existing `kernel.py` matching submission **107617** by SHA-256.
- [MEASURED, `prior/B200_CAMPAIGN.json`] Submission **107617** is the full-coverage seed at **0.942347 SOL** with **47/47** workloads timed. The official leader and campaign goal is **0.994987 SOL** at full coverage. Use completed official B200 results to rank and promote candidates.
- [ESTIMATE, `task/task.toml` and the card's `T_SOL` values] The configured RSI stop line is the card's geometric mean of theoretical SOL times. The effective equivalence ratio is the measured reference divided by this fixed stop line.
- Target NVIDIA B200 SM100/SM100a. Build and replay locally on GB300 SM103. Apply the B200 envelope in `prior/HARDWARE.md` to local builds, launches and subsequent sweeps.

target_ms: 0.0008546855
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type |
|---|---|---|
| `q_nope`, `q_pe` | `[batch, heads, content_dim]`, `[batch, heads, position_dim]` | BF16 |
| `ckv_cache`, `kpe_cache` | `[pages, page_size, content_dim]`, `[pages, page_size, position_dim]` | BF16 |
| `kv_indptr`, `kv_indices` | `[batch + 1]`, `[total_indices]` | int32 |
| `sm_scale` | scalar | FP32 |
| `output`, `lse` | `[batch, heads, content_dim]`, `[batch, heads]` | BF16, FP32 |

- For each row, the CSR interval selects the page sequence in `kv_indices`. For each head, the score of a selected page is `sm_scale × (dot(q_nope, ckv) + dot(q_pe, kpe))`. The output is the softmax-weighted sum of the selected compressed-cache values. LSE is `log(sum(exp(score))) / log(2)`, per head.
- An empty CSR row gives zero output and negative-infinity LSE. The card's tensor shapes, layout, scale, output dtypes and integrity checks govern every replay.

## 2. Decision DAG + phase order

| Phase | Delivery | Closing gate |
|---|---|---|
| M0 | D0.1 certifies the existing full-coverage seed as the runnable foundation | M0-gate |
| M1 | D1.1 certifies the BF16 split producer's issue order and live-set budget as a pair | M1-gate |

Independent B200 speed trials require a green M0-gate and a later named decision. Prioritize new trials using the completed B200 workload evidence and the distinct mechanisms in `recent_rsi_variants`.

## 3. Decision details

### M0 — certify the existing foundation

#### D0.1 Bring up the full-coverage seed and replay the official failures

- **Action** — Preserve the existing seed's direct decode and split-KV/merge routes, and certify the exported source on the precise card inputs for the two official failures in the Worked Example.
- **Purpose** — Establish a runnable comparator and distinguish target lowering, launch/resource and output failures before independent speed trials. [MEASURED, official B200 submissions in `prior/B200_CAMPAIGN.json`] Latest completed **107813** reported **0.921197 SOL** and the best incomplete **107429** reported **0.921771 SOL**, each with **46/47** timed and a different `RUNTIME_ERROR`. The seed timed both.
- **Trigger condition** — Start here when the lineage has no recorded runnable milestone. Replay the seed first. Replay each corresponding failed revision on the same inputs if its exact source hash is available in the permitted campaign inputs. The grader supplied no error detail, so keep the underlying cause open until a run isolates it.
- **Cost** — Separate cross-compilation, launch and numeric checks. The split route carries per-slot partial vectors and max/sum statistics plus a merge launch. Account for that workspace alongside inputs, outputs and the reference.
- **Depends on** — none.

**Algorithm contract.** The shortest direct route owns one head per CTA. The tiled direct and split routes keep the query heads with the consuming CTA and stream masked, indirectly addressed KV tiles. Split CTAs own disjoint row-local chunks. The merge combines valid slots in the same base-two domain using each slot's peak and denominator. Statistics and accumulators are FP32. Partial-vector storage is FP32 for the single-row split route and BF16 for the multi-row split route. The tiled value product consumes BF16 weights. The direct routes write the destination tensors without a split workspace. The Worked Example records the seed's starting parameters.

**Hardware contract.** [MEASURED, local Triton offline SM100a cross-compile of the seed's multi-row long specialization] The main tiled route uses BF16-input, FP32-accumulating `mma.sync`. The query and cache operand buffers, CSR index staging and weight exchange are compiler-managed. Keep accumulator and max/sum state in the CTA across its KV tiles. The producer-to-merge workspace is global, with one writer per live slot and the merge submitted after the producer on the same stream. Check the actual resource metadata under the stricter B200 residency limits. The stage counts in the Worked Example are starting values.

- [SYNC: none] Fused CTA work uses compiler-managed copies and synchronization with uniform CTA roles. The producer-to-merge handoff occurs between launches on the same stream.
- [PHASE: none] The seed has no separately staggered same-role consumer warpgroups.
- [GATHER: prefetched] [MEASURED, aligned offline SM100a compile of the long split producer] Index issue order puts the masked batch for the next tile ahead of the following wait and dependent cache fill. The loop consumes the current cache tile before using the ready index batch to form the next cache addresses. [GATHER: serial] The shortest direct route and single-tile body resolve the indices for their tile before gathering. Their CTA lanes gather in parallel within the tile.

| MMA intermediate and consumer | Orientation | Path and falsification |
|---|---|---|
| Score accumulator through FP32 softmax and BF16 conversion to the value MMA A operand | Heads × KV in both the score result and the consumer A operand | [SOURCE: smem] [MEASURED, aligned offline SM100a long-producer compile] The converted weights land in a shared exchange via a matrix store and are reloaded into the MMA A fragment. The observed conversion changes the fragment layout. Revisit the ruling if a target build demonstrates a lane-local view and a spill-free register path. |

**Exact-input replay.** Use the card's saved CSR arrays for both UUIDs and its standard generation for the other inputs. Record the shape, dtype, strides and pointer alignment class, CSR row lengths and tail masks, the launch sequence with synchronization, and the selected specialization and resource metadata. Cross-compile the active specializations for SM100a and check the BF16 instruction path. Use official B200 records for SM100 runtime evidence and local GB300 for new synchronized launch and numeric probes. Compare both outputs with the seed and the card reference on the same inputs using the existing judge. For a scoped local correctness diagnostic, set `FK_LB_WORKLOAD_SCOPE` to the card name and use `eval/bench.py --mode correctness`. Keep the full gate unscoped. If a replay reproduces a runtime error, isolate the first failing launch and follow the card's sanitizer triage. If the failed revision is unavailable or the error does not reproduce, record that outcome and retain the seed as comparator.

#### M0-gate — mandatory Gate

- [ ] **Entry prerequisite** — Record a passing whole-machine smoke probe on the delivered tree. Execute and synchronize each seed route on real card shapes, including both exact failure fixtures, and verify that its active specializations compile for SM100a.
- [ ] **Correctness [VERIFY: correctness]** — Run the unscoped card gate. Every workload passes the existing output, LSE and integrity checks. Record the two scoped seed comparisons as replay evidence.
- [ ] **Mechanism-verification line [VERIFY: correctness]** — On both exact-CSR replays, the trace shows the split producer followed by the merge, with the slot and merge grids in the Worked Example [ESTIMATE, seed launch geometry and card inputs]. Verify that the merge consumes only valid row-local slots and that both outputs match the eager reference. A launch, slot, data-flow or target-resource mismatch blocks closure.
- [ ] **Indirect-feed mechanism-verification line [VERIFY: correctness]** — Verify the saved indices and masks used by the gather by replaying both fixtures and checking the outputs against the card reference. Keep the offline SM100a index issue order with the report. The active loop has no reference `stall_long_sb` reading. Use the exact-input probe for feed conformance. If same-workload target NCU measurements become available, compare `stall_long_sb` with the reference as a latency diagnostic.

Gate rulings apply per line. **PASS** records one line with [MEASURED, job] evidence. **DEFERRED** requires a same-envelope reference pass, measured local non-response with a mechanism explanation, and a named later receiving gate. **N/A** removes a line found structurally inapplicable at runtime. **INFEASIBLE** follows §6. Correctness and structural completion are mandatory. Resolve every deferred line by the last gate.

### M1 — certify the split producer schedule

#### D1.1 Pair the BF16 split producer's issue order and live-set budget

- **Action** — Certify the issue order and per-segment register live set together for the BF16 split producer's multi-tile loop.
- **Purpose** — Preserve the overlap between current-tile value MMA and next-tile cache refill without extending the lifetime of their operands. [MEASURED, official B200 campaign] Submission **107617** reached **0.942347 SOL**, with **47/47** workloads timed, against the **0.994987** leader. Use its lowered producer as the comparator for both failure fixtures in the Worked Example.
- **Trigger condition** — After M0-gate passes, run the paired check on the long split route where the loop carries both a staged KV tile and a lookahead index batch. [ESTIMATE, candidate from the measured seed topology] Use the paired contract to evaluate producer schedule changes on this route, with both the issue relations and live-set caps as acceptance criteria.
- **Cost** — The overlap makes current BF16 value operands, next-tile refill addresses and row state live together with the resident FP32 output accumulator. Check per-segment GPR liveness, spills and the B200 residency limit. If the working set exceeds its cap, shorten the lifetime of refill-only address temporaries first, then shorten operand fragment lifetimes within the same issue window. A persistent overage or spill falsifies conformance and goes back to meta.
- **Depends on** — ⇐ D0.1.

- [GATHER: prefetched] **Index issue order** — Stage the current KV tile and the next tile's index batch before the loop wait. The refill reads those staged indices after that wait. The next index issue follows the refill and supplies the subsequent round's lookahead.
- [EXPR: A=`tl.load`, `tl.dot`, `num_stages`; B=`ttg.async_copy_global_to_local`, `ttg.async_commit_group`, `ttg.async_wait`; C=-] [MEASURED, exact-input SM100a lowering probe in Worked Example] Triton expresses the loads, products and pipeline launch setting at the source surface. The lowered copy groups and waits expose the tile dependencies. Use the final SASS to establish instruction order.

**Paired issue-order and live-set contract** [MEASURED, seed SM100a lowering and GPR live ranges in Worked Example]. Round `i` consumes KV tile `i`. Shared tiles and index batches supply the register fragments listed below. The Worked Example gives each segment's live GPR cap after excluding the live FP32 output accumulator.

| Segment | Wait target and work issued while a chain is pending | Coexisting fragments and scalars |
|---|---|---|
| Query and slot setup | Resolve slot ownership and stage both query operands in shared memory before the first index batch. | CSR and slot temporaries, query load/store vectors, shared-address temporaries and masks. |
| Initial index batch | Issue the first tile's masked index batch in the prologue. Start accumulator initialization and prepare addressing before the copy wait. That wait targets the first tile's indices, issued in the same prologue. The CTA handoff precedes reading the indices. | Index-copy addresses and masks, slot and loop state, live query staging state and the output words already initialized. |
| Prologue prefill | Gather the first content and positional KV tile. Issue the masked index batch for the following tile while those copies are pending. Finish accumulator initialization and prepare loop masks and operand addresses before the first consumer wait. | First-tile page IDs and refill addresses, following-tile index addressing, query/cache shared addresses and row state. |
| Score MMA | For round `i`, wait for KV tile `i` and indices for tile `i+1`. Both were issued in the previous round or in the prologue on entry. Load the current query and KV fragments after the CTA handoff. Overlap operand loads with content HMMA, including the first positional operand loads during the tail of the content chain. Positional HMMA consumes the same tile's content result through register dependencies. | Current query and KV operand fragments, the FP32 score fragment, running row state, masks and address state. |
| Softmax and weight exchange | Apply masking and row reductions to round `i`'s score after the last dependent HMMA. The row exchanges and BF16 weight handoff wait on current-round CTA producers. Rescale the resident output while preparing the packed weights. Each BF16 conversion ends its FP32 weight pair's lifetime after the pair has contributed to the local row sum. | FP32 scores or weights, row max/sum and decay, reduction scratch values and the packed BF16 weights during conversion. |
| Value MMA and overlapping refill | Reload round `i`'s BF16 weights from shared and issue its value HMMA. Ready indices for tile `i+1` feed address formation around and between the value beats. Release the old cache buffer after current-tile shared reads complete, then issue content refill copies for tile `i+1` while value HMMA still issues against resident operands. | BF16 weight and value fragments for tile `i`, next-tile page IDs and refill temporaries, and running row state. The FP32 weight fragment has ended. |
| Refill tail and lookahead | Finish content and positional refill for tile `i+1`. Issue masked indices for tile `i+2` while the refill is pending. Both feed the copy wait in the following round. | Updated row state, next KV and lookahead index addresses and masks. Current value operands are released after their final HMMA reads. |
| Drain and split write | At loop exit, drain outstanding copy groups from the final round. Packing that round's output accumulator starts before the drain and continues into the partial write. | Remaining FP32 output words, packed BF16 partials, row statistics and final store addresses. |

#### M1-gate — mandatory Gate

- [ ] **Correctness [VERIFY: correctness]** — Require the unscoped card pass, including output, LSE and integrity, and reuse the M0 replay fixtures for the producer check.
- [ ] **Producer schedule and live-set mechanism-verification line [VERIFY: correctness]** — Require a scoped lowering probe verdict on both fixtures. Check the prologue, each wait's tile and issuing round, next-tile content refill interleaved with the current value HMMA, and per-segment non-output-accumulator GPR peaks within the measured Worked Example caps. Check that FP32 weights are dead at the value reload, the producer is spill-free and the launch fits the B200 envelope. Attach the SASS and live-range readings to the report. A missing overlap, wrong wait target or over-budget segment fails the probe. Use same-workload target `tensor_pct` as a diagnostic when available.
- [ ] **Performance** — Record the full-card device-window geomean under §5 against the **0.39674568938812643 ms** scoring reference [MEASURED, `arch_baseline.json`]. Use completed official B200 results at full coverage to rank any producer variant against the seed.

## 4. Known dead ends

- Current-run ledger is empty. The official failures in the Worked Example motivate replay. Their causes remain open.

## 5. Global correctness / performance gate

- Use the card's eager reference and unchanged per-workload tolerances. Check both destination tensors, including negative-infinity LSE for empty rows.
- Measure the full card with its single-call, L2-flushed CUPTI kernel-span protocol. The RSI stop comparison uses the full-group device-time geomean and §0's threshold. M0 closes on correctness and mechanism evidence. Official B200 promotion uses full coverage and the official SOL score.
- Any failed replay, out-of-envelope launch or mismatch in the split-to-merge flow requires attribution before M0 closes. GB300 timing is diagnostic.

## 6. Rules

- Commit the gate as a separate acceptance row. Delivery granularity is free. Before green, use local build checks and the smoke probe, with build-only commits recorded as NEUTRAL. After green, measure each delivered tree and cite the job. Preserve the best confirmed full B200 artifact and use official full B200 evidence for promotion.
- Install any new high-risk runtime mechanism one at a time and smoke-test each mount. If the same bundle fails twice in a row, unbundle it and follow the policy's failure-triggered placeholder and restoration ledger. Identify bundled decisions and shared budgets in the ledger.
- Label measured facts with their source and expectations with [ESTIMATE] plus the derivation. Freeze the M0 interface and resource topology at closure. Apply the B200 limits in `prior/HARDWARE.md`, including the `FK_TARGET_SMS` cap for SM-count-dependent scheduling and the full HBM budget. Use device properties at runtime.
- Use the current branch, card and harness, supplied `prior/` inputs, and the permitted Triton KB and DSL sources. Reuse existing source only when the license permits it. The seed already exists in the tree and is checked by hash. Other branches, the oracle and equivalent protected sources are forbidden. Public material may inform mechanism descriptions. Copying online code into the milestone, KB or probes invalidates the change. Certify KB mechanisms under the KB GPU rules.
- For **INFEASIBLE**, give a metric-by-metric reference comparison and a reachability counter-proof before meta issues the driver stop. Current evidence leaves reachability open.

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can
> be estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

- [MEASURED, frozen card and saved tensor headers] The 47 workloads use 16 query heads, content width 512, positional width 64 and page size 1. The workload table in `eval/leaderboard/problem.json` covers batch sizes 1, 16 and 64. Both replay cases below use batch 64, 989,669 cache pages and an int32 indptr of length 65.
- [MEASURED, seed SHA-256] `6188a4876296420fd9bf3afa10789fce3ffb4ab3d0b0e8c5e98f6ead8f5e8c12`.

| Replay case and UUID | KV indices | Official B200 evidence [MEASURED, `prior/B200_CAMPAIGN.json`] | Expected seed launch and split workspace [ESTIMATE] |
|---|---:|---|---|
| `wl46` · `1c3743b9-d48e-453a-a023-9b52b1b73989` | 68,745 | 107813 `RUNTIME_ERROR`. Timed on 107617. | 601 producer CTAs, merge grid (64, 16, 1), 9,923,712 bytes |
| `wl37` · `f4367b30-b3e2-4e11-8554-e10602245b1d` | 48,045 | 107429 `RUNTIME_ERROR`. Timed on 107617. | 439 producer CTAs, merge grid (64, 16, 1), 7,248,768 bytes |

- [ESTIMATE, seed-derived parameters] Tiny direct uses batch 1 and up to 16 indices. Tiled direct uses batch 1 and up to 128 indices. The tiled routes use a 32-page KV tile and four warps, with three stages as the split starting value. Split chunks are 32 pages for batch 1 through 1,024 indices, 64 for other batch-1 splits or multi-row totals below 9,000, and 128 otherwise. Single-row one-pass merge starts with 64 output columns and one stage when its padded split count is 8, 16, 32 or 64. Streaming merge starts with eight split slots per tile, 128 columns for a single row or 512 for multi-row, and three stages. Merge uses four warps.
- [ESTIMATE, launch and scratch derivation] Both replays select 128-page chunks and the multi-row streaming merge. Producer slots are `batch + floor(total_indices / 128)`. The split workspace is `slots × heads × (content_dim × sizeof(BF16) + 2 × sizeof(FP32))`, excluding allocator overhead and the card's input, output and reference allocations.
- [MEASURED, local offline Triton 3.6 SM100a build with 16-byte pointer divisibility] The replay producer specialization reported 56,576 bytes of shared memory, zero TMEM columns and BF16 `mma.sync`. [ESTIMATE, B200 budget] That shared allocation needs opt-in and permits at most four CTAs per SM by shared capacity. Check registers, thread limits and allocation granularity for effective residency. A compiler error or a bound violation falsifies SM100 compatibility. The prior official seed run supplies the SM100 launch evidence.

- [MEASURED, seed smoke job 1795829905 and exact-input SM100a lowering probe] `wl37` and `wl46` select the same aligned `_decode` specialization. The local exact-input replays launched on GB300 and supplied the signatures for offline Triton 3.6 SM100a builds. The two cubins were byte-identical. The probe reported `PROBE PASS` on the copy/wait and BF16 MMA footprint. The compiled launch uses `num_stages=3`. Its prologue prewarms KV tile 0 and the indices for tile 1 after the initial tile-0 index wait. The prologue, loop head and exit use `DEPBAR.LE SB0, 0x0` at offsets `0x1420`, `0x2c60` and `0x58a0`. The first next-tile content copy inside the value HMMA span issues at `0x4290`, before the final value HMMA at `0x4840`. The seed uses 206 allocated GPRs per thread, 57,600 total shared bytes per CTA and zero local bytes, with no local load/store instructions. [ESTIMATE, B200 register allocation and shared capacity] Registers limit this starting build to two resident CTAs per SM.
- [MEASURED, SM100a `nvdisasm` GPR live ranges on the shared producer binary] Each cap is the peak occupied 32-bit GPR words per thread after subtracting only the live FP32 output-accumulator words. Count transient score accumulators, weights, packed output and address temporaries against the cap. Predicate and uniform registers are outside this GPR count. The output accumulator occupies 64 words at steady state, with words counted as they are initialized in the prologue and released during the split write.

| Segment | Seed SASS offset interval [MEASURED] | Peak live GPRs [MEASURED] | Non-output-accumulator cap [MEASURED] |
|---|---|---:|---:|
| Query and slot setup | `0x0000–0x0f20` | 118 | 118 |
| Initial index batch | `0x0f30–0x1410` | 82 | 82 |
| Prologue prefill | `0x1420–0x2c50` | 111 | 70 |
| Score MMA | `0x2c60–0x3390` | 131 | 67 |
| Softmax and weight exchange | `0x33a0–0x3ea0` | 122 | 58 |
| Value MMA and overlapping refill | `0x3eb0–0x4840` | 183 | 119 |
| Refill tail and lookahead | `0x4850–0x5850` | 124 | 60 |
| Drain and split write | `0x5860–0x6300` | 72 | 54 |
