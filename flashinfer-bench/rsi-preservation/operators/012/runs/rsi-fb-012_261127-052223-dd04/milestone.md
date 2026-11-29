# rsi-fb-012 milestone

## 0. Problem statement and target

- Implement paged grouped-query attention decode. Each batch row supplies one query per query head and a device-resident interval of KV page IDs. Return the attention output and base-two log-sum-exp through the frozen destination-passing entry `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. The frozen definition and official workload group are in `eval/leaderboard/problem.json`.
- [MEASURED] The configured architecture reference is the B200 SOL-ExecBench scoring baseline, with a device-window geomean of **0.16180530406483898 ms** in `arch_baseline.json`. The card uses a cold-cache, single-call CUPTI kernel span. The eager definition supplies correctness values.
- Preserve the configured driver stop line from the diagnosis. Reachability is open because a measured floor is unavailable.

target_ms: 0.0008217786
target_window: device

| Role | Hardware and toolchain from `prior/HARDWARE.md` |
|---|---|
| Development | [MEASURED] GB300, SM103, 152 SMs, PyTorch 2.10.0 and stock Triton 3.6.0. The local job verifies the 1500 MHz graphics and 3996 MHz memory locks. |
| Official grading | B200, SM100/SM100a, 148 SMs, PyTorch 2.9.0 and fbtriton 3.7.1. Query device capability and SM count for any resource-sensitive launch choice. Deliver portable Triton source with an SM100-compatible route. |

## 1. Problem contract (Math Spec)

| Symbol | Meaning |
|---|---|
| `B, Hq, Hkv, D` | Batch rows, query heads, KV heads, and head dimension. `G = Hq / Hkv` is the query-head group size. |
| `P, I` | Cache page count and length of the page-index list. A page contributes a single token. |
| `q, k_cache, v_cache` | BF16 query `[B, Hq, D]` and BF16 caches `[P, page_size, Hkv, D]`. |
| `kv_indptr, kv_indices, sm_scale` | Int32 offsets `[B + 1]`, int32 page IDs `[I]`, and FP32 scale. Offsets delimit consecutive row intervals and end at `I`. |
| `output, lse` | BF16 `[B, Hq, D]` and FP32 `[B, Hq]`, written in place. |

- For row `b` and query head `h`, let `g = floor(h / G)`. Over the entries `t` of that row's offset interval, let `p_t = kv_indices[t]` and `x_t = sm_scale · dot(q[b,h,:], k_cache[p_t,0,g,:])`. Preserve repeated page IDs and the row boundaries.
- `output[b,h,:]` is the BF16 rounding of the weighted sum of `v_cache[p_t,0,g,:]` with weights `exp(x_t) / sum_j exp(x_j)`. `lse[b,h] = log(sum_t exp(x_t)) / log(2)`. An empty row yields a zero output and negative-infinite LSE. An empty batch has no destinations to write.

## 2. Decision DAG + phase order

| Phase | Prerequisite order | Closing row |
|---|---|---|
| M0 | D0.1 → D0.2 → D0.3 → {D0.4, D0.5}. Establish the split handoff before checking the final device routes. | M0-gate |

- Reference evidence comes from `arch_baseline.json`. Its B200 timing record has no architecture-reference NCU signature. [MEASURED, job 1795757010] The local launch preflight establishes that a seed specialization starts under NCU. The run has no scored student iteration or comparable reference stall or wavefront baseline. M0 uses launch geometry derived from the contract and a GPU correctness probe for the mechanism checks.
- Architecture basis is the compact direct and split/merge dataflow in the staged `prior/submission.py`. Its archived B200 result in `prior/baseline-b200.json` reports incomplete coverage, including runtime errors on the seed's Gluon path. Use public Triton language operations for M0. The stock Triton compile observations below qualify seed lowerings on both targets. The official B200 profile still needs a runtime reading.

## 3. Decision details

### M0 architecture and first runnable version

#### D0.1 Destination and numeric contract

- Action — Freeze the DPS entry and adopt base-two FP32 logits and statistics. Fold `log2(e)` into the scale once at the call boundary. Use stable per-head maxima, FP32 denominators and value accumulators, and BF16 destination stores.
- Purpose — Preserve the card's base-two LSE and make direct results and split partials obey the same normalization.
- Trigger condition — Every call. In the split matrix route only, cast unnormalized probabilities to BF16 at the value-multiply operand boundary. Keep the denominator from the FP32 probabilities. Empty rows and masked tiles contribute zero numerator and denominator, and empty rows produce negative-infinite LSE.
- Cost — FP32 statistics and the vector accumulator consume registers. BF16 operand rounding is subject to the frozen judge.
- Depends on — none.
- [VERIFY: correctness] Check both outputs with the frozen judge and cover the empty-row contract in the mechanism probe.

#### D0.2 Routing, partial-state ABI, and merge

- Action — Route compact single-row calls to the direct path and the remaining nonempty batches to a split producer and a separate same-stream merge. Assign each split producer work unit to one row-local KV tile and one KV head group. Assign one merge CTA per row and query head.
- Purpose — Avoid intermediate traffic on compact calls and expose independent KV tiles on longer or batched calls. The merge combines only the row-local partials its producers wrote.
- Trigger condition — Choose the route and tile from host-visible shape metadata using the Worked Example. For row `r`, the first slot is `floor(kv_indptr[r] / T) + r`, where `T` is the KV tile width. Capacity is `floor(I / T) + B`. The row's live prefix has length `ceil(row_length / T)`. Adjacent bases are separated by at least that live length, so padding slots can remain unwritten. Resolve slot ownership from device offsets.
- Cost — The split path allocates `capacity × Hq × stride` FP32 elements and pays a producer launch and a merge launch. After resolving row ownership, the producer skips padding slots before query, page-list, cache or scratch access.
- Depends on — ⇐ D0.1.
- [VERIFY: correctness] Probe live-record ownership and the merge's ability to ignore padding and empty rows.

| Intermediate | Producer and storage | Allocation and initialization | Consumer and ordering |
|---|---|---|---|
| `(A[D], m, l)` for each live `(slot, head)` | A contiguous FP32 record from the split CTA. `A` is the unnormalized value numerator about local base-two maximum `m`, and `l` is the FP32 denominator about the same maximum. Fields are in the order shown. | Call-local scratch on the input device. The producer writes all live fields with ordinary stores. Padding can remain uninitialized. | The next launch on the same stream loads only live records. The merge rescales `A` and `l` to the merged maximum `M` using weights `2^(m−M)`, then writes `A_merged/l_merged` and `M + log2(l_merged)` for nonempty rows. |

#### D0.3 Tile-batched page gather

- Action — Load the valid page IDs for the whole current tile as a batch, then use that batch for both K and V. Mask rows outside the offset interval before dereferencing their page IDs, and mask tail entries in the score reduction.
- Purpose — Expose independent page ID loads and share address formation across the two operands without a row-serial index-to-cache-load chain.
- Trigger condition — [ESTIMATE] [GATHER: prefetched] for K and V on both routes. Issue order is row bounds, then the current tile's masked index batch, then its dependent K/V loads. The gather for each tile waits only on its own IDs. These CTAs have a single supply/compute role and no empty-buffer wait or pipeline prologue.
- Cost — One tile of page IDs and address state is live through its dependent loads. Split CTAs can share the gathered data across query heads within the group.
- Depends on — ⇐ D0.1 D0.2.
- [VERIFY: correctness] Use a GPU probe with non-affine, repeated page IDs and a poisoned invalid tail. Record the compiled index-load grouping as report evidence.
- [VERIFY: ncu-direct] Where a compatible reference signature becomes available, compare `stall_long_sb` for the same gather path and workload against the [ESTIMATE] policy band of measured reference × 1.25. The current reference has no such reading. Collect any observed stalls for diagnosis and use the GPU probe for M0 acceptance.

#### D0.4 Direct compact CTA

- Action — Use one CTA per query head with a power-of-two tile covering the row. Keep the query and per-head reduction state CTA-local and use FP32 SIMT reductions for the score and value contractions.
- Purpose — Produce both destinations with one launch and no partial-state workspace. Use the same public Triton route on SM103 and SM100.
- Trigger condition — Compact route in the Worked Example, including a single row with no IDs.
- Cost — Heads in a group may reread K/V. The live working set is one row tile per CTA. Release K after the score reduction and release the probability and V tiles after the weighted sum. The compiler owns any CTA reduction exchange.
- Depends on — ⇐ D0.1 D0.2 D0.3.
- [VERIFY: ncu-direct] Check the direct launch count and CTA ownership on compact workload representatives.

#### D0.5 Grouped split CTA and consumer layout

- Action — Compute the score dot as query-head by token and the value dot as query-head by feature, using BF16 operands and FP32 matrix accumulators. Share each gathered KV tile across the live heads of its group. Keep one KV tile per CTA; use one program role through both contractions. [SYNC: none] [PHASE: none]
- Purpose — Reuse K/V across query heads and use the seed's portable warp-level matrix lowering class for large calls.
- Trigger condition — Split route in the Worked Example. The matrix M dimension pads the group up to the warp MMA tile; only live heads write partials. [MEASURED] Stock Triton 3.6.0 compile-only checks of the seed's split configurations on SM100 and SM103 emitted BF16 `mma.sync` and a shared-memory allocation/load around the probability layout conversion.
- Cost — [ESTIMATE] The shared probability face has `sizeof(BF16) × padded_heads × T` logical bytes. Additional compiler-owned exchanges serve input fragments and CTA reductions. Keep at most one Q, K and V tile and one index batch live before score completion. During softmax retain the score tile, V and row statistics; during the value dot retain the converted probability face, V, the statistics and the value accumulator. End the FP32 score/probability live range at conversion. Use compiler register allocation, and investigate spills by shortening live ranges and removing duplicate materializations. Issue order is gather → score completion → softmax and conversion → value completion → record store. Each consumer uses the current CTA's own tile.
- Depends on — ⇐ D0.1 D0.2 D0.3.
- [VERIFY: correctness] Use the compiled producer's layout report and the GPU partial-state probe to check the probability consumer and the stored accumulator.

| Intermediate and consumer | Actual orientation | Consumer operand | Ruling, access atoms, and falsification |
|---|---|---|---|
| Split probability tile from score MMA and softmax into the value MMA | Query-head by token | A, query-head by token | [SOURCE: smem] Same logical orientation with a layout exchange. The seed lowering provides evidence for the shared transfer between accumulator ownership and A fragment ownership. [INFERRED] Compiler ownership of the exchange and a shared store → matrix/shared load; probe the actual lowering with TTGIR/PTX and report SASS if available. Disjoint coordinates across the value-operand mapping or an additional probability round trip falsify the planned transfer. A proven bijective register-only mapping would falsify the need for the shared face and goes to meta for a contract ruling. |

The shared-memory inventory at the algorithm boundary is the CTA-local probability layout exchange endorsed by this row. Q/V input rearrangements and CTA reduction temporaries are compiler-owned. The direct and merge paths have no MMA-to-MMA intermediates. There is no explicit cross-role supply buffer or async wait-depth contract.

### M0 Gate

- **Whole-machine smoke prerequisite.** Use the driver probe on the delivery tree to lower and complete each real direct, producer and merge specialization at a matching card shape. Use the Worked Example to cover the dispatch branches and the frozen inputs to cover their distinct compiled tile shapes. Report completion as `PROBE PASS max_diff=n/a` after synchronization. Submit `M0-gate` as its own row after the smoke certificate.
- **Correctness.** [VERIFY: correctness] The frozen judge passes both outputs on every workload in the official group under §5. The split output must respond to a changed live V value. The focused probe below tests that continuity explicitly.
- **Architecture conformance.** [VERIFY: ncu-direct] [ESTIMATE] Per call, the compact route has one kernel launch and the split route has two ordered launches. These counts follow from D0.2. Inspect a per-call launch trace in a driver probe when the automatic NCU lane is disabled. Check that the direct grid owns `Hq` heads and the split grids cover `capacity × Hkv` producer work slots and `B × Hq` destination heads.
- **Mechanism-verification line.** [VERIFY: correctness] [ESTIMATE] The frozen math predicts the scratch and final outputs for a split row spanning a full tile plus a partial tile. Run the delivered producer and merge with a probe-owned scratch buffer prefilled with poison, using repeated/non-affine page IDs and an empty row. Compare each live record's `m`, `l`, and `A` with the tile formula at the declared precision, and check the final outputs against the frozen definition. Perturb V on a page used only by the final tile and show the corresponding live numerator and final output change while its `m` and `l` and unrelated rows stay fixed. Check that the empty row remains zero/negative-infinite. Exercise the same page-ID dependency in a compact direct case. The expected result comes from the definition's row-wise reference and the partial-state identity, since the timed reference has no scratch or gather signature. A failure falsifies the gather, tile ownership or handoff even if the card time is favorable.

| Ruling | Admission and record |
|---|---|
| PASS | Record the criterion and its [MEASURED, job] evidence in one line. |
| N/A | Remove a line only if a structural inapplicability first surfaces at runtime. |
| DEFERRED | Requires a comparable measured reference in the same resource envelope, measured nonresponse to local levers with a mechanism explanation, and a named later receiving gate with a falsifiable lever. Correctness and structural completion are rigid. M0 has no receiving gate in this patch. |
| INFEASIBLE | Apply §6's measured reference comparison and reachability rule. At the final structural gate each deferred line must close or get a final INFEASIBLE ruling. |

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No student trial has been scored. | — | — |

## 5. Global correctness / performance gate

- Use `eval/leaderboard.py` and the frozen workload overrides in `eval/leaderboard/problem.json`. The card requires a matched fraction of 0.99 for each output with an elementwise bound of `0.01 + 0.01 × abs(reference)`. These are frozen judge constants from `SOL_TOLERANCE_DEFAULTS`. Matched negative infinities are allowed. NaNs, unmatched infinities, and all-zero results against nonzero reference outputs fail the card's sanity checks.
- Log the complete group's device-window geomean with the timing basis and workload count against the [MEASURED] B200 reference in §0. M0 closes on smoke, structural conformance, mechanism evidence and correctness; its reported time sets the first scored reading. Anchor the driver stop condition to the separate §0 target.
- For a split mechanism miss, test row ownership and the live-record span, producer stores and merge masks before investigating roundoff. For a gather regression, use long-scoreboard stalls where observable and inspect the index batch and dependent issue chain. For local-memory spills, revisit the segmented live sets in D0.5. If shared-memory traffic is collected, excess bank conflicts point to layout or swizzle, while excess wavefronts with clean conflicts point to scalarization, repeated transfers, or unexpected staging.
- Build on the locked local device and cross-compile the delivered specializations for SM100. Official B200 validation uses its pinned compiler profile and the complete frozen group.

## 6. Rules

- Follow the DAG top-down. The entry signature and resource topology freeze at M0. The starting launch settings are recorded in the Worked Example. Any later tuning requires a decision in the graph. M0 remains part of the milestone.
- Deliver one decision or a bundle per commit. Use `+` between bundled IDs and record shared tile, register, shared-memory or synchronization budgets. A revert applies to the whole bundle; retry independently unless its preconditions changed.
- Before first green, delivery commits are NEUTRAL and get a compile plus a focused GPU self-check. Mount high-risk launch features one at a time and smoke each mount. The closing gate always gets its own row. After first green, measure each new delivery once and revert clear regressions beyond the harness noise tolerance, except declared intermediate companion steps. A notes-only gate can reuse a KEEP for the same tree. A successful post-green delivery marked `[CLOSES: M0-gate]` can supply the separate gate row.
- If the same bundle fails twice in a row, unbundle it and isolate the failure with a smaller delivery. Any temporary conservative substitution starts with `[PLACEHOLDER: D<x>.<y> → <real form>]`. Record its restoration as `[RESTORED: D<x>.<y>]` and clear the ledger before submitting the gate.
- Mark measured readings `[MEASURED, job]` and hypotheses or analytic budgets `[ESTIMATE]` with their basis. Treat frozen judge constants, source parameters and device specifications as sourced facts. A structural or mechanism miss prevents closing the gate even when end-to-end correctness or timing passes.
- Read the current workspace's `kernel.py`, frozen card and evaluation files, the milestone, local Triton package interfaces, and the Triton hardware KB. Use staged `prior/` within the harness's provenance rules. Its seed source has an unknown license in `prior/SOURCES.json` and supplies architectural evidence. Do not copy its source from the prior archive without permission. Reference/oracle source, equivalent upstream implementations, other branches, and out-of-workspace implementations of the operator are excluded. Online material allowed by the harness may inform mechanisms in your own words. Copied online code, judge changes, or a kernel implementation body in the milestone void the delivery.
- INFEASIBLE requires a metric-by-metric comparison with the reference and a measured reachability counter-proof. A reference that meets the metric in the same envelope rules out an INFEASIBLE claim based on that metric. Only meta's diagnosis can stop the loop on a BLOCKED floor above target × 1.20, as specified by policy.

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

- Frozen card: `Hq=32`, `Hkv=4`, `G=8`, `D=128`, page size `1`, and 48 workloads with `B ∈ {1,16,64}`. The scalar scale values and cache sizes are those of the workload records.
- [ESTIMATE] Direct routing selects `B=1` and `I≤128`, using the archive's compact/long boundary. Take `next_power_of_two(max(1,I))` tokens per CTA and start at one warp for `I≤4` and four warps otherwise. The one-warp setting comes from the seed's tiny route. The four-warp direct compact route is the authoring choice to replace the seed's private Gluon path with public Triton SIMT reductions on both targets.
- [ESTIMATE] Split settings start at the archived public-Triton values. Use a padded head tile of 16, all 128 features, and a logical BF16 matrix atom of `16×8×16` (M/N/K), observed in the seed compiler check. The record stride is 136 FP32 elements, of which 130 are live. The merge uses four warps and a maximum batch width of 32 slots, rounded down when the launch-wide tile bound needs fewer slots.

| Route predicate, after the empty-batch and compact cases | KV tile `T` | Producer warps | Real-shape smoke example from the card |
|---|---:|---:|---|
| `B=1` | 32 | 4 | `wl3` |
| `1<B≤16` and `I<256B` | 32 | 2 | `wl32` |
| `1<B≤16` and `I≥256B` | 128 | 8 | `wl33` |
| `B>16` | 128 | 4 | `wl31` |

- Compact smoke examples are `wl7` for the tiny CTA and `wl9` for the largest compact tile in the group. Include the route's masked empty-row case in the focused probe.
- [MEASURED] Stock Triton 3.6.0 compiled the seed's public direct reduction at token tiles 4 and 128 with the listed warp settings, all four split producer configurations and representative merge widths on SM100 and SM103. The split producer compiler-reported shared allocation was 12,288 bytes at `T=32` and 36,864 bytes at `T=128` for these configurations. These are compile observations of the staged seed.
- [ESTIMATE] For `wl3`, `B=1` and `I=141` give five allocated slots and five live partial tiles at `T=32`. The producer launches 20 CTAs and the merge launches 32. The last tile contains 13 live IDs. This arithmetic supplies a concrete prediction for the split footprint check.
