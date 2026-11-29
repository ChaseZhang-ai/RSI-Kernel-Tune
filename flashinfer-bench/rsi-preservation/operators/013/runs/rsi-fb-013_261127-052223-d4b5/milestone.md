# rsi-fb-013 milestone

## 0. Problem statement and target

target_ms: 0.0011229168
target_window: device

- Operator scope is batched grouped-query decode over paged K/V, for the complete workload group in `eval/leaderboard/problem.json`. Shapes and launch parameters are in the Worked Example.
- [MEASURED] The architecture timing reference is the board's B200 SOL-ExecBench `T_b` group geomean of **0.11801623728505178 ms** from `arch_baseline.json`, with `cupti_kernel_span` as the device-window basis. The frozen card's definition reference supplies the numerical judge. The configured device-window stop threshold above comes from the governor ledger and the run diagnosis.
- [MEASURED, job 1795757043] The locked GB300 preflight profiled a representative starter launch. It supplies local construction evidence. `arch_baseline.json` has no reference NCU signature, and the student ledger has no scored evaluation. Use the functional mechanism checks in M0 and report the local counters as advisory.
- Hardware and toolchains are specified in `prior/HARDWARE.md`. Develop on GB300 using the runtime device capability and SM count for device-sensitive choices. Cross-check the portable source for SM100 with stock Triton, and use the pinned B200 fbtriton profile and the complete official workload group for qualification.

## 1. Problem contract (Math Spec)

| Argument | Shape and layout | Type |
|---|---|---|
| `q` | `[B, Hq, D]`, feature dimension contiguous | BF16 |
| `k_cache`, `v_cache` | `[P, page_size, Hkv, D]`, feature dimension contiguous | BF16 |
| `kv_indptr`, `kv_indices` | Flat CSR offsets of length `B + 1`, and flat page IDs of length `L` | INT32 |
| `sm_scale` | Scalar softmax scale | FP32 |
| `output`, `lse` | Destination tensors `[B, Hq, D]` and `[B, Hq]` | BF16 and FP32 |

- Row `b` attends to the pages in the half-open interval from `kv_indptr[b]` to `kv_indptr[b+1]`. For the frozen single-token page layout, each page ID supplies the token at that page's sole offset. Query head `h` reads KV head `floor(h / (Hq / Hkv))`.
- With `s_t = sm_scale × dot(q[b,h], K_t)`, `output[b,h]` is the BF16 rounding of `Σ_t softmax(s)_t V_t`, and `lse[b,h] = ln(Σ_t exp(s_t)) / ln(2)`. An empty row writes an all-zero vector and negative infinity. Every destination element is written by the dispatched path.
- The frozen destination-passing interface is `run(q, k_cache, v_cache, kv_indptr, kv_indices, sm_scale, output, lse)`. `window.toml` defines the per-call inputs and outputs. Include all device launches required to produce both outputs in the device window.

## 2. Decision DAG + phase order

| Phase | Goal | Construction order | Closing row |
|---|---|---|---|
| M0 | Establish the paged-decode contract and qualify the starter topology across its direct and split routes. | Establish producer-to-merge continuity first. Build the numeric and dispatch contracts on that ABI, then verify the indirect feed, tile topology and merge completion. The `⇐` edges in §3 govern delivery. | `M0-gate`, submitted separately |

The topology decisions come from the supplied starting implementation, already present as `kernel.py`. Source-derived parameters in the Worked Example are starting specifications. A GPU reading certifies each runnable claim at the gate.

## 3. Decision details

### M0 algorithm contract

#### D0.1 Destination ownership and split handoff

- Action — Establish continuity through the preallocated destinations and the producer-to-merge ABI below.
- Purpose — Make scratch ownership, addressing and empty-slot semantics observable before qualifying either split route.
- Trigger condition — Every call exercises destination ownership, and each split dispatch exercises its producer-to-merge handoff.
- Cost — Split routes pay scratch allocation, one scratch write and read per live summary, and a merge launch. The direct route writes the destinations in its producer.
- Depends on — none.

[VERIFY: correctness] Use a GPU handoff probe on both split routes. Read the producer's real partial buffers before the merge and compare them with independently computed per-partition summaries. Change the values feeding one partition and verify that only its summary changes and that the final result responds as the merge identity predicts. Repeat with an empty partition and poison-filled scratch.

| Intermediate | Producer and row-major layout | Allocation and initialization | Consumer and ordering |
|---|---|---|---|
| Normalized partial output | Split decode, FP32 `[B, Hq, S, D]` for row splits or `[slots, Hq, D]` for packed chunks | Launch wrapper allocates device scratch. The producer owns and overwrites each slot read by the merge, including a zero vector for an empty slot. | Matching merge reads plain stores from its row's slots after producer visibility. |
| Partial base-2 LSE | Split decode, FP32 `[B, Hq, S]` or `[slots, Hq]`, with the same logical slot ownership | Launch wrapper allocates device scratch. The producer owns initialization, writing negative infinity for empty slots. | Matching merge reads plain stores with the same ordering. |

#### D0.2 Numeric representation and grouped heads

- Action — Freeze the base-2 summary domain and FP32 running state, with shared KV across query heads in each group tile.
- Purpose — Carry a stable softmax across token tiles and combine independently normalized splits without storing a score matrix.
- Trigger condition — Every nonempty row uses the base-2 domain. Tensor-core routes quantize the value-product probability operand to BF16. The tiny direct route uses FP32 reductions.
- Cost — The tensor-core routes carry a FP32 max, denominator and value accumulator per query row, plus the current tile's score and probability state. BF16 operand conversion introduces rounding before the value product.
- Depends on — ⇐ D0.1.

[VERIFY: correctness] Fold `log2(e)` into the supplied scale at launch. Use BF16 Q/K and probability/V operands in the corresponding dot products and accumulate in FP32. In the split ABI, if `u_i` and `ℓ_i` are a normalized vector and base-2 LSE, respectively, the merge weights it by `2^(ℓ_i−m)` with `m = max_i ℓ_i`, normalizes the weighted vector, and writes `m + log2(Σ_i 2^(ℓ_i−m))` to `lse`. Empty partitions have zero weight and an all-empty merge writes the empty-row outputs in §1. Check a non-default scale as well as the frozen group.

#### D0.3 Dispatch and token ownership

- Action — Dispatch from host-visible shapes to the tiny direct, grouped direct, row-split, or packed-chunk decode route using the Worked Example regimes.
- Purpose — Give short rows a direct path and assign sufficient independent token work to longer or uneven batches while preserving CSR boundaries.
- Trigger condition — Select the route from batch size and total index count. For a split route, the device reads each row's actual CSR bounds.
- Cost — Row splitting reserves scratch for the configured split count. Packed chunks reserve per-row slack so even empty rows have a slot, and their work mapping incurs device-side row lookup.
- Depends on — ⇐ D0.1.

[VERIFY: correctness] In the row-split route, the active split count is `ceil(row_length / minimum_chunk)` clamped to `[1, S]`. Each partition spans `ceil(row_length / active_splits)` tokens before clipping. In the packed route, a row owns the disjoint slot interval with endpoints `floor(indptr[b] / C) + b` and `floor(indptr[b+1] / C) + b + 1`. Clip each globally aligned chunk to its owning row. Probe exact coverage with a ragged row next to an empty row and a row ending on a chunk boundary.

### M0 hardware architecture

#### D0.4 Paged operand feed

- Action — Resolve the current token tile's page IDs once per work group and share the resolved addresses between the K and V gathers.
- Purpose — Preserve page semantics and amortize indirection across operands and grouped query rows.
- Trigger condition — Every valid token is indirect through `kv_indices`, including the tiny direct route and the tails of split or packed chunks.
- Cost — Gather issue depends on current-tile page IDs. The CTA batches independent IDs and gathers within the tile to expose memory-level parallelism, with reuse across K and V and the live query rows.
- Depends on — ⇐ D0.3.

[VERIFY: correctness] [GATHER: serial] At the source level the current tile's index/address resolution precedes its K and V consumption. There is no explicit independent next-tile index pipeline in this contract. Use a GPU probe of the production addressing path with non-monotone IDs, distinct K and V canaries, repeated IDs and a masked tail. Every valid gathered element must match its page, head and feature, with zero tail contribution. Record compiler schedule evidence as advisory when available.

#### D0.5 CTA tile, issue order and live state

- Action — Use CTA-owned grouped tensor-core tiles with stationary Q and online softmax state, and a warp-local reduction tile for the tiny direct route.
- Purpose — Reuse Q and grouped KV reads across the row span while keeping reductions and softmax scaling within the owning CTA.
- Trigger condition — The selected decode route determines tile, live rows and warp count in the Worked Example.
- Cost — Q plus FP32 row statistics and the value accumulator are resident across token tiles. Each in-flight operand tile contributes a K/V footprint and the score-to-probability transition contributes temporary live state.
- Depends on — ⇐ D0.2, D0.3, D0.4.

[VERIFY: correctness] [SYNC: none] [PHASE: none] CTAs are cooperative consumers without an explicit producer warpgroup or a second independently scheduled consumer warpgroup. The source establishes these dependencies [INFERRED, starter source]. The current tile supplies its own QK product. That score becomes the current row max, sum and converted probability operand for the same tile's value product. Carry only stationary Q and the rescaled FP32 state between tiles, with address and K/V temporaries scoped to the consuming tile. The probability conversion retires FP32 tile weights once the FP32 row sum is settled. Limit the logical non-accumulator live set to Q, current tile IDs/address state, the configured operand-stage tiles, and one active score/probability face. If spills appear, shorten temporary live ranges, then check operand staging against the starting depth and resource budget. Report persistent spill and the compiled resource output to meta for re-adjudication.

The intermediate consumption-path ledger has no direct MMA-accumulator reuse row. The QK accumulator undergoes nonlinear normalization and precision conversion before the resulting probabilities feed the value product. There is no explicit shared-memory exchange buffer in the starter source. Compiler-managed staging or layout conversion has an uncharacterized atom and wait schedule. Record compiled metadata as evidence and keep it separate from the logical lifetime contract.

#### D0.6 Merge completion and portability

- Action — Complete split routes with a row-owned merge over the matching FP32 summaries and preserve producer visibility on each supported runtime.
- Purpose — Avoid cross-row reduction and ensure each output pair is written after all its contributing summaries are ready.
- Trigger condition — Every split launch needs its matching merge. Use the starter's dependent-launch path for packed chunks where the target and compiler support it, and ordinary ordered same-stream launches when that feature is unavailable.
- Cost — Split merges read FP32 summaries and reduce across the row's slot axis. Packed rows carry a bounded merge working set across slot blocks. Ordinary launch ordering can reduce overlap.
- Depends on — ⇐ D0.1, D0.2, D0.3, D0.5.

[VERIFY: correctness] Check that the real merge consumes only the assigned summaries and writes both destinations for each row. Exercise the same-stream route and smoke the dependent-launch route where enabled. Report the exact target/compiler result for any compile or launch limitation.

### M0 Gate

- **Prerequisite — whole-machine smoke certificate.** Before submitting `M0-gate`, obtain a passing GPU smoke on the delivered tree. Every delivered kernel and active launch regime must lower at its real shape and complete its launch, with both split/merge routes and their target-specific ordering covered. Report the smoke with `PROBE PASS max_diff=n/a`. Numeric comparison belongs to the gate.
- **Correctness and continuity** [VERIFY: correctness] — The frozen card passes each workload for both outputs. The D0.1 GPU handoff probe passes on both split routes and confirms that the outputs respond to changed input. Empty-row and empty-partition behavior match §1 and D0.1.
- **Architecture conformance** [VERIFY: correctness] — Check the actual GPU launch trace against D0.3 and the Worked Example for each active route. A direct call launches one decode and no merge. A split call launches a producer and its matching merge. CTA grids and participating warp counts must match the tile ownership rules. A wrong grid or wrong scratch coverage fails the contract even when overall timing is favorable.
- **Mechanism-verification line** [VERIFY: correctness] — With no matching reference `stall_long_sb` value, use the D0.4 GPU gather probe as the acceptance observable. Require zero address/value mismatches against the known paged K/V input and zero contribution from invalid lanes [ESTIMATE, exact gather contract]. The nonidentity page map and distinct K/V canaries distinguish a working indirect feed from a contiguous, misrouted or unmasked load. Keep `stall_long_sb` advisory when available and investigate any probe miss before closing.
- Record PASS in one line per passing criterion and cite the GPU job [MEASURED]. Use DEFERRED only for a metric the reference meets within the same resource envelope, with measured non-response to local levers, a mechanism explanation, and a named later gate whose result can falsify the hypothesis. Correctness and structural completion are rigid. Mark an unexpectedly inapplicable runtime line `N/A (workload-structural)` and remove it. An unreachable line requires the §6 INFEASIBLE ruling. A final gate must give a final ruling on every outstanding line. M0 has no absolute latency acceptance line.

## 4. Known dead ends

The current trajectory is empty. Iteration zero exhausted at the missing milestone before any scored run. The separate starter archive `prior/baseline-b200.json` records missing timing activity for some collection workloads [MEASURED, archived submission 106082]. Treat a missing timing record as a measurement issue pending diagnosis. Distinguish it from a compile failure, a launch failure, or a measured numerical mismatch.

## 5. Global correctness / performance gate

- The frozen card's SOL check is authoritative. For each output and workload, the default finite-element error bound is `0.01 + 0.01 × |reference|` with a required matching fraction of `0.99` [MEASURED, frozen evaluator settings in `eval/leaderboard.py` and card overrides in `eval/leaderboard/problem.json`]. Matching negative infinities are allowed. The card's sanity and integrity checks also apply.
- Record the full group's device-window geomean using the timing basis in §0. Use the configured target to judge the completed run. Scoped probes, the local preflight and its individual kernel times do not stand in for the group measurement.
- For numerical failures, check row/page/head ownership, masked and empty partitions, then summary normalization and launch visibility. For resource regressions, inspect spill and the compiler's live set, then local shared-memory conflicts versus traffic volume. For slow gathers inspect long scoreboard stalls alongside the gather probe. If bank conflicts are high, examine compiler layout. If conflicts are clean but shared traffic is high, check repeated landing or staging. Capture any available counters with their target and job. Promote a quantitative comparison only with compatible reference evidence.

## 6. Rules

- Build decisions in dependency order. During construction use compile plus GPU contract probes and record intermediate commits as `NEUTRAL` before whole-machine correctness is established. Use a standalone gate row and the whole-machine smoke certificate first. Smoke each newly mounted launch-risk mechanism individually. After a bundle fails whole-machine twice, unbundle it, record the composite failure and change the retry premise before resubmitting. A temporary fallback under that failure trigger must carry `[PLACEHOLDER: decision → real form]` and be cleared with `[RESTORED: decision]` before the gate closes.
- Delivery granularity is free within the DAG. Bundle commits join their decision IDs with `+` and record shared resource budgets. One bundle has one verdict. After green, measure each new tree, retain correctness, and keep clear regressions out of the accepted lineage. A separate `notes/`-only gate row may reuse that tree's last KEEP reading.
- Freeze the destination signature and resource topology at M0. Treat the worked stage counts as starting values. Any later tuning needs a decision in the DAG with its own evidence. Keep all candidate numbers and readings labelled by provenance. A measured line cites the GPU job or archived reference reading. An estimate gives its source or derivation.
- Allowed inputs are the workspace starter and read-only harness, the run's supplied prior, published material under the harness policy, certified `hw_kb/` entries, and installed compiler/API sources. Keep sealed oracle paths and other run branches outside the student evidence. Keep online code out of the milestone, KB and probes, and reuse prior code only when its licence permits it. The supplied prior has unknown licence metadata, so the milestone uses its architectural decisions while the in-tree starter remains the existing implementation. Reject disallowed source access or copying per the harness.
- An INFEASIBLE request requires a metric-by-metric reference comparison and a reachability counter-proof. Provide it to meta for `cause_class: INFEASIBLE` only when reachability is BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, policy margin]. The driver owns the stop decision.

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

- [MEASURED, frozen card metadata] Page size is 1, `Hq = 32`, `Hkv = 8`, and `D = 128`. The GQA ratio is 4. The scored group is `wl0`–`wl47`, with `B ∈ {1, 16, 64}` and `L` from 2 to 58,966 total indices.
- [MEASURED, hardware profile and job 1795757043] Local GB300 is SM103-class with 152 SMs and locked 1500 MHz graphics and 3996 MHz memory. The official B200 is SM100-class with 148 SMs per `prior/HARDWARE.md`.
- [ESTIMATE, source-derived starting parameters] `N` is the token tile, `C` the packed chunk span, `S` the reserved row splits, and `G` the live query rows per decode CTA. Evaluate the table top-down using `B` and `L`; the compiler stage column is a starting value. For row splits, use the stated minimum token chunk in the active split calculation. The full head feature width is the QK reduction dimension and value-output width. Grouped tensor-core tiles have 16 physical query rows, masking down to `G`.

| Dispatch condition | Work ownership | Token tile and split | Decode warps, stages | Merge ownership |
|---|---|---|---|---|
| [ESTIMATE] `B = 1`, `L ≤ 4` | Tiny direct, one CTA per query head | `N = max(1, pow2ceil(L))` | 1 warp | Direct output |
| [ESTIMATE] `B = 1`, `L ≤ 128` | Grouped direct, `G = 2` | `N = max(16, pow2ceil(L))`, `S = 1` | 4 warps, 1 stage | Direct output |
| [ESTIMATE] `B = 1`, `L ≤ 512` | Row split, `G = 2` | `N = 64`, `S = 8`, minimum chunk 64 | 4 warps, 2 stages | 2 heads per CTA, 2 warps |
| [ESTIMATE] Other `B = 1` | Row split, `G = 4` | `N = 64`, `S = 12`, minimum chunk 32 | 4 warps, 2 stages | 2 heads per CTA, 2 warps |
| [ESTIMATE] `1 < B < 32`, `32B < L ≤ 281B` | Packed chunk, `G = 4` | `C = 64`, `N = 64` | 4 warps, 1 stage | 4 heads per CTA, 16 slots per merge block, 2 warps |
| [ESTIMATE] `1 < B < 32`, `281B < L ≤ 1024B` | Packed chunk, `G = 4` | `C = 128`, `N = 32` | 2 warps, 2 stages | Same packed merge |
| [ESTIMATE] `B ≥ 32` or remaining `1 < B < 32`, `L > 32B` | Packed chunk, `G = 4` | `C = 256`, `N = 64` | 4 warps, 2 stages | Same packed merge |
| [ESTIMATE] Remaining `B > 1` | Grouped direct, `G = 4` | `N = 128`, `S = 1` | 4 warps, 3 stages | Direct output |

- [ESTIMATE, launch counts from the starter topology] Tiny decode uses `Hq` CTAs. Grouped decode uses `B × (Hq/G) × S` CTAs. Packed decode uses `(floor(L/C) + B) × Hkv` CTAs. Row-split merge uses `B × Hq/2` CTAs, and packed merge uses `B × Hq/4` CTAs. With 32 threads per warp, the Worked Example warp counts give the corresponding launched block sizes.
- [MEASURED, job 1795757043] For `wl0` (`B = 1`, `L = 73`) the starter preflight reported grid `(16, 1, 1)`, block `(128, 1, 1)`, 40,960 bytes of dynamic shared memory per CTA and zero local-load/store sectors for the observed decode launch. Its counters describe that local launch only. Use `wl3` for tiny direct, `wl0` for grouped direct, `wl8` and `wl6` for row-split variants, and `wl18`, `wl20` and `wl32` for the three packed chunk configurations [ESTIMATE, frozen shapes evaluated against the dispatch table]. Smoke the remaining multi-row grouped-direct route with a CSR input satisfying its dispatch predicate [ESTIMATE, construction coverage].
