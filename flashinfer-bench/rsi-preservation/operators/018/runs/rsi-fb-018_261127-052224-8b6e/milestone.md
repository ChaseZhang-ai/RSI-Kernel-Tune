# Paged MLA decode milestone

## 0. Problem statement and target

- Operator: batched single-query multi-head latent attention over paged compressed KV and position-key caches. The fixed workload group is listed in the Worked Example.
- Timing reference: SOL-ExecBench board baseline `T_b` from `arch_baseline.json`, at 0.3967456894 ms [MEASURED] for the B200 group geomean in the `cupti_kernel_span` device window. The configured stop threshold is approximately 464.20× faster [ESTIMATE, baseline divided by configured threshold].
- Correctness reference: the eager FP32 math in `eval/leaderboard/problem.json`, executed by the frozen `eval/bench.py` and judged by `eval/leaderboard.py`.
- Architecture basis: the starting `kernel.py` matches the supplied `prior/submission.py`. The locked GB300 preflight in §2 measures one route of that seed. `eval/ncu_run.py` is the card's NCU entry.
- Hardware and compiler profiles: use the local GB300 for comparative measurements and the pinned B200 profile for official evaluation. The target profile lists 8 TB/s peak HBM bandwidth and the B200 target is SM100. The runtime selects its device-specific target. Record stock Triton SM100 cross-compilation as a compatibility check and validate on the official fbtriton profile.

target_ms: 0.0008546855
target_window: device

The value above is the driver's recorded stop threshold for the full group.

## 1. Problem contract (Math Spec)

Let `B` be the number of rows, `H` the query head count, `D_c` and `D_p` the cache feature widths, `P) the number of allocated pages, `S_p` the page size fixed by the card, and `T` the number of listed pages.

| Tensor | Shape | Type and layout |
|---|---|---|
| `q_nope`, `q_pe` | `[B,H,D_c]`, `[B,H,D_p]` | BF16, contiguous feature axis |
| `ckv_cache`, `kpe_cache` | `[P,S_p,D_c]`, `[P,S_p,D_p]` | BF16, page-major with contiguous features |
| `kv_indptr`, `kv_indices` | `[B+1]`, `[T]` | Contiguous int32 CSR offsets and page IDs. The last offset is `T`. |
| `sm_scale` | Scalar | FP32 attention scale supplied by the caller |
| `output`, `lse` | `[B,H,D_c]`, `[B,H]` | Preallocated contiguous BF16 and FP32 destinations |

- Entry contract: `run(q_nope, q_pe, ckv_cache, kpe_cache, kv_indptr, kv_indices, sm_scale, output, lse)`.
- For row `b`, take its half-open CSR range from `kv_indptr`. At each position `j` in that range, `p_j = kv_indices[j]`. Write `c_j` and `k_j` for the compressed and position-key vectors on page `p_j`. The compressed vector is also the value.
- For head `h`, let `s_j = sm_scale · (⟨q_nope[b,h], c_j⟩ + ⟨q_pe[b,h], k_j⟩)` and `Z = Σ_j exp(s_j)`. Then `output[b,h] = Σ_j exp(s_j) c_j / Z` rounded to BF16 and `lse[b,h] = ln(Z) / ln(2)` in FP32, since the output statistic uses `log₂ Z = ln(Z)/ln(2)`.
- Empty rows produce a zero output vector and negative-infinity LSE. CSR ordering and repeated page IDs preserve their contribution multiplicity. Check offsets, tail masks, empty rows, and LSE units when diagnosing a mismatch.

## 2. Decision DAG + phase order

- M0 → `D0.1` split-path data flow and tiling → `D0.2` direct routes and dispatch → `M0-gate`.
- M0 goal: qualify the seed's complete architecture at the public entry. Establish the producer-to-merge ABI first, then cover the routes that write the same destinations directly.
- `arch_baseline.json` supplies board timing and has no kernel counters. The seed preflight observed the scalar route with a single kernel per call, one block per head, 128 threads per block, and median `stall_long_sb = 3.465` [MEASURED, job 1795757074, locked GB300, card representative]. Split and direct-tensor launch counts below derive from the seed dispatcher. The preflight provides neither their NCU baseline nor a per-decision performance result.

## 3. Decision details

### M0 — Architecture and first runnable delivery

#### D0.1 Split-KV producer and merge contract

- Action: Qualify the existing split-KV producer and merge as one ordered destination-passing route, with one all-head tile per row chunk and FP32 stable-softmax state.
- Purpose: Share each gathered compressed-cache tile across heads and score/value products, and expose chunk-level parallelism while preserving exact row ownership.
- Trigger condition: Start here on the empty status ledger. Use the split-path fixture in the Worked Example to exercise both kernels through `run`.
- Cost: Per-slot global numerator and statistics storage, query rereads across chunks, and a separate merge launch. CTA state carries the query tile, the current cache tile and the running output and statistics.
- Depends on: none.
- [VERIFY: correctness] Write `notes/m0_split_handoff.py` and submit it with `PROBE_REQUEST`. Exercise a partial last chunk and a ragged row boundary. Perturb a listed page exclusive to one row, synchronize, and check the affected and unaffected rows against the definition or a deterministic fixture. Record the GPU job and fixture under this decision. The installed seed can satisfy the contract directly once verified.
- [GATHER: serial] The current tile's CSR index batch supplies addresses for both cache loads. Rows within the tile issue in parallel. The source supplies no explicit cross-tile index lookahead. Independent work in resident warps or CTAs can cover the load dependency when available [ESTIMATE].
- [SYNC: none] Cooperative Triton CTA execution and producer-to-merge stream order. [PHASE: none] No separately scheduled consumer warpgroups.

##### Split handoff ledger

For chunk length `C`, the workspace has `B + floor(T/C)` slots. Row `b` starts at slot `b + floor(kv_indptr[b]/C)` and owns `ceil(row_length/C)` readable slots. Slack slots are outside the merge read set. Numerators are relative to their slot's base-2 score maximum.

| Intermediate | Producer and storage | Allocation, initialization and consumer |
|---|---|---|
| Unnormalized value sum | Producer stores `[slot,head,feature]` in global workspace. FP32 in the single-row split regime and BF16 in the multi-row split regime. | Host allocates. The producer writes all live fields with ordinary stores. The merge reads just the live slots on the same stream, accumulates in FP32 and writes each output feature once. |
| Maximum and denominator | Producer stores an FP32 `[slot,2H]` face with maxima followed by sums. Scores use base-2 units with the scalar conversion folded into the supplied scale on the host. | Host allocates. The producer writes live slots and the merge reads them after the producer on the same stream. Merge rescales the numerator and denominator to the same maximum. Exactly one feature partition per row/head writes LSE. |

The producer and merge need no workspace zero-fill. An empty row owns no readable slots and the merge writes its defined empty result. Reading a slack slot or a wrong row, or finding an unwritten destination, falsifies the handoff.

##### CTA resource topology

- The producer keeps a query tile for the life of its chunk and streams the two cache operands in token tiles. The same compressed-cache tile feeds both the score and value products. Use the seed's cooperative CTA geometry and BF16 dot operands with FP32 accumulators. The merge owns its output feature partition and streams chunk statistics and partials.
- Intermediate consumption-path ledger for a direct MMA-produced A operand: none. Content and position scores share the FP32 score accumulator. The value dot consumes the new probability operand formed by scalar max/exp arithmetic and BF16 conversion. Logical orientation for both scores and probabilities is head by token. The seed does not establish a physical fragment alias or explicit shared exchange for probabilities.
- Application-owned shared buffer inventory: empty. Triton owns any lowering scratch for dot layout and reductions. Its access atoms and physical residency outside the profiled scalar path are unmeasured.

| Segment | Dependency and live set |
|---|---|
| Gather and score | Current-tile indices precede page loads, and those loads feed the current score products. Keep one logical query tile and one token tile of input fragments plus addressing state and FP32 accumulators. The position-key fragment ends at its score product. |
| Softmax and value | Current scores precede their row statistics and probability conversion. Keep the compressed tile, current probability tile and running FP32 state. Release the full FP32 probability fragment after conversion and the compressed tile after its value product. |
| Merge | Keep one feature accumulator and row statistics while streaming one batch of slot partials. Retire each batch before advancing. |

These are source-level dependencies. The seed introduces no explicit producer wait or warm-up tile. Compiler stage and register assignments start at the seed defaults. If local-memory traffic is observed, check first for duplicate compressed tiles, then for converted fragments kept beyond their consumer. Report unresolved pressure with its measured footprint so meta can assess the contract.

#### D0.2 Direct routes and dispatch

- Action: Qualify the seed's single-launch scalar and unsplit tensor routes under the same destination ABI, using the dispatch predicates in the Worked Example.
- Purpose: Avoid split scratch and the merge launch where the direct regimes apply.
- Trigger condition: Once the split handoff self-check has passed, exercise both direct regimes through the public entry and compare their route selection and destination ownership with the Worked Example.
- Cost: The scalar path gathers independently per head. The unsplit tensor path holds an all-head CTA's statistics and output state until the row ends, limiting parallelism to that CTA on the direct tensor workload.
- Depends on: ⇐ D0.1.
- [VERIFY: ncu-direct] Observe one launch per direct call with the seed CTA decomposition. The scalar CTA owns one head and reduces in FP32. The direct tensor CTA shares the split producer's per-tile data flow and FP32 accumulation, and writes the final destinations itself.
- [GATHER: serial] Current index loads feed the same tile's compressed-cache and position-key addresses. Independent heads on the scalar route and independent warp work within the tensor route are the available cover [ESTIMATE]. [SYNC: none] [PHASE: none]

#### M0 Gate — `M0-gate`

- [ ] **Prerequisite:** obtain a whole-machine smoke certificate on the delivery tree. Build `notes/m0_smoke.py` using the card's `load_problem`, `workload_views`, `gen_inputs`, and `allocate_outputs` helpers. For every listed real-shape workload in the Worked Example smoke table, call `run` and synchronize CUDA. Every delivered kernel must lower and complete its launch. Submit through `PROBE_REQUEST` and record `PROBE PASS max_diff=n/a` after all cases finish. Numerical comparisons belong to the other gate checks.
- [ ] **Correctness** [VERIFY: correctness]: the frozen full-group board judge passes for both destinations. Confirm split-path continuity with the D0.1 page perturbation check on the delivery tree, including the expected row and an unaffected row. Restore full workload scope for the separate gate submission.
- [ ] **Architecture and mechanism-verification line** [VERIFY: ncu-direct]: trace a warmed call on each smoke route. `kernel_count = 1` for each direct route and `kernel_count = 2` for split routes, with a producer followed by a merge. This catches an extra staging, zeroing or merge launch, and a missing split stage. The scalar route should match the seed's measured grid and block geometry in §2. The other route counts and launch geometry are seed-derived [ESTIMATE] as specified in the Worked Example. When automatic NCU is off, use a GPU activity trace of the same calls with setup outside the trace for the launch count and order.
- [ ] **Gather mechanism-verification line** [VERIFY: ncu-direct]: on the locked local preflight route, median `stall_long_sb ≤ 4.33125` [ESTIMATE, 1.25× the seed median in §2]. Use the unchanged card NCU entry in a scoped probe if the automatic hook is off. This band allows run-to-run variation and catches a material increase in exposed index-to-cache latency. The other routes and B200 require their own measured anchors for any stall band.

This gate closes on smoke, architecture, mechanism and correctness. Record the full-group device geomean against §0 as a baseline for the next diagnosis.

| Ruling | Record and action |
|---|---|
| PASS | Record the line and its [MEASURED] job evidence once. |
| N/A | Remove a line found at runtime to be structurally inapplicable and record why. |
| DEFERRED | Require measured reference reachability at the same resource envelope, measured local non-response with a mechanism explanation, and a named later gate with a falsifiable receiving decision. Correctness and structural completion stay binary. M0 is the only planned gate here. |
| INFEASIBLE | At the last structural gate, close any outstanding line or supply a metric-by-metric reference comparison for the meta diagnosis. A line the reference meets within the same envelope does not establish infeasibility. |

## 4. Known dead ends

The student ledger is empty. The iteration-zero exit records missing guidance and supplies no measured failed optimization.

## 5. Global correctness / performance gate

- Judge both outputs under the frozen SOL-ExecBench rule. The configured finite-element bound is `|err| ≤ 0.01 + 0.01·|ref|`, with at least 99% matched per output [MEASURED, frozen evaluator defaults]. The judge allows matching negative infinities, and checks NaNs, nonmatching infinities and all-zero results against a nonzero reference.
- Compare the full-group geomean in the declared device window with §0. Use the official B200 card for the score and record local compiler and clock provenance with development evidence.

| Symptom | Check |
|---|---|
| Wrong or constant split outputs | Check slot ownership, producer writes, same-stream ordering, maximum units, and the merge's live-slot count. |
| Correct output with wrong LSE | Check scale conversion, maximum and denominator rescaling, and single ownership of the LSE store. |
| Excess `stall_long_sb` on the profiled route | Inspect index load and cache address dependencies and repeated gathers. Report tensor, memory, and barrier counters as attribution evidence on the same shape if available. |
| Local-memory traffic on the tensor route | Inspect fragment lifetime and duplicated cache operands using the D0.1 live-set ledger. |

## 6. Rules

- Freeze the signature, math contract and resource topology at M0. Follow the DAG. Use the current `kernel.py`, the supplied `prior/`, the frozen harness and `hw_kb/triton/sm100/` as permitted by the student environment. Prior code reuse requires license permission. Preserve the installed seed where it satisfies the contract. The implementation body, oracle sources and other branches are outside the milestone's disclosure boundary. Public material supplies mechanisms in original wording only, with GPU certification for KB entries. The driver rejects forbidden reads and frozen-harness changes.
- Choose delivery granularity within the DAG. Submit the gate under its own decision ID. Build steps receive compile/probe self-checks and NEUTRAL bookkeeping; after green, every delivery receives a measurement or a same-tree evidence reuse. Mark observations [MEASURED] with their source, and expectations [ESTIMATE] with their basis.
- Above-noise regressions outside a declared companion group require refinement or revert. Leave differences around the template's ±1% [ESTIMATE] noise floor unranked. For bundles, join IDs with `+`, record shared resource knobs, and attribute a failure to the composite entry. A retry of that composite requires changed preconditions.
- Mount high-risk launch mechanisms individually with a smoke after each. If the same bundle FAILs whole-machine twice in a row, unbundle and probe its components separately. Any temporary conservative form taken under that trigger is logged with `[PLACEHOLDER: decision → real form]` and cleared with `[RESTORED: decision]` before gate submission.
- Tightness rules (template §B):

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

- An INFEASIBLE stop goes through meta diagnosis after a metric-by-metric reference comparison, with BLOCKED reachability and a counter-proof that the floor exceeds 1.20× the target [ESTIMATE, policy cutoff]. The current diagnosis is OPEN. Stop and plateau decisions belong to the driver.

## Worked Example

The immutable group in `eval/leaderboard/problem.json` has 47 workloads with `H=16`, `D_c=512`, `D_p=64`, `S_p=1`, `P=989669` and `len(kv_indptr)=B+1` [MEASURED, frozen card metadata]. In the table, totals are `T` in workload order.

| Workloads | `B` | `T` [MEASURED, frozen card metadata] |
|---|---:|---|
| wl0–wl14 | 1 | 8, 108, 208, 308, 408, 508, 608, 708, 808, 2708, 1908, 1008, 2408, 1108, 1208 |
| wl15–wl30 | 16 | 2757, 1857, 3557, 4357, 7257, 8057, 5057, 9657, 5857, 10857, 6657, 12857, 457, 14857, 17257, 8857 |
| wl31–wl46 | 64 | 27545, 30745, 33945, 37145, 40345, 44845, 48045, 51245, 54445, 57645, 75145, 9945, 62345, 16345, 22745, 68745 |

| Dispatch in order | Starting geometry and ABI [ESTIMATE, transcribed from the installed seed] | Real-shape smoke |
|---|---|---|
| `B=1, T≤16` | One CTA per head. Token extent rounds `max(T,1)` up to a power of two. | wl0. Preflight observed 16 blocks × 128 threads [MEASURED, job 1795757074]. |
| `B=1, 16<T≤128` | One all-head CTA with 4 warps, a 32-token tile and direct destination stores. | wl1 |
| Other shapes, `B=1` | All-head 4-warp producer, 32-token tile, `C=64`, FP32 numerators, merge feature width 128. | wl2 |
| `B>1, T<9000` | All-head 4-warp producer, 32-token tile, `C=64`, BF16 numerators, merge feature width 512. | wl19 (also the D0.1 first fixture) |
| `B>1, T≥9000` | All-head 4-warp producer, 32-token tile, `C=128`, BF16 numerators, merge feature width 512. | wl22 and wl41 |

The split producer grid has one CTA per allocated slot. The merge grid has one CTA per row, head and feature partition, with a slot reduction tile of 8 [ESTIMATE, installed seed]. For wl19, the seed ABI gives 129 allocated slots and 256 merge CTAs [ESTIMATE, from the row count, token count, chunk length and output partition].
