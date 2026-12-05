# 014_gqa_paged_prefill_causal_h32_kv4_d128_ps1 milestone

## 0. Problem statement and target

target_ms: 0.8024390242047663
target_window: device

Reproduce the board's device-window throughput or improve it. The threshold is ARCH_REF's group device geometric mean divided by the equivalence ratio of 1.0 [MEASURED, job unavailable; `arch_baseline.json`]. ARCH_REF is the board's scoring baseline T_b. The architecture source is the direct paged Triton seed. Its preserved copy and the supplied oracle are byte-identical. REF_BASELINE is that seed at **0.0117 ms** [MEASURED, job 1796497338, `ref_baseline.json`] and is the product comparison. The board timing archive has no compiled seed signature. Neither archive contains an NCU digest or a per-launch table. Use source and compiler artifacts for the architecture checks below and identify them as such.

The objective is official B200 rank #1 with complete frozen-group coverage. The driver threshold is already looser than the recorded seed. Judge improvements by per-workload SOL contribution and verify eligibility and rank against the official board. The group device geometric mean measures throughput parity and the board aggregates the arithmetic mean of per-workload SOL scores. The archived B200 v1.1 snapshot lists submission 62742 at 0.991061 [MEASURED, archived official board snapshot]. Use the official result to establish rank.

One timed invocation receives all seven definition inputs and produces both destinations. The student writes caller-supplied output and LSE. The reference has the same logical input/output boundary. The ledger has no priced asymmetry. Page-index work, any clearing and all attention work belong inside the invocation. Time with the locked CUPTI device protocol in `eval/bench.py` and `eval/leaderboard.py`. Use the eager definition in `eval/leaderboard/problem.json` as the correctness golden.

Hardware is NVIDIA B200, SM100. Hardware specifications give about 2.25 PFLOP/s dense BF16 tensor throughput and 7.7 TB/s HBM bandwidth for HGX B200, 64K 32-bit registers/SM, 255 registers/thread, 228 KiB shared/SM and 227 KiB shared/block. Use `hw_kb/triton/sm100/` for interface and probe patterns. [NVIDIA Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/01dyp27s6aj4e0483cs5goo15354m438.pdf), [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)

## 1. Problem contract (Math Spec)

Use the DPS signature `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Contiguous tensors use feature as the innermost axis. Shapes and constants are in the Worked Example.

| Tensor | Shape and type |
|---|---|
| Query | `[Q,Hq,D]`, BF16 |
| Key and value caches | `[P,page_size,Hkv,D]`, BF16 |
| Query and logical KV offsets | each `[B+1]`, int32 |
| Page IDs | `[K]`, int32, in logical KV order |
| Softmax scale | FP32 scalar |
| Output and LSE | `[Q,Hq,D]` BF16 and `[Q,Hq]` FP32 |

For a request with query length A and KV length C, local query i sees the first `clamp(i + 1 + C − A, 0, C)` logical keys. Each logical key resolves through the request's slice of page IDs. Its KV head for query head h is the integer quotient of h by `Hq/Hkv`. Score s is the dot of query and resolved key times the supplied scale. For a nonempty prefix, output is the softmax-weighted sum of resolved values and LSE is the base-two logarithm of the sum of natural exponentials of s. Equivalently LSE is natural log-sum-exp divided by ln(2). An empty prefix yields exact zero output and negative-infinite LSE. Repeated offsets denote empty requests and repeated or permuted page IDs retain their logical positions.

## 2. Decision DAG + phase order

- **M0 → first runnable direct paged architecture.** Freeze the DPS and numerical contract in D0.1, then regime and row ownership in D0.2. Mount direct feed in D0.3 and the SIMT and grouped paths in D0.4 and D0.5. Mount D0.6's two-contraction exchange and D0.7's schedule together or in dependency order. The paths share row ownership and the stable FP32 state contract. End with M0 Gate.
- **M1 → tune the existing launches and feeds.** Start with D1.1 on the long dense path, then D1.2 on its causal interior. D1.3 and D1.4 improve the empty-write and single-query costs independently. Price each strictly within the original ownership map and numerical contract. End with M1 Gate and the official score comparison. An exhausted graph short of the objective goes to meta diagnosis.

## 3. Decision details

### D0.1 — Destination and numerical contract

- **Action** — Deliver both destinations from CTA-local attention, with online base-two state on tiled paths and FP32 SIMT work on small paths. [VERIFY: correctness]
- **Purpose** — Avoid a temporary output or attention matrix and keep stable normalization and correct empty rows.
- **Trigger condition** — Every supported invocation.
- **Cost** — One FP32 running maximum and denominator per grouped query/head row plus FP32 output accumulators. Use BF16 inputs and FP32 accumulation in both tensor contractions. Convert weights to BF16 solely for the value dot. Keep FP32 weights for the denominator. With new max m, rescale the prior denominator and output numerator by exp2(old max − m) before adding the new contributions. Give an entirely masked row a finite subtraction origin and safe division while preserving negative-infinite LSE.
- **Depends on** — Definition and destination-passing window.

The log domain is settled here. Fold multiplication by log2(e) into the kernel's uniform scale once, keeping the runtime scale argument and the call boundary. Reject a natural-log intermediate ABI, a new host-folded scale input, materialized logits, contiguous KV packing and a split-K partial-state ABI. The source hands no intermediate across launches and the direct path requires no workspace. [ESTIMATE] Contract accounting from source `run`, `_sparse` and `_dense`.

### D0.2 — Dispatch and disjoint output ownership

- **Action** — Use the source's shape-only ordered dispatch and exactly one CTA owner per output element. [VERIFY: correctness]
- **Purpose** — Put active work on CTAs indexed by visible query/head or visible key ordinal on short histories and use streaming tiles on long histories. Clear invisible rows within the selected launch.
- **Trigger condition** — Use the ordered predicates and launch configuration in the Worked Example.
- **Cost** — One launch per nonempty call and zero for Q=0 [ESTIMATE, source `run`]. Sparse multi-request launches may contain ordinals with no matching query and clear CTAs with no owned rows. Dense request-padded slots may be empty.
- **Depends on** — ⇐ D0.1

For sparse active work, assign a logical KV ordinal to the query at the same distance from its request's end, using an upper-bound request lookup. Skip ordinals whose aligned query lies before that request's start. For the clear partition, synchronize ownership by the same mathematical cutoff used by active work. Use upper bounds on query starts for clear ownership, since equal starts can straddle empty requests. In the single-request specialization use count arithmetic. Dense query-tile ownership uses disjoint padded tile intervals, with request starts in tile units plus request ordinal, an upper-bound search on those starts and query stores masked by request end. Source `_request_for_tile`, `_request_parallel`, `_sparse` and `_dense`.

### D0.3 — Direct page feed

- **Action** — Load a vector of logical indices for the current tile and reuse its addresses for K and V. [GATHER: serial] [VERIFY: correctness]
- **Purpose** — Read only referenced cache rows and share K/V across query heads in a grouped CTA.
- **Trigger condition** — Any nonempty prefix. Single- and two-key paths gather only existing ordinals.
- **Cost** — One index-to-address dependency per tile on grouped paths. D is contiguous, with a cache stride of `Hkv × D` elements per physical page. Use the same masked address domain for page IDs and data. Store-side exclusivity follows D0.2.
- **Depends on** — ⇐ D0.1 D0.2

[ESTIMATE] Source issue order from `_short_single`, `_one_query`, `_two_keys`, `_sparse` and `_dense`. “Serial” describes the dependency across the index and payload operations. Lanes issue indices in parallel within a tile. Both payload streams can be issued once those indices arrive. Dense starts at same-trip issue with zero prologue beats. Sparse also has same-trip issue in the source. Compiler loop staging can move issue when it demonstrates actual lookahead. Short paths have no later beat and cover latency with independent head CTAs and the concurrent clear partition where present.

### D0.4 — Short and singleton SIMT work

- **Action** — Compute the small-prefix and single-query reductions entirely in FP32, sharing K/V within the sparse one- and two-key specialization. [VERIFY: correctness]
- **Purpose** — Avoid tensor-tile padding and online-loop overhead at short prefixes while keeping LSE well-defined even when a sole value determines output.
- **Trigger condition** — Standalone short or single-query dispatch, or a sparse active CTA with prefix at most two [ESTIMATE, source predicate].
- **Cost** — The standalone head CTAs may reread the same physical cache row for multiple heads. The sparse small-prefix branch pays one FP32 score per selected key per head. A one-key result can store V directly and still computes the score for LSE.
- **Depends on** — ⇐ D0.1 D0.2 D0.3

Use the head and clear launch map in the Worked Example. The single-query reduction spans the power-of-two padded key range with padding masked. Use max-shifted FP32 weights for any nontrivial softmax. Source `_short_single`, `_one_query`, `_two_keys`.

### D0.5 — Grouped tensor tiles and stationary query

- **Action** — Flatten query position and in-group head into the dot's row axis, keep the query stationary and stream the key axis. Use cooperative `tl.dot` on BF16 operands with FP32 results. [VERIFY: correctness]
- **Purpose** — Amortize page address arithmetic, cache reads and work assignment across query heads and dense query positions.
- **Trigger condition** — Sparse prefix above the SIMT shortcut or a dense dispatch.
- **Cost** — Sparse pads the row axis, dense pads the request tail, and a full dot tile charges padded lanes and keys. Dense bounds the loop by the largest visible prefix among the tile's real rows, capped by the request KV count. Apply both the block bound and the per-row causal bound.
- **Depends on** — ⇐ D0.1 D0.2 D0.3 | ⊗ D0.6 D0.7

Source `_sparse` and `_dense`, with constructor and launch values in the Worked Example. Query and output state are owned by the CTA. Lowering assigns cooperating warps without a dedicated KV producer or independent consumer warpgroup. [SYNC: none] [PHASE: none].

### D0.6 — Probability exchange and operand supply

- **Action** — Feed the second dot by packing the first dot’s max-shifted probability weights into the reference lowering's CTA-local operand path. [VERIFY: none]
- **Purpose** — Preserve the per-head probability order, avoid global traffic and end the upstream precision live range at the handoff.
- **Trigger condition** — Each grouped tensor tile from D0.5.
- **Cost** — The sparse probability exchange occupies one BF16 tile. The dense compiler path lands the BF16 tile in tensor operand storage. Compiler resource accounting and reference lowering details are in the Worked Example.
- **Depends on** — ⇐ D0.1 D0.5 | ⊗ D0.5 D0.7

| Intermediate → consumer | Actual accumulator ownership → required A orientation | Verdict and basis | Write → read access family | Falsification |
|---|---|---|---|---|
| Sparse probabilities → value dot | Query/head rows × keys → same logical orientation | [SOURCE: smem] The reference warp distribution and A-fragment distribution differ. The SM100 compilation of `_sparse` at its FP32-to-BF16 cast and value dot has a shared round trip, even though the logical axes match. | Sparse probability exchange uses STSM matrix store → LDSM matrix load into register A. | If lane-ownership evidence establishes a pure view and a matched GPU test passes numerics and improves time without spills, send the evidence to meta to re-rule the path. |
| Dense probabilities → value dot | Query/head rows × keys → same logical orientation | The same tile is packed into compiler-managed tensor memory, as shown by the dense SM100 lowering at the BF16 cast and value dot. This compiled path is outside the RS/shared pair. | Tensor-memory tile store → direct tensor-memory A operand. | If a compatible lowering changes the path, compile and smoke both consumers and price it before a topology amendment. |

The sparse probability row endorses the only explicit MMA-to-MMA shared exchange. Compiler scratch for input feeding and reductions is accounted separately. The dense Q, K and V faces use ordinary global loads and compiler shared stores feeding the MMA descriptors. K uses a transposed descriptor view. Sparse Q and V use lowered shared operand staging with matrix loads, and sparse K uses a compiler layout conversion. These are input staging paths. The source declares no explicit exchange storage or copy intrinsics, so access-family attribution above is offline compiler evidence [ESTIMATE], with no claim about the banked reference's dynamic wavefronts. The student supplies BF16 dot operands and logical layouts through Triton and checks the compiler result. Use the compiled kernel and a tail-case GPU probe to check a changed compiler.

### D0.7 — Same-tile dependencies and fragment lifetimes

- **Action** — Keep source tile order and bound the fragments live across score reduction and the value update. [VERIFY: none]
- **Purpose** — Reuse per-row state and avoid register pressure from extending an entire score or probability fragment across iterations.
- **Trigger condition** — Every iteration of a grouped tensor path.
- **Cost** — The dense stage-one source lowering has two same-trip completion edges. Sparse uses synchronous warp dots. At the stated starting configuration there are zero software-prefilled dense trips before the first score dot [ESTIMATE, source plus compiled IR]. The source exposes no explicit wait-depth control.
- **Depends on** — ⇐ D0.5 D0.6 | ⊗ D0.5 D0.6

| Segment | Issue and readiness | Allowed live set |
|---|---|---|
| Score tile j | Current tile j's K and V are loaded before score issue. Dense waits for the score of j, issued in the current trip, before its first read. Sparse score dot is synchronous. | Stationary Q, current K/V operands, score tile, prior output numerator, row max/denominator, and current address vectors. |
| Row update and pack | Mask scores, reduce max and denominator, and pack probabilities after score j is ready. End score and FP32 probability lifetimes after their last uses. Preserve only the updated row scalars and packed operand through the value update. | Score or FP32 weights during the reduction, row scalars, packed probability and current V, and the old output numerator through its rescale. |
| Value tile j and advance | Dense waits for value tile j, issued this trip, before advancing the compiled loop. Sparse dot returns synchronously. The next trip starts with the updated numerator and row state. | Packed probability and V until the dot completes, then the running numerator and row state. No previous K, score or probability tile. |

Source `_sparse` score-to-value body and `_dense` loop plus compiled completion edges. The reference does not place a scalar segment under an in-flight dot chain at the dense starting stage depth. The overlap lever is supply lookahead across trips within the same dependency graph, tested in M1. The per-segment analytical non-accumulator bound and spill yield ladder are in the Worked Example. The benefit of D0.5 ⊗ D0.6 ⊗ D0.7 is realized at the final member, when the stationary K/V reuse is coupled to a single packed exchange and bounded temporary lifetime. If split, log `part k of 3` at the start of each change.

**Build self-checks.** Mount the real DPS and ownership, then masked direct feed and SIMT paths, then the grouped dots, exchange and lifetimes. Compile each specialization needed by the frozen card. Check row/ordinal ownership on empty requests and page masks on tail loads. Test the compiled grouped chain with a padded prefix and with a nontrivial multi-tile prefix. Smoke any new runtime-sensitive mechanism after it lands and before mounting another one.

### M0 Gate

- [ ] Whole-machine smoke certificate from the landed tree. Run the real dispatches and synchronize completed launches on B200 [VERIFY: correctness].
- [ ] Frozen-group correctness PASS for both destinations under §5, including empty-prefix semantics and masked tails [VERIFY: correctness] D0.1–D0.7.
- [ ] Architecture conformance against D0.2, D0.4 and D0.5. Check one CUPTI-recorded kernel launch for each nonempty invocation and compare compiled launch tuples to the Worked Example. Check `regs_per_thread <= 255` and compiler-reported spill count zero in grouped specializations with the actual starting build. [ESTIMATE] Source launch inventory and hardware register limit. The board's banked reference cannot provide a measured launch predicate. Report the metadata and real launch capture in the smoke job [VERIFY: correctness].
- [ ] **Mechanism-verification line** — A B200 `PROBE PASS` must verify D0.3's direct feed with nonmonotone page IDs, a repeated page, and a masked logical tail, with both destinations matching the definition. Inspect the same job's launch trace for zero separate packing launches [ESTIMATE, analytical direct gather contract and traffic account in the Worked Example]. `stall_long_sb` has no sampled band here and serves only as a diagnosis if separately available. [VERIFY: correctness]
- [ ] **Mechanism-verification line** — At the real grouped shapes, record compiler IR showing two BF16/FP32 tensor contractions and complete a synchronized B200 invocation for each grouped path. The tiny SIMT dispatch stays outside this predicate. [ESTIMATE, D0.5–D0.7 and the dense work account]. This substitutes for the unavailable `tensor_pct` observation. [VERIFY: correctness]

Record one A.5 verdict per applicable line. At closure freeze the signature, ownership, algorithm skeleton and resource topology. The M0 launch checks apply once to the starting configuration. Later drift in lever-dependent compiler resource values is priced in M1. If the direct feed or grouped topology fails its probe, inspect the source/compiled path and repair the owning D0 decision. Reachability of an unbanked topology assertion cannot be presumed. Resolve or amend the contract in M0 if a different topology is needed.

### D1.1 — Direct-feed stage depth

- **Action** — Tune whole-tile compile-time stage depth on the existing dense and sparse loops independently. [EXPR: A=num_stages (launch keyword); B=tl.range(..., num_stages=...) (same tile and loop); C=->]
- **Purpose** — Overlap address and payload supply with useful work where multiple loop trips justify lookahead.
- **Trigger condition** — After M0. Start with dense, then price sparse only on active prefixes that cross a key-tile boundary. Use the domains in the Worked Example. If the launch keyword leaves the relevant issue footprint identical, try the loop attribute at the same depth and report its compiled effect separately.
- **Cost** — Extra complete K/V stages trade shared bytes and address lifetime against latency. Charge one full consumer tile per stage and check actual compiler shared usage and spills. This changes lookahead, with the wait target still the tile whose data are consumed.
- **Depends on** — ⇐ D0.3 D0.5 D0.6 D0.7

For each candidate log the used keyword/attribute and loop lowering or `PROBE PASS` for a real multi-trip launch. If metadata changes without issue-order change, record it as an ineffective setting. Keep a change only with a repeatable matched B200 improvement and a full-group correctness pass. If the full domain loses specifically at the reference setting while the gate is missed, meta checks supply/consumer granularity with a joint probe before reopening M0. There is no separately exposed wait-depth knob or fixed swizzle mode in the source.

### D1.2 — Dense full-prefix tile predicates

- **Action** — Specialize load and score masks for dense interior tiles whose entire key span is valid for every real query in the CTA. [EXPR: A=tl.load(mask=..., other=...) and tl.where; B=tl.range with separately bounded interior and masked fringe; C=->]
- **Purpose** — Shorten the wide per-trip predicate path while retaining causal pruning and the same grouped contractions.
- **Trigger condition** — A dense CTA has a nonempty interior of whole key tiles under the minimum real-row prefix. Test source masks versus an entirely visible interior plus original boundary masks.
- **Cost** — Additional loop or branch lowering may increase code size or disable useful pipeline overlap. Keep the boundary route for partially visible tiles, short prefixes and request tails.
- **Depends on** — ⇐ D0.2 D0.3 D0.5 D0.7 D1.1

Use a matched GPU case covering both regions. Report the emitted interior predicate change with the used Triton surface. Keep only repeatable improvement after checking the accepted stage setting and precision.

### D1.3 — Coalesced clear stores

- **Action** — Tune the element layout of the existing empty-row stores within each CTA's fixed clear ownership. [EXPR: A=tl.store(mask=...) with tl.max_contiguous and tl.multiple_of on proved contiguous offsets; B=flattened contiguous row-major tl.arange versus row-by-feature tl.arange; C=->]
- **Purpose** — Raise useful write throughput on workloads whose output is dominated by zero/negative-infinity rows.
- **Trigger condition** — Time the existing bounded clear path against vector-aligned contiguous stores. Prioritize query-heavy sparse and standalone clear cases.
- **Cost** — Masked edge handling must stay per real row. Use alignment hints only when justified on the actual output pointers and offsets, including shifted evaluator allocations. Preserve BF16 zero and FP32 negative infinity writes.
- **Depends on** — ⇐ D0.1 D0.2 D0.4

Verify the used store form or a store-layout probe that exercises the last CTA's partial ownership and shifted destinations. Keep only repeatable matched B200 improvement with exact clear coverage.

### D1.4 — Single-query reduction exchange

- **Action** — Price a feature-local hierarchical reduction of FP32 scores and values inside the single-query head CTA. [EXPR: A=tl.sum and tl.max (explicit reduction axes); B=tl.reshape plus nested tl.sum across contiguous feature groups; C=->]
- **Purpose** — Reduce cross-warp reduction traffic on the small grid while preserving head-level parallelism.
- **Trigger condition** — Single-query dispatch with more than the short-single threshold of keys. Compare the existing direct reductions to a feature-grouped reduction with the same logical axes and tile extents.
- **Cost** — A second reduction tier may add transfers or operations if compilation uses the same layout. Keep FP32 intermediates, the full logical prefix and the existing head-to-CTA mapping.
- **Depends on** — ⇐ D0.1 D0.3 D0.4

Observe the reduction-layout change in job artifacts or record an identical lowering, and numerically test masked and full key vectors. Keep only a repeatable matched B200 win.

### M1 Gate

- [ ] Complete frozen-group correctness and timing on the kept tree. Group device geometric mean ≤ **0.8024390242047663 ms** [MEASURED, ARCH_REF `arch_baseline.json`, job unavailable, parity conversion]. This catches failure to reach board-baseline parity. The measured seed is already inside this line.
- [ ] **Mechanism-verification line** — Report `PROBE PASS` or job compiler evidence for each retained change's actual pipeline, predicate, store or reduction mechanism. Require that all accepted variants preserve the source direct-feed launch count and full coverage, and that a retained structural change improves paired device timing in its affected regime beyond run-to-run spread. Direction is lower affected-regime latency and no extra whole-cache traffic [ESTIMATE, traffic and resource account in the Worked Example]. A candidate with the same relevant lowering records a null result. If every candidate loses, keep the input tree and give a final ruling on each tested mechanism.
- [ ] Recompute the complete per-workload SOL score and record the eligible official result when available. Compare the seed as a product metric and leave any objective shortfall with concrete workload attribution for meta. Close all deferred lines here.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | Student trajectory pending | — | — |

## 5. Global correctness / performance gate

The frozen SOL card applies `|error| ≤ 0.01 + 0.01 × |reference|` with matched ratio at least 0.99 per tensor and accepts paired negative infinity [ESTIMATE, exact judge settings in `eval/leaderboard.py` and the frozen workload tolerance field]. Require both destinations on the full grid of workloads and exact zero/negative-infinity semantics on the dedicated empty-prefix probe. Preserve the card's finite-value checks and allocator shifts. Use the frozen reference rather than a substitute tolerance.

For matched pricing, hold hardware, clock lock, input policy, timer, and device window fixed. Compare seed and candidates under the same cold-CUPTI procedure where supported, using repeated matched measurements for close calls. Full-group rank analysis uses the mean of the frozen per-workload `(T_b−T_SOL)/(T_b+T_k−2T_SOL)` scores when `T_b>T_SOL`, with the evaluator handling the degenerate case. Use each workload's actual contribution to the score gap to set priority.

| Symptom | Check and owning decision |
|---|---|
| Missing or duplicated rows, LSE −inf on a visible row | Verify aligned prefixes, upper bounds on duplicate indptr starts, and disjoint ordinal/clear ownership in D0.2. |
| Incorrect finite LSE or output | Check scale folding and log base, per-row prefix, FP32 recurrence, max rescale, and BF16 cast position in D0.1, D0.4 and D0.6. |
| Low tensor utilization or high barrier-stall share when externally profiled | First locate the actual same-trip/previous-trip wait targets and useful instructions between issue and wait. Compare D0.7 and D1.1. Barrier fraction is advisory. |
| High long-scoreboard share with normal barrier activity | Check page-index arrival before the dependent K/V address and whether the compiled pipeline hoists a whole tile in D0.3 and D1.1. |
| Spills or high shared traffic | Apply D0.7's lifetime yield ladder. If shared conflicts dominate, inspect layout within the lowered atom family. If traffic rises with clean conflicts, inspect scalar stores, duplicate moves and redundant operand staging. |
| Slow large empty region or underfilled single-query launch | Check vector store lowering in D1.3 and cross-warp reduction traffic in D1.4. |

## 6. Rules

- Deliver any dependency-valid decision slice or bundle. Only the milestone closing row accepts performance. Submit it alone. After green, a kept delivery with `[CLOSES: M<k>-gate]` can create a separate acceptance row using the same reading. An unchanged notes-only gate reuses the last KEEP on that tree.
- Build substeps are NEUTRAL checkpoints with compile/probe evidence. Run the whole-machine smoke before M0 Gate. Mount new runtime-sensitive mechanisms individually with a smoke after each. If the same whole-machine bundle FAILs twice in a row, unbundle it. Temporarily use a conservative form only under that failure trigger, recording `[PLACEHOLDER: D<x>.<y> → <real form>]` as the first sentence of change. Swap back individually with `[RESTORED: D<x>.<y>]`, clearing the placeholder ledger before gate submission.
- Measure each post-green commit once in the ledger. Use `+` between bundled decision IDs and state shared resource budgets and knobs. Revert correctness failures or clear timing regressions. Treat differences within measurement noise as ties. An intermediate declared companion part gets coarse hygiene after green and is priced at the group's end or milestone gate. A reverted bundle gets one dead-end entry for the composite ID. A retry must unbundle or show a changed precondition.
- Mark facts from runs `[MEASURED, job N]` and state when a supplied archive lacks its job ID. Mark analytical estimates and their derivation. Source config, hardware specifications and frozen evaluator settings are direct observations of those artifacts. A compile report establishes static lowering. Use a real B200 job to certify runtime or performance. Test the full timed window for KEEP and the stop ratio.
- Read the open definition, permitted local references, existing working/preserved seed and SM100 Triton KB. Work from the existing seed. `prior/SOURCES.json` lists its standalone licence as unknown, so avoid importing snippets as independently licensed code. Read public material for mechanisms and reuse only code whose licence permits it. Online code stays out of the milestone, KB and probes. Keep implementation bodies out of this file. Reject copied implementation bodies or copied prohibited source in those artifacts and re-author independently. Frozen workload data may support diagnosis and shape accounting. Dispatch and semantics use general inputs and metadata.
- A.5 verdicts apply per line. **PASS** cites a single measured line. **N/A** removes a runtime-discovered structurally inapplicable line. **DEFERRED** requires demonstrated reachability in the same envelope, measured local nonresponse, and a named later receiver with a falsification clause. A receiver that fails to move the line falsifies the attribution. **INFEASIBLE** requires metric-by-metric comparison and a reachability counter-proof. The last structural gate resolves every deferred line. A correctness failure or structural completion failure is resolved where it lands.
- The driver acts on INFEASIBLE only through meta diagnosis with `cause_class: INFEASIBLE`, BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold]. When evidence supports reachability, fix the decision or send the exhausted graph to diagnosis. M1 may price levers inside M0. A topology change goes through an M0 amendment.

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

**Frozen input axes.** All rows use 32 query heads, 4 KV heads, group size 8, feature size 128, page size 1 and BF16 inputs [ESTIMATE, fixed definition constants]. The table transcribes the frozen group's shape axes from `eval/leaderboard/problem.json` and applies the oracle dispatch predicates [ESTIMATE, card and source]. B is the number of requests, Q query positions, K logical page IDs, and P physical pages. Request indptr values remain runtime inputs.

| Workload | B | Q | K | P | Source branch |
|---|---:|---:|---:|---:|---|
| wl0 | 1 | 1 | 33 | 50 | Single query |
| wl1 | 28 | 12383 | 1 | 85 | Sparse |
| wl2 | 1 | 16 | 2 | 86 | Short single request |
| wl3 | 3 | 80 | 4 | 15898 | Sparse |
| wl4 | 28 | 15783 | 25 | 62875 | Sparse |
| wl5 | 35 | 9145 | 39 | 114143 | Sparse |
| wl6 | 63 | 13108 | 94 | 139067 | Sparse |
| wl7 | 63 | 8342 | 88 | 181724 | Sparse |
| wl8 | 1 | 178 | 2 | 61699 | Short single request |
| wl9 | 42 | 15910 | 55 | 224323 | Sparse |
| wl10 | 1 | 16384 | 2 | 27915 | Short single request |
| wl11 | 18 | 7938 | 16403 | 291614 | Dense |
| wl12 | 1 | 42 | 2 | 15898 | Short single request |
| wl13 | 51 | 16189 | 57 | 274149 | Sparse |
| wl14 | 1 | 398 | 2 | 16732 | Short single request |
| wl15 | 2 | 14 | 2 | 184865 | Sparse |
| wl16 | 22 | 5404 | 28 | 224501 | Sparse |
| wl17 | 1 | 2 | 2 | 15615 | Short single request |
| wl18 | 61 | 9823 | 133 | 403995 | Sparse |
| wl19 | 4 | 126 | 11 | 138584 | Sparse |
| wl20 | 26 | 4061 | 47 | 401913 | Sparse |
| wl21 | 63 | 9277 | 117 | 514213 | Sparse |
| wl22 | 8 | 10143 | 37 | 553157 | Sparse |
| wl23 | 27 | 15344 | 48 | 556622 | Sparse |
| wl24 | 1 | 1210 | 1 | 176707 | Short single request |
| wl25 | 1 | 1200 | 3 | 444449 | Short single request |
| wl26 | 63 | 14263 | 142 | 626709 | Sparse |
| wl27 | 1 | 5 | 1 | 683 | Short single request |
| wl28 | 62 | 11763 | 148 | 612942 | Sparse |
| wl29 | 1 | 13 | 2 | 62875 | Short single request |

**Launch table in dispatch order.** Values are transcribed from source `run`, `_SHORT_SINGLE_CONFIG`, `_DENSE_CONFIG` and kernel signatures. Counts and sizes derived from those values are [ESTIMATE]. Z is clear rows per CTA. In all cases lane feature vectors cover D=128.

| Predicate | Ownership and block shape | Grid, starting warps and stages |
|---|---|---|
| Q=0 | Empty | No launch |
| B=1, 1≤K≤4 | Active CTA per trailing visible query/head. Key width is next power of two of K. Clear Z=2 for Q<512, otherwise 4. | `32 min(Q,K) + ceildiv(Q−min(Q,K),Z)`, 4 warps, 1 stage |
| B=Q=1, 4<K≤64 | Entire visible prefix per query head, padded to next power of two of K | 32 CTAs, 4 warps, compiler default stages (no stream) |
| K<256 | Active CTA per logical key ordinal and KV head. Use 16 grouped rows (8 real), 32 keys per trip for prefix>2. Use Z=4 with 8 warps if Q<512 and Z=8 with 4 warps otherwise. Prefix 1 or 2 uses the exact short SIMT branch. | B>1 uses `4K+ceildiv(Q,Z)`. B=1 uses `4 min(Q,K)+ceildiv(max(0,Q−K),Z)`. Stage depth is omitted at launch, 3 in the offline SM100 compiler metadata. |
| Remaining K | M=128 flattened rows, equivalent to 16 query positions per KV group. N=64 keys/trip. D=128 BF16 features. | `(ceildiv(Q,16)+B,4)`, 4 warps (128 threads), 1 stage. For wl11 this is `(515,4)`. |

Stage values on real streams are starting values, **tunable, measured round by round in M1+**. D1.1 tries dense 1→2→3 and sparse default 3→2→1, using one candidate per comparison [ESTIMATE, starting settings and adjacent values]. Each supply stage is one full consumer loop tile. A lower-level MMA contraction can issue multiple reduction steps per tile without splitting the keyed supply unit. The one-trip SIMT paths have no meaningful loop stage tuning point.

**Compiler resource account and atom attribution.** Offline SM100 builds of the identical seed indicate the sparse `tl.dot` lowers to warp MMA atom 16×8×16 using BF16 and FP32 accumulation, with CTA warps distributed on the N axis. Dense lowers to CTA-level MMA shapes 128×64 and 128×128 for scores and values, respectively, with BF16 reduction steps of 16 and FP32 accumulator state. This is a report of observed compiler output in the supplied archives [ESTIMATE, offline compiler evidence without a device timing job]. Keep the Triton shapes and precision, leaving instruction selection to the compiler.

- Sparse starts around 13,312 B of compiled shared footprint [ESTIMATE, offline metadata]. The raw Q, V and probability faces are 4,096, 8,192 and 1,024 B respectively. Their costs follow from 2 B per BF16 element and the launch tiles. The compiler can alias allocations with disjoint lifetimes. The logical probability tile is reused per trip and its FP32 producer ends at the pack.
- Dense starts with a 32,768 B Q face and 16,384 B each for K and V. This is 65,536 B before compiler metadata and synchronization scratch. Supplied offline builds report 65,544 B and 65,560 B with different compiler versions [ESTIMATE, metadata rather than a banked launch]. Each added full stage can add up to 32,768 B of logical K/V storage before compiler reuse and alignment. At the starting value, the raw capacity bound is three resident CTAs from shared bytes alone. Actual occupancy also depends on registers, compiler-managed tensor storage and allocation rules.
- Non-accumulator tile payload budget [ESTIMATE, logical FP32-word equivalents per CTA, not a physical allocation]: in the sparse score/pack segments budget at most Q+K+V BF16 payloads (5,120 words), one FP32 score/weight tile plus its packed BF16 successor (768 words), and row/key vectors. In the dense score/pack segments budget at most one FP32 score/weight tile and its packed BF16 successor during conversion (12,288 words), with Q/K/V owned by the operand faces and row/key vectors live. During PV retain only the packed probability, V face and row scales alongside the numerator. The FP32 numerator has 2,048 logical words sparse and 16,384 dense. For spills, first end score/FP32 weight live ranges at pack, then rematerialize simple masks or offsets and end old address vectors, then trim speculative stage depth in D1.1 if already tuning. Persistent spill at the required starting shape falsifies the compiler resource expectation and goes to meta with the compiled path.

**Traffic and phase placement.** Use `4 × D × Hq × sum(visible prefix lengths)` useful FLOPs and `Q × (4 × Hq × D + 4 × Hq) + U × 4 × Hkv × D + 4K + 8(B+1)` compulsory bytes for this definition, with U the number of distinct page IDs referenced. Treat the KV term as an upper bound on compulsory active KV when some listed keys are invisible. For wl11 the frozen indptr/page metadata yields about 955 GFLOP and 165 MB including about 33.6 MB of distinct K/V, or about 5,800 FLOP/B [ESTIMATE, shape arithmetic]. The nominal dense ridge is about 292 FLOP/B from the datasheet peaks. The touched dense K/V fits under even a 96 MB cache sensitivity assumption. Total cache capacity and concurrent interference may affect realized hit rates. Compulsory intensity and footprint give no evidence for a load-bearing inter-CTA order contract here. Keep the source tile/head grid. Sparse and one-query work has small active KV and is dominated by output write volume or launch/first-load latency. For wl22 the fixed row model gives 10,107 empty rows and 84,090,240 output/LSE bytes, about 10.9 µs at 7.7 TB/s [ESTIMATE, output bytes divided by nominal bandwidth]. No threshold on L2 or DRAM utilization is needed. Direct feed also avoids the extra write and reread of a materialized dense K/V allocation of about 33.6 MB [ESTIMATE, K × 4 × Hkv × D].

**Pricing priorities.** Use wl11 for dense multi-trip stages and causal-boundary effects, wl0 for single-query reductions, wl27 for the tiny one-key path, and wl22 and wl10 for multi-request and single-request clearing. Use wl3, wl15 or wl19 to sample the sub-threshold total-Q sparse CTA mapping, plus a real sparse prefix that spans multiple key tiles to price loop staging. Archived seed job 1796497338 passed and timed all 30 with wl11 at 2.9566 ms and local SOL 0.6032 [MEASURED, job 1796497338]. The same seed previously hit a runtime failure on wl22 in official submission 107612, which completed 29/30 [MEASURED, official feedback]. Test that ownership-heavy regime before attributing a slow run to a kernel change. Reproduce the official full-group result once local candidates are compared. The official snapshot and seed observations inform priority and the product comparison. ARCH_REF remains the timing gate anchor.
