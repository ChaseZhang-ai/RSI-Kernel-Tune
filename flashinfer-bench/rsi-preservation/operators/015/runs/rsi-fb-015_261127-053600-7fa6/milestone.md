# rsi-fb-015 milestone

## 0. Problem statement and target

- Batched grouped-query causal prefill over a paged KV cache. The entry writes attention output and base-two log-sum-exp to caller-provided destinations. The full workload table lives in `eval/leaderboard/problem.json`, with branch examples under Worked Example.
- **Correctness reference** — the card's FP32 PyTorch attention reference, exercised by `eval/bench.py`. **Timing reference** — the board's SOL-ExecBench `T_b` over the full workload group. [MEASURED, `arch_baseline.json`] Reference device geomean 0.546704142 ms, CUPTI per-call span.
- **Target basis** — [ESTIMATE] the configured target is the rounded geometric mean of the card's per-workload model `T_SOL` (0.00006415547 ms), equivalent to `T_b` geomean divided by about 8,522. The threshold applies to the run's device window. The board score and the model target are separate readings.
- **Hardware** — B200 SM100/SM100a (CC 10.0, 148 SMs), 8 TB/s HBM and 5.0 TeraExp/s SFU peak per the B200 profile. Use the locked GB300 SM103 runner for directional evidence and validate the compiled-resource envelope and SM100 source path. An official B200 run determines the score.
- **B200 limits** — 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB per SM, including padding and dynamic buffers. At most 65,536 registers, 64 warps, 2,048 threads and 32 CTAs per SM, with 255 registers per thread and 1,024 threads per CTA. Keep clusters within the portable limit of eight CTAs. TMEM is capped at 512 columns per SM, including all resident allocations rounded to their allocation granularity. Keep all allocations within 180,000,000,000 bytes of HBM including harness and native allocations, with runtime headroom. These hardware ceilings come from `prior/HARDWARE.md`. Use the strictest residency limit after allocation rounding.

target_ms: 0.0000641555
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape and layout | Type |
| --- | --- | --- |
| `q` | Query token × query head × head dimension, contiguous | BF16 |
| `k_cache`, `v_cache` | Page × token within page × KV head × head dimension, contiguous | BF16 |
| `qo_indptr`, `kv_indptr` | Request boundary arrays, each of length batch size plus one | INT32 |
| `kv_indices` | Flat array of page IDs in logical token order within each request | INT32 |
| `sm_scale` | Scalar softmax scale | FP32 |
| `output` | Same shape and layout as `q`, caller allocated | BF16 |
| `lse` | Query token × query head, contiguous, caller allocated | FP32 |

For a request with query length \(Q\) and KV length \(K\), query offset \(i\) sees logical KV offsets \(0 \le j < \min(K,i+1+K-Q)\). Resolve each logical offset through the request's slice of `kv_indices`. Each query head maps to its contiguous group of heads sharing one KV head. For the visible set \(J\), the logits are \(s_j=\text{sm_scale}\,(q\cdot k_j)\). The output is \(\sum_{j\in J}e^{s_j}v_j / \sum_{j\in J}e^{s_j}\), and LSE is \(\log_2(\sum_{j\in J}e^{s_j})\). An empty visible set yields zero output and negative-infinite LSE. A request without query rows writes nothing.

## 2. Decision DAG + phase order

- **M0** — validate and deliver the existing `kernel.py` architecture. Start with the entry and output ownership, then settle precision and the partial-state ABI, then confirm active tiles, empty-prefix stores and split scheduling. Record evidence for decisions already present and address gaps against the stated contract. Finish with whole-machine smoke followed by the standalone `M0-gate`.
- **Dependencies** — D0.1 → D0.2 → D0.3. D0.4 depends on D0.1. D0.5 depends on D0.2, D0.3 and D0.4.
- **Architecture evidence** — `kernel.py` is byte-identical to the bundled init kernel documented in `prior/SOURCES.json`. [MEASURED, job 1795757860] Local NCU preflight covers the starting short-path specialization in Worked Example. The B200 timing baseline contains an empty NCU record. For the other specializations, the expected launch topology comes from the starting tree and requires a scoped CUPTI or compiled-metadata probe. Use `gpu_entry.sh` task `ncu` for the local gather anchor and task `all` for the full-group verdict.
- **B200 score evidence** — [MEASURED, archived `prior/baseline-b200.json`] The recorded public leader scored 0.996676 (submission 104676). The identical starting source's standalone submission timed 33 of 38 workloads and has no verified SOL. A fresh official run is needed to establish complete coverage and compare scores. Prioritize full timed coverage, then use the branch profiles to assess the cost of empty-row stores and the separate long-path combine.

## 3. Decision details

### M0 algorithm contract

#### D0.1 Entry and output ownership
- **Action** — Retain the destination-passing `run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` entry and partition output ownership into empty prefixes and active suffixes by request.
- **Purpose** — Preserve right-aligned causality and give every output row a unique writer.
- **Trigger condition** — Every call, including shortened KV, repeated request offsets and requests with no visible keys.
- **Cost** — Request-boundary routing and explicit writes for empty queries. Confirm both outputs when rows cross an ownership boundary.
- **Depends on** — Entry root.
- [VERIFY: correctness]

#### D0.2 Precision and partial-state ABI
- **Action** — Keep BF16 tensor-core operands, FP32 online normalization and accumulation, and FP32 base-two split records containing the shifted value numerator, peak and denominator.
- **Purpose** — Preserve the public base-two LSE and combine causal KV partitions without normalizing each partition independently. Fold the base conversion into the scalar scale; the short-row path computes its dot and value reduction in FP32.
- **Trigger condition** — All active rows use the same output contract. The split path publishes one record per participating partition, request, active row and head. Unsplit rows publish directly to the destinations.
- **Cost** — The split records consume global scratch and a separate combine reads them. Rebase every record to the combined peak before reducing. A partition with no visible keys contributes zero mass and numerator.
- **Depends on** — ⇐ D0.1.
- [VERIFY: correctness]

### M0 hardware architecture

#### D0.3 Active-row tiles and indexed feed
- **Action** — Keep direct short-row reductions and query-stationary grouped-head Triton dot tiles for the other active rows, with current-tile indexed K/V loads.
- **Purpose** — Keep short-row reduction work proportional to the short extent. Reuse each grouped K/V tile across the query heads mapped to it and carry only the running state across KV tiles.
- **Trigger condition** — An active-row CTA uses the short reduction specialization or the grouped dot specialization according to the existing host dispatch envelope in Worked Example.
- **Cost** — Short rows pay warp reductions. Grouped tiles keep Q and the FP32 output state live across trips. The current KV tile incurs a page-index dependency. Q reuse and independent CTA work amortize that dependency.
- **Depends on** — ⇐ D0.2.
- [VERIFY: ncu-direct]
- [GATHER: serial] Request indptrs establish the tile range. Each CTA issues a vector of current-tile page IDs before dependent K/V loads. In the online path the same addresses feed K for QK and V for PV. The source schedules no lookahead to the next tile.
- [SYNC: none] [PHASE: none] Triton owns the cooperative CTA layout and compiler synchronization. Each CTA executes one consumer role.
- **Issue and live set** — Carry Q, the FP32 numerator and the row statistics across trips. The QK segment needs the indices and current K operand. Its result feeds FP32 softmax and BF16 probability conversion before PV uses that probability tile and V. The logits expire at conversion and per-tile operands expire by the next trip. The running state feeds the following trip or the epilogue. The source prescribes a single current tile and no explicit cross-trip wait target or warmup. Check compiler metadata for the actual resident allocation.
- **Intermediate consumption-path ledger** — No explicit MMA-accumulator-as-MMA-operand exchange. QK produces logits in query/head × KV orientation for the scalar softmax. PV consumes the resulting BF16 probability tile in query/head × KV operand orientation. Physical layout and any conversion staging are compiler-owned. The source specifies no hand-managed RS alias, shared-memory exchange face, or custom wait depth. Falsify the topology if a probe shows an extra global probability buffer or a cross-CTA dependency in the online path.

#### D0.4 Empty-prefix epilogue
- **Action** — Keep empty-prefix stores in the same primary grid, with masked stores for mixed or short tiles and a descriptor store for a full empty output tile in the wide-store specialization.
- **Purpose** — Write zero output and negative-infinite LSE without sending an empty row through attention or adding an initialization launch.
- **Trigger condition** — Empty-prefix tiles use the requested output ownership mask. The descriptor branch additionally requires the entire scheduled row tile to belong to the empty prefix.
- **Cost** — The empty path writes both destinations and can dominate output traffic. The descriptor specialization may need compiler-managed store staging. Verify full-tile descriptor and mixed-tile masked stores separately, with head dimension contiguous in both.
- **Depends on** — ⇐ D0.1.
- [VERIFY: correctness]

#### D0.5 Long-path work assignment and join
- **Action** — Retain the long-path primary grid and separate join, with a bounded persistent active grid, split records for eligible requests, and direct results for the remaining requests.
- **Purpose** — Give a long KV range with few active queries parallel work while preserving complete task coverage and single ownership of each destination.
- **Trigger condition** — The existing host long-path threshold selects the split-capable dispatch. Each request independently qualifies for a split using its own active-row and KV extents.
- **Cost** — Another launch, scratch traffic and an inter-kernel lifetime for partials. Use the queried SM count clamped by `FK_TARGET_SMS` when set. Bound persistent active CTAs in whole KV-head groups and cap the split count and corresponding scratch extent at the effective SM count. Widen the partition extent if needed to maintain full KV coverage under that cap. Size any per-SM allocations from the same count. The nonpersistent empty-prefix and join grids enumerate their output work independently.
- **Depends on** — ⇐ D0.2, D0.3, D0.4.
- [VERIFY: ncu-direct]
- [SYNC: none] [PHASE: none] The producer and combine communicate through the stream-ordered global partials. The join reads only valid partitions and active rows with contiguous head dimension. There is no cross-role pipeline inside either CTA.

#### D0.6 Grouped-dot schedule and live-set evidence
- **Action** — Certify the grouped-dot issue schedule and its segmented live-set budget together on the delivered tree.
- **Purpose** — Identify what each dependency waits for and which independent work hides that latency, then bound the fragments that must coexist in each overlap window.
- **Trigger condition** — After D0.3 and D0.5 are delivered, use a scoped `PROBE_REQUEST` on the grouped-dot dispatches in Worked Example before submitting `M0-gate`. Cover both fused tile widths and the split and unsplit grouped-dot branches of the long dispatch. Include the first tile, loop backedge where exercised, and final drain. Record the paired ledger and its probe verdict under D0.6.
- **Cost** — Use the locked local runner and collect GPU evidence tied to the executed specialization. Correlate the profile with the launched binary and compiled resource metadata. Check the SM100 lowering separately and apply the B200 resource envelope in §0 to both targets. Record the limiting resource and resulting CTA residency bound.
- **Depends on** — ⇐ D0.3, D0.5.
- **Paired ledger** — For each specialization, record the following segments as rows with the issuing operation, the wait target or implicit dependency and first dependent consumer, the independent work observed in flight, the coexisting fragment set by storage class, and the non-accumulator register cap in 32-bit words per thread. Mark each measured row [MEASURED, job ID] and cite its instruction range. Give the maximum live non-accumulator words across the segment and participating lanes using the launched binary's liveness, counting packed or aliased storage once. Report accumulator storage and whole-kernel allocation separately.
  - **Indexed feed and QK** [ESTIMATE, source-derived candidate] — Track page IDs, address and mask state, Q and K operands, and the QK result as it becomes ready for masking and reduction. Identify where V feed issues and whether any of it overlaps QK.
  - **Softmax and probability conversion** [ESTIMATE, source-derived candidate] — Track the running row statistics, logits, FP32 probability and rescale temporaries, and the packed BF16 probability. The conversion ends the upstream FP32 probability live range and any remaining logits live range. Account for any coexisting V or address fragments.
  - **PV and handoff** [ESTIMATE, source-derived candidate] — Track packed probabilities, V, the running numerator and row statistics. Identify which operation first consumes the updated numerator and what independent work, if any, precedes that dependency. Verify the current-tile operands expire by the handoff to the next tile or epilogue.
- **Probe verification** — Record `PROBE PASS max_diff=n/a` only when the GPU job identifies every applicable dependency, distinguishes observed overlap from serialization, reports a measured cap for each segment, and shows zero local spill load and store sectors within the B200 envelope. Treat instruction order alone as compiled evidence. On a spill, report the offending segment and consider earlier release or rematerialization of address and mask state, then removal of redundant FP32 copies at the conversion boundary [ESTIMATE, candidate remedies]. Any schedule or budget change to D0.3 requires a priced reopen.

### M0 Gate

- **Smoke prerequisite** — On the candidate tree, use a whole-machine `PROBE_REQUEST`. Cover every dispatched specialization in Worked Example at real card shapes and synchronize after launch. Require all kernels to lower and complete, including the descriptor store, split producer and join. Report `PROBE PASS max_diff=n/a` for the launch-only certificate.
- **Correctness and continuity** [VERIFY: correctness] — Submit the standalone `M0-gate` and require the full official harness verdict for both destinations. On the split path confirm that outputs respond to input changes through the producer and join. Repeated bit-identical output diffs on failed runs require checking the partial addresses, valid writes and launch ordering.
- **Architecture conformance** [VERIFY: ncu-direct] — Check GPU launch records for primary-only and primary-plus-join dispatch as specified in Worked Example, with the declared block size and effective-SM bound for the persistent active grid. Confirm actual shared-memory and register resource budgets from the compiled specializations and account for any compiler-allocated TMEM and scratch. Flag a separate initialization launch, a missing join, incomplete tile coverage or any allocation outside the B200 envelope.
- **Mechanism-verification line** [VERIFY: ncu-direct] — On the short-path anchor in Worked Example, require median `stall_long_sb` ≤ 13.33 in the NCU counter's native ratio units [ESTIMATE, rounded 1.25× the 10.665 median, MEASURED job 1795757860]. This catches materially more exposed wait on the indexed feed while allowing ordinary cross-job variation. Keep the sample scope and locked clocks matched. Use the other shapes to check their launch and correctness contracts.
- **Mechanism-verification line** [VERIFY: ncu-direct] — From per-call GPU activity, verify one primary launch on the fused dispatch and exactly one additional join launch on the split-capable dispatch [ESTIMATE, derived from the starting tree]. All official workloads must have valid positive device-time samples. This catches missing activities and extra empty-prefix launches independently of the geomean. The configured device target is the run stop threshold. M0 acceptance uses correctness, topology and mechanism readings.

**Four-state ruling**

| Ruling | Required evidence and disposition |
| --- | --- |
| PASS | Record one line with the observed value and [MEASURED, job ID]. |
| DEFERRED | Require a measured reference that meets the line in the same resource envelope, measured local non-response with a mechanism explanation, and a named planned receiving gate that can falsify the explanation. M0 is currently the last gate, so settle every applicable line here or issue the final INFEASIBLE ruling. |
| INFEASIBLE | Provide the metric-by-metric comparison and counter-proof in §6. |
| N/A | Remove a line only if its structural inapplicability first becomes evident at runtime. |

## 4. Known dead ends

- No iteration-level dead ends. The run log records iteration-zero exhaustion before any delivery or evaluation. The prior B200 timing-coverage gap is an archived starting-tree observation.

## 5. Global correctness / performance gate

- Apply `eval/leaderboard.py` and the card's workload tolerances to both output tensors. [ESTIMATE, harness contract] Ten rounds with seed 200, absolute and relative tolerances of `1e-2`, and matched fraction at least 0.99 per tensor per round. A matching negative infinity is allowed by this card. Compare output shape, dtype and finite values using the official rules. On an empty-row mismatch check the right-aligned cutoff and write masks. On a split mismatch check the base, mass, visible range and scratch ownership.
- Use the unmodified CUPTI span, input generation, warmup and timed samples, clock lock, cold-L2 protocol and full-group device geomean. Missing activity is a timing failure. Investigate launch completion and profiler activity at the failing shape before attributing latency. Scoped profiles are evidence for the mechanism checks. Use paired locked-clock B300 runs to attribute changes, and use full official B200 coverage and SOL for leaderboard comparisons.
- A profiled mechanism miss blocks closure even if correctness and timing are available. Use the scoped feed reading to attribute indexed-load stalls and use per-call kernel activity to attribute launch-count failures. If compiled resource accounting exceeds the envelope, identify the live segment and limiting resource before accepting the compiled specialization.

## 6. Rules

- Deliver at any granularity within the DAG. Before first green, use build self-checks and record substeps as NEUTRAL. The standalone gate follows a certified whole-machine smoke. Mount high-risk mechanisms individually with a smoke for each first mount. Make the first whole-machine correctness reading at the gate.
- Measure post-green commits once and mark evidence [MEASURED, job ID]. Mark derivations [ESTIMATE] with their basis. Revert regressions distinguishable from measurement noise. For any bundled delivery join decision IDs with `+`, record shared resource budgets, and attribute the result and any dead-end entry to the bundle. Retry an unchanged failed bundle only when its precondition changes.
- If the same whole-machine bundle FAILs twice in a row, unbundle it before retrying. If a conservative form is required, log `[PLACEHOLDER: D<x>.<y> → <real form>]` and log `[RESTORED: D<x>.<y>]` when the real form returns. The gate requires a cleared placeholder ledger. Freeze the entry and topology when M0 closes.
- Read the existing `kernel.py`, permitted `prior/` files, card contract, and the run's `hw_kb/triton/sm100/` guidance. Keep reference-only source, oracle trees and restricted branches outside the student read set. Use public material for mechanisms in your own words. Any prior code reuse requires a license grant, and hardware examples require GPU certification under the KB rules. Keep kernel bodies out of the milestone. The harness rejects read-boundary violations and invalid delivery or probe evidence.
- Declare INFEASIBLE only with a metric-by-metric reference comparison and a structural floor that proves BLOCKED above the configured target × 1.20 [ESTIMATE, policy criterion]. Only meta's `cause_class: INFEASIBLE` stops the loop. The available diagnosis leaves reachability OPEN.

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

- **Card scope** [ESTIMATE, fixed axes and input metadata from `eval/leaderboard/problem.json`] — `wl0` through `wl37`, 38 workloads. There are 32 query heads and 8 KV heads, 4 query heads per KV head, dimension 128 and one token per page. Use the card's archived offsets and page indices for each real workload.
- **D0.3 starting values** [ESTIMATE, source transcription] — The short reduction handles a call with at most 4 page indices, one query row and one query head per CTA, with the key extent padded to a power of two. Grouped dot CTAs cover 4 query rows × 4 query heads for one KV head and the full head dimension. Start with page tile width 32, or 64 for at most 2 total queries on the fused dot path and for split partitions. Long-path unsplit requests use width 32. Start with 4 warps per CTA (128 threads) for the primary and join. No explicit stage-count or wait-depth override is inherited.
- **D0.4 and D0.5 starting values** [ESTIMATE, source transcription] — The empty-prefix tile covers one row below 512 total queries and 4 rows otherwise. Full wide output stores cover 128 flattened query-head rows × 128 elements. The long dispatch starts at 512 total page indices. Split requests with at most 16 active rows and at least 512 KV indices into partitions starting at width 128. A padded FP32 record has 132 slots: 128 numerator values, peak, denominator and 2 pad slots. The long-path join grid maps one CTA per request and query head. Apply the runtime scheduling bound before launching the persistent group; with the local override and whole groups of 8 CTAs, that is at most 144 active CTAs.
- **Gate coverage** [ESTIMATE, card data and starting-tree dispatch] — `wl0` (34 queries, 1 index) and `wl5` (78 queries, 4 indices) exercise narrow empty stores and the short path, including multiple requests. `wl1` (1 query, 34 indices) exercises the wide key tile. `wl8` (4,803 queries, 66 indices) and `wl16` (16,384 queries, 3 indices) cover grouped dot and wide empty stores respectively, including full and mixed row tiles. Each dispatch launches the primary kernel once.
- **Long-path gate coverage and cost** [ESTIMATE, card data and starting-tree bounds] — `wl37` (3,478 queries, 2,560 indices, 17 requests) includes a request with 1 query and 2,509 KV indices alongside unsplit requests. Expect one primary and one join launch, 20 partitions for the long request at the starting width, and at most 91,914,240 bytes of allocation for the padded FP32 partial workspace at the starting geometry. The destinations total 28,936,960 bytes, implying an output-only ideal HBM time of about 0.00362 ms at 8 TB/s if the full payload reaches HBM. This is a traffic estimate for this workload, with no inference about the group floor.
- **Measured short anchor** [MEASURED, job 1795757860] — The locked GB300 preflight's `wl0` specialization launched `_fused` at 66 × 128 (grid CTAs × block threads), with median `stall_long_sb` 10.665, zero tensor-pipe activity, zero local load and store sectors, and 512 dynamic shared-memory bytes per CTA. Use the stall reading for the same-shape comparison. Other compiled footprints still need candidate-tree GPU readings.
