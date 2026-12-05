# rsi-fb-015 milestone v1

## 0. Problem statement and target

Implement destination-passing ragged causal grouped-query prefill over a page-size-one KV cache in Triton. Optimize for rank #1 on SOL-ExecBench B200 with full correctness and timing coverage. The fixed workload roster is in the Worked Example. The eager definition in `eval/leaderboard/problem.json` is the correctness golden. Use `eval/leaderboard.py` through `gpu_entry.sh` for the locked evaluator.

target_ms: 0.5467041419545887
target_window: device

- ARCH_REF is the frozen board scoring baseline T_b, geomean of the per-workload device medians [MEASURED, `arch_baseline.json`, job ID unavailable]. The parity divisor is 1.0 per run configuration. The oracle source teaches the architecture. The board timing archive contains no evidence attributing its timing or launch topology to that source.
- REF_BASELINE is the unchanged development seed. Its device geomean is 0.0087 ms [MEASURED, job 1796497647]. Its end-to-end geomean is 0.0373 ms [MEASURED, same job]. Use the device figure for the library comparison. The archive has no per-kernel table or NCU signature. Triton also has no driver SASS census in this run.
- Board rank uses the official mean of per-workload SOL scores. The archived v1.1 leader has SOL 0.992423 and a reported aggregate of 0.003516 ms [MEASURED, official submission 77831, snapshot in `prior/top-ten-cutoff.json`]. These are rank context. The archived seed already clears the configured device parity threshold, so the driver can stop before the optimization phase executes. A parity stop certifies only the configured latency comparison.
- The one-call timed contract passes Q, K, V, both indptrs, the page list and scale and writes O and LSE. DPS destinations are preallocated. All metadata mapping, gathers, initialization of written state and any split/merge launches specified below happen within the call. The `window.toml` ledger has no priced asymmetry and allocates zero asymmetry credit. Use the raw CUPTI device geomean for gates and KEEP.
- Hardware specification for SM100 B200 is 32 lanes/warp, 65,536 32-bit registers/SM, up to 255/thread, and 228 KiB shared/SM with 227 KiB user-allocatable per block. The HGX nominal dense BF16 ceiling is 2.25 PFLOP/s with 7.7 TB/s HBM bandwidth. The Blackwell tuning guide reports 126 MB L2 for the GB200 GPU, used here as family capacity context. Board clock lock and GPU-specific measurements govern the actual run. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/12.8.0/blackwell-tuning-guide/index.html), [NVIDIA CUDA Compute Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html), [ThinkSystem HGX B200 specification](https://lenovopress.lenovo.com/lp2226.pdf).

## 1. Problem contract (Math Spec)

`run(q, k_cache, v_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)` writes the supplied destinations. The frozen card defines the following row-major tensor ABI. Symbols H, G, D and PS are fixed in the Worked Example.

| Argument | Logical shape | Type |
|---|---|---|
| q | [Q, H, D] | BF16 |
| k_cache, v_cache | [P, PS, G, D] | BF16 |
| qo_indptr, kv_indptr | [R+1] each | int32 |
| kv_indices | [J] | int32 |
| sm_scale | Scalar | FP32 |
| output | [Q, H, D] | BF16 |
| lse | [Q, H] | FP32 |

For each request let qlen and klen be the differences between consecutive entries of its respective indptrs. Local query row i sees logical key positions j from zero up to, but excluding, `min(klen, i + 1 + klen − qlen)`. Head h uses KV head `floor(h/(H/G))`. A key or value uses the physical page in `kv_indices[kv_indptr[r]+j]`. Logical positions govern masking even when physical page IDs repeat or arrive out of order.

For each visible position define the real logit s as the scale times the Q·K inner product. Output is the weighted sum of the corresponding V vectors with weights `exp(s_j)/Σ exp(s)`. LSE is `ln(Σ exp(s))/ln(2)`, equivalently `log₂(Σ 2^(s/ln(2)))`. The second form follows by changing exponential base. A row with an empty visible set returns zero for every output channel and negative infinity for every LSE head. A call with Q zero has no output elements. Validate both destinations, especially when qlen exceeds klen, when a request has zero keys, and where partition boundaries meet the causal limit.

## 2. Decision DAG + phase order

| Phase | Delivery and construction order |
|---|---|
| M0 | Check the existing producer-to-merge dataflow end to end first, then deliver D0.1 ⊗ D0.2 using the seed’s real gather and scheduler. Confirm the grouped gather and operand path in D0.3 before closing the producer route. Finish the fused scheduler and empty-row writer D0.4, the SIMT short branch D0.5, the isolated query branch D0.6 and the persistent producer grid D0.7. Preserve the common ABI across all routes. |
| M1 | Price the existing empty-store dispatch forms D1.1, then compiler staging D1.2 and partition exposure D1.3. Their effects are separately attributable to store throughput, supply overlap and producer/merge balance. Close on the best correct measured configuration and hand an exhausted gap back to meta. |

M0 construction uses compilations and focused local probes. Take a whole-machine smoke immediately after introducing the bulk descriptor store. Repeat smoke at the final M0 tree and launch every delivered specialization at its real shape. Use wl0 for the narrow short path, wl1 for direct, wl2 and wl3 for wide grouped and empty stores, wl16 for wide short, wl26 for narrow grouped, and wl37 for both persistent launch stages [ESTIMATE coverage from the frozen fixture and dispatch]. The ⊗ pair shares the FP32 split scratch and its store/read ownership. Individually compilable halves become useful together, at the joined output of the second delivery. For a split delivery, record `part k of n` in the first sentence of the change with n within the policy limit.

## 3. Decision details

### D0.1 Partition ABI and final-write ownership [VERIFY: correctness]

- Action — Wire request-local split state to a same-stream merge and assign each destination row a single writer. Use the oracle's `run`, `_partition`, `_long` and `_join` (lines 224–316 and 319–373) and Worked Example split geometry.
- Purpose — Expose parallel work for long KV and very few active rows while preserving the causal result across partitions.
- Trigger condition — Use the host split-capable branch from the Worked Example. Within its producer launch only eligible requests have multiple partitions. Unsplit active rows write final destinations in the producer. The producer also owns empty rows. The merge recomputes eligibility and writes final destinations only for split active rows.
- Cost — One extra merge launch and FP32 scratch on split-capable calls. Allocation and valid write/read bytes are in the Worked Example. Each live partition record is overwritten in full before any read.
- Depends on — Root | ⊗ D0.2

| Intermediate | Producer and layout | Allocation and initialization | Consumer and ordering |
|---|---|---|---|
| Unnormalized numerator, base-2 maximum and denominator | Long producer, contiguous FP32 fields in a partition-major record indexed by partition, request, **active-local** row and query head. Use the oracle offsets in the Worked Example. Each producer writes its own record with plain stores. | The DPS wrapper allocates uninitialized scratch inside the call. The producer initializes its local recurrence and stores all valid fields, including zero numerator and mass with negative-infinite maximum for a partition with no visible keys. No scratch-wide zeroing. The two padding fields and out-of-range slots are unread. | Join uses plain masked loads, neutral fill for invalid partition lanes and the same eligibility and bounds as the producer. The ordered launches on the current stream establish the producer-before-consumer dependency. No atomics. |

Adopt the FP32 unnormalized scratch and base-2 statistics at M0. Reject normalized partial vectors, natural-log scratch, and host-built per-request routing arrays. Those would change the representation, need another weighting contract, or move data-dependent work out of the window. The host may pre-fold only the provided scalar scale with log₂(e), as in oracle line 325.

### D0.2 Stationary query group and online recurrence [VERIFY: correctness]

- Action — Keep each query group and its running numerator, maximum and denominator local to the CTA while streaming its allowed KV interval. Use the two BF16 dots with FP32 accumulators, FP32 softmax math and a single BF16 conversion of the probability tile at PV input. Keep the full-width FP32 numerator across iterations.
- Purpose — Share each KV tile across the real query heads of that KV group and avoid global materialization of logits or probabilities.
- Trigger condition — Use on grouped streaming and on the split producer. Cap the tile loop by the last row's visible frontier and by the assigned interval. Mask individual scores by their own cutoff. The tile layout and starting page widths are in the Worked Example.
- Cost — Persistent numerator and row statistics, the query resident face and transient score/weight state. The segment ledger in D0.3 gives the peak logical payload. Use the neutral split identity for an all-masked block.
- Depends on — ⇐ D0.1 | ⊗ D0.1

Oracle `_online` lines 103–136 and `_store` lines 140–147 establish the numeric contract. In base-2 units obtain the new maximum from the running maximum and this tile's maximum. Recenter the old mass and numerator by the same factor, then add the tile's contributions. For an all-empty partial, use a finite subtraction center while retaining the negative-infinite published maximum. Merge with the maximum of the valid partial maxima and weight each partial numerator and mass by its base-2 rescale to that maximum. Normalize once and form LSE from that maximum and the log₂ of the merged mass. A split active row has at least one visible key across its partitions. Reject BF16 row statistics, FP8, TF32 inputs and intermediate global probability output. The compiled dot's default input-precision attribute does not change the arithmetic of BF16 operands.

### D0.3 Indirect supply and grouped dot layout [VERIFY: none]

- Action — Gather a block of logical page IDs per consumer beat, reuse its widened channel-contiguous addresses across K and V, and lower the paired BF16 dots through the compiler-managed layouts of the Worked Example.
- Purpose — Batch independent address chains and avoid a page-ID reload for each operand or scalar row-at-a-time gathering.
- Trigger condition — A grouped tile consumes one KV page tile per dot pair. Issue order in oracle `_online` lines 117–135 is current-iteration page-vector load, current K and QK, row softmax/recenter, current V, then PV. There is no explicit empty-slot wait or independent producer in source. Gate the page, K and V loads with the data bounds, and use a separate score mask for the per-row causal bounds.
- Cost — Block-wide pointer and predicate vectors, compiler shared layout conversions and a tile-local probability exchange. The baseline local allocations and hardware bound are in the Worked Example.
- Depends on — ⇐ D0.2

[GATHER: prefetched] here means block-vector indices obtained as a batch before the same tile's dependent loads. The oracle supplies the current beat. Future-beat movement, if any, is a compiler-generated schedule to observe in D1.2. [SYNC: none] and [PHASE: none] describe the source's ordinary cooperative single CTA, with no specialized producer/consumer roles or staggered consumer warpgroups. Compiler-generated layout and TMA synchronization is internal to the CTA.

| MMA-to-MMA intermediate and consumer | Actual ownership / consumer view | Ruling and exchange access atoms | Falsification |
|---|---|---|---|
| QK score after softmax as BF16 P, consumed by PV A | Accumulator M owns flattened query/head and N owns key. PV A needs the same M and reduction K = key. Logical orientation matches. | [SOURCE: smem] Oracle lines 122–134 leave the layout to Triton. Offline SM100 TTGIR puts the BF16 conversion result from the MMA layout in a shared allocation and reloads it into the PV A fragment. PTX at line 134 uses matrix shared store and matrix shared load (STSM/LDSM families). The compiled mapping has a cross-lane exchange, so this configuration has no demonstrated pure fragment view. The dot consumes a loaded fragment. | Verify the conversion feeds PV A in compiler IR. A different lowering that proves a pure alias without cross-thread exchange and improves time without spilling goes back to meta for a contract amendment. A GLOBAL P buffer or scalarized shared round trip fails this form. |

The other compiler-managed surfaces are operand and epilogue staging, outside the MMA-to-MMA inventory. Offline TTGIR shows resident BF16 Q and current BF16 V through local allocations and matrix loads. K layout conversion and the output layout conversion can also generate cooperative staging. These surfaces implement the BF16 operand feed or final layout, with no user-declared extra exchange buffer. The D0.4 descriptor store uses its own mutually exclusive output staging. The direct path's QK feeds a SIMT reduction, so it adds no MMA-to-MMA ledger row.

Issue sequence and segmented live-set contract from oracle lines 111–136

| Segment | Logical co-residency and wait target |
|---|---|
| A, QK and softmax | Keep Q, the running FP32 numerator plus max/mass, current index/address state and one current score tile. The first iteration issues its own index/K supply. It has zero separately issued warm-up beats in source [ESTIMATE from loop order]. Score and softmax consume QK of the current iteration. Offline SM100 lowering uses warp MMA with normal dependency ordering, with no explicit group issue/wait distance to preserve. |
| B, pack and PV | Finish the FP32 sum and recenter before retiring the FP32 weight tile at the BF16 conversion. Keep one BF16 P exchange, the same tile's V face, the resident Q/state and the current row correction. PV consumes the current iteration's P and V. The following iteration needs this iteration's updated numerator and statistics. Do not carry both the upstream FP32 tile and the packed P across the loop back-edge. |
| Over budget | Release upstream score and weight values after their last use, then shorten the lifetimes of address and predicate tensors and check the staging depth in D1.2. If compiler-reported spilling remains, report the failed live-set assumption to meta with the settings and resource report. |

### D0.4 Fused empty-prefix ownership and store forms [VERIFY: correctness]

- Action — Give empty prefixes disjoint CTA ownership in the attention producer. Provide both oracle empty-store geometries and route a complete wide empty tile through the descriptor store. Use masked ordinary output stores at mixed or tail tiles and ordinary masked LSE stores throughout.
- Purpose — Avoid loading Q/K/V or reducing over keys for empty rows and make the dominant output traffic contiguous. Produce each empty value through one final write.
- Trigger condition — Determine emptiness from the request-local boundary `max(q_start, q_end − klen)`. For a multi-request program use the monotone request-prefix boundaries from `_zeros` lines 150–177. In the normal fused route map active suffix tiles by prefix counts from `_active_tile` lines 74–99. The Worked Example gives the dispatch and descriptor sizes. The direct query specialization bypasses these CTAs.
- Cost — CTA coverage over the full Q span with explicit empty masking and a separate active section of the same grid. Wide full-tile staging is zero BF16 data written into compiler-managed shared by cooperative stores and read out by the descriptor bulk output transfer. The descriptor write waits for its own staged tile to be consumed before reuse/exit. The only runtime source of the zeros is the current CTA's empty predicate and constant payload. Compare full and mixed tiles in smoke.
- Depends on — ⇐ D0.1 D0.2

[SYNC: none] for cross-role supply. The source uses `TensorDescriptor` and `Desc.store` (lines 170–177, 334–337), with no explicit remote role. Accept the written rectangle and masking with a poisoned destination probe, and inspect compiler IR for the output descriptor store if available. Reject extra prefill or a separate zeroing launch. Elementwise and descriptor stores handle different tile predicates in the oracle, with the policy threshold tunable in M1. [EXPR: A=TensorDescriptor / Desc.store and tl.store mask | B=tl.store with the same full-tile rectangle and no element mask in the proven-full branch | C=->]. Compare emitted descriptor and ordinary store families through a GPU job's compiler artefacts for an expressibility comparison.

### D0.5 Short-page SIMT specialization [VERIFY: correctness]

- Action — For tiny page lists give a real active query/head pair its own program and use FP32 vector reductions for both the logits and weighted value.
- Purpose — Use short reductions and preserve original BF16 data precision without padding a tensor-core tile for a few visible values.
- Trigger condition — Use the host whole-list short table and the one-row active mapping in the Worked Example. Within each request load the page vector as a batch, then K, then form weights, then use the same page addresses for V. One-key attention still computes LSE from its scaled Q·K logit and returns the selected V exactly.
- Cost — Separate Q and K loads per query head, with the tiny KV slices able to hit local cache. No probability exchange between MMAs. Statically sized masked reductions bound the SIMT work.
- Depends on — ⇐ D0.3 D0.4

[GATHER: prefetched] with current-beat issue order from `_short` lines 180–201. The index vector precedes both dependent loads. [SYNC: none] and [PHASE: none]. The FP32 multiply/reduce variant and grouped dot path are both native source forms with separate shape predicates. [EXPR: A=tl.sum and tl.dot with BF16 operands and out_dtype=tl.float32 | B=tl.sum of explicitly FP32 products | C=->]. Use the selected primitive printed from compiler IR in the GPU build probe.

### D0.6 Direct isolated-query specialization [VERIFY: correctness]

- Action — Use the oracle's one-dot path for a single request with very few queries and a modest KV list. Partition output channels across CTAs, take only the real heads from padded tensor-core logits, and reduce the weighted V fragment in FP32.
- Purpose — Parallelize the tiny active output along channels to extract more CTAs, and avoid ragged scheduler and online-loop overhead on this shape.
- Trigger condition — Apply the exact early-return dispatch in the Worked Example. The channel-zero CTA alone writes LSE. Use row-specific visibility on page, K and V loads and scores.
- Cost — Duplicate Q, K and score work across channel CTAs. The oracle trade buys more CTAs and contiguous disjoint V/output channel slices. The intermediate is QK into a SIMT consumer.
- Depends on — ⇐ D0.2 D0.3

[GATHER: prefetched] with current-beat issue order from `_direct_q` lines 39–71. The masked page vector supplies current K before QK and supplies the channel-sliced V after softmax. [SYNC: none] and [PHASE: none]. Start at the single-beat stage value and tile parameters in the Worked Example. There is no loop depth to sweep on this path.

### D0.7 Persistent long producer and merge geometry [VERIFY: correctness]

- Action — Flatten eligible active query tile/partition tasks across requests, stripe them over bounded persistent workers and keep the head group as the inner grid coordinate. Use the parallel per-request/head merge grid.
- Purpose — Distribute split work for scarce query rows while bounding the number of worker CTAs and letting unsplit requests complete in the producer.
- Trigger condition — The host marks the launch split-capable and caps the partition width/count as in the Worked Example. Each active worker uses prefix task counts to decode the request and strides through the flattened task index. Producer task count, merge count and scratch bounds share the partition rule.
- Cost — Prefix decoding and a strided task loop in the producer, plus a partition reduction in the join. Merge may launch CTAs for unsplit requests, where they immediately skip the scratch and destination.
- Depends on — ⇐ D0.1 D0.2 D0.3 D0.4

Oracle `_partition`, `_long_tasks`, `_long`, `_join` and the wrapper at lines 224–317 and 338–363 fix the ownership. The standard stream enforces ordering. [SYNC: none] and [PHASE: none] for cross-role CTA handoff. D1.3 may vary partition and worker exposure within the fixed decomposition and record ABI.

### M0 Gate

- [ ] Entry certificate. A whole-machine GPU smoke `PROBE PASS` records that the real short, grouped, wide-empty descriptor, direct, long and join forms lower and finish their launches on B200. No open placeholder may enter this row.
- [ ] [VERIFY: correctness] The frozen evaluator passes every workload and output. On the split route a GPU probe poisons scratch and destinations before entry, perturbs one visible V element in a known eligible request between two calls and checks the predicted O change with unchanged LSE. Use a late partition on the real split route. For the neutral partition check, use an eligible synthetic request with klen 513 and qlen 16 at the source split width. The final part is empty for the first 15 rows and visible to the last row [ESTIMATE from the causal bound]. This proves end-to-end dataflow for D0.1/D0.2/D0.7. Bit-identical consecutive failing extrema route first to written addresses, initialization and stream order.
- [ ] Source-conformance probe for D0.1/D0.4/D0.5/D0.6/D0.7. Observe `kernel_count`, `block_size` and `grid_size` from the real launches or GPU trace against the exact source-derived starting formulas in the Worked Example. Check one launch in each fused or direct route, producer plus join on the split route, and no extra fill. Probe both store branches with poison against the disjoint writer domains. These predicates are [ESTIMATE] from dispatch source. ARCH_REF has no banked launch signature, so the conformance records are student probe evidence, with no implied measured topology for T_b.
- [ ] Mechanism-verification line for D0.2/D0.3/D0.5/D0.6. GPU `PROBE PASS` exercises the real launches and checks emitted IR for two BF16→FP32 dots per grouped loop body, one on direct and zero on short [ESTIMATE from the source's dot forms]. Check a tile-wide index load before the dependent K and V feeds, with a single shared page-address expression per tile. The IR and a reordered/repeated page-list numerical probe together test the feed contract. [VERIFY: correctness] This is the runnable substitute for a `stall_long_sb` band. Neither reference banks stall counters or `tensor_pct`. The source's synchronous warp-dot schedule gives no async tensor overlap threshold to transcribe.
- [ ] Grouped exchange and resources. Compiler-report probe checks D0.3's shared P exchange at the starting config and reports shared bytes, registers/thread and spill loads/stores. At the starting config the report must show the P exchange and zero spill loads/stores, with `regs_per_thread <= 255` [ESTIMATE from source lowering and the SM100 architectural cap]. See the Worked Example for observed compile-only footprints and logical payloads. The offline compiler alone cannot attest a launch or an ARCH_REF measurement.

Apply these topology predicates at this gate only. If the verified grouped feed still loses overlap under the compiler-selected depth and the probe supports a reachable receiving lever, the performance-related symptom can pass to M1 D1.2 under the Rules. If D1.2 changes the depth and neither supply placement nor the symptom responds, the hypothesis is falsified. Correctness, writer continuity and structural completion require PASS. Other absent reference counters do not create hard gates. No absolute latency line applies at M0. Freeze the DPS signature and resource topology at M0 closure.

### D1.1 Empty-store dispatch threshold

- Action — Tune only the total-query cutoff for the existing narrow and wide empty-store variants. Use the Worked Example domain and preserve the full-tile descriptor and mixed/tail masked paths.
- Purpose — Trade CTA setup and masked writes against wide-tile throughput and descriptor overhead. Large empty prefixes dominate required writes.
- Trigger condition — Profile the large-output examples and the workloads that actually change variants at a candidate threshold. If two candidates select the same per-workload form, time the equivalent dispatch once.
- Cost — The wide variant consumes the compiler's bulk staging and reduces empty-CTA count. The narrow form increases CTAs and saves that staging. Compare matched B200 device spans and examine per-workload SOL score plus the full-group geomean. Keep the best accepted result and record the observed dispatch in a GPU job. [EXPR: A=ZQ: tl.constexpr and TensorDescriptor / Desc.store | B=tl.store with a complete tile and a disjoint writer predicate | C=->]. For this decision B is an expressibility fallback to inspect if A is unobservable, outside the threshold A/B domain.
- Depends on — ⇐ D0.4

### D1.2 Compiler staging over whole KV beats

- Action — Tune compiler staging for the loop supplying the grouped dots, preserving one page tile per consumer beat and the dependency targets in D0.3.
- Purpose — Hide gathered-operand latency on multi-beat paths while retaining occupancy and avoiding spills. Short paths and the isolated query preserve their source lowering.
- Trigger condition — The grouped path has multiple key beats, with split iterations contributing to the measured device span. Price the Worked Example domain, holding slice width and worker count fixed.
- Cost — Extra live operands or compiler staging may consume shared memory or registers. Discard options which spill or hurt the full group beyond noise. If changing the knob emits identical supply schedules and resource metadata, record the equivalent result once and retain the best measured equivalent. [EXPR: A=num_stages on the Triton launch | B=tl.range(..., num_stages=...) for the KV loop | C=->]. The GPU build probe prints the actual value and inspected loop IR or the compiler's failure. For a missing explicit wait control or layout-swizzle switch there is no independent sweep in this graph.
- Depends on — ⇐ D0.3 D0.7

### D1.3 Split exposure and worker budget

- Action — Price partition width and the existing effective-SM worker budget inside the same persistent producer and deterministic join. Use the Worked Example domain, with the winning stage configuration held fixed first.
- Purpose — Reduce underfilled waves and skew without inflating the scratch reduction or paying for unnecessary partitions.
- Trigger condition — Only a split-capable workload with eligible partitions can distinguish width settings. Test widths at the source worker budget, then test worker budgets at the winning width. If a cap changes partition width, compare the combined candidate as a single experiment and verify both decoding sites before using its timing. Retain the measured incumbent if the domain yields no gain.
- Cost — Smaller partitions increase merge and scratch traffic, while wider partitions lengthen producer work per task. Fewer workers lengthen each worker's stride loop. Print compiled partition width and launched workers, check producer/consumer agreement, and rank variants on the full group under the locked device timer. [EXPR: A=SPLIT: tl.constexpr and active_ctas launch grid | B=tl.range for the existing strided task loop | C=->].
- Depends on — ⇐ D0.1 D0.7 D1.2

### M1 Gate

- [ ] [VERIFY: correctness] Full-suite correctness and timing coverage with the DPS ABI and writer topology frozen in M0.
- [ ] Mechanism-verification line. GPU `PROBE PASS` records the selected ZQ/descriptor dispatch, grouped staging setting and split width/worker choices. Confirm the exact expected CTA and scratch-record differences from the source formulas in the Worked Example for a distinguishing variant of each lever. For staging, confirm the resource report/spill guard and record any changed placement or compile-equivalent result in compiler IR. For an unchanged incumbent include the comparison that shows why it was retained. Use the job's actual API/IR observables as expressibility evidence, and attach matched device measurement for attribution.
- [ ] Device geomean at or below 0.5467041419545887 ms [MEASURED, ARCH_REF board device geomean, job ID unavailable, parity divisor 1.0]. The raw KEEP watermark and official rank evidence still govern promotion. A passing device time with a missing mechanism reading requires mechanism attribution before phase closure. At this final gate resolve every deferred item as specified in Rules.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | v1 has no student trajectory to harvest | — | — |

## 5. Global correctness / performance gate

Use the existing SOL judge for both outputs. The frozen evaluator uses ten rounds and a per-output matched ratio of at least 0.99 for `abs(error) <= 0.01 + 0.01*abs(reference)` on finite values. Matching negative infinities are allowed by every group fixture. These are evaluator settings from `eval/leaderboard.py` and `eval/leaderboard/problem.json`. Require correct dtype, shape, finite active outputs, empty-row zeros and the exact negative-infinity mask. Verify full coverage for timing and use the evaluator's device metric and integrity checks.

| Symptom | Check in order |
|---|---|
| Empty rows carry stale data or active rows get overwritten | D0.4 request-local empty boundary, mixed-tile mask and unique writer domains. Check the descriptor alignment and randomized destination-offset handling. |
| LSE off by a constant/base conversion, output otherwise close | D0.1/D0.2 scale fold, split maximum/denominator domain, final log₂, then LSE writer arbitration on the direct path. |
| Split-only output is unchanged across input perturbations or contains NaN | D0.1/D0.7 scratch stride, active-local row and head mapping, complete writes before reads, neutral empty partition, and current stream. |
| Grouped device time high and supply seems late | D0.3 check index-vector→K/V dependency and same-iteration wait targets, then D1.2 compiler scheduling and spill. If advisory barrier-stall share is available and high, check actual issue-to-use distance and look for unnecessary synchronization first. High long scoreboard with ordinary barrier behavior points to the indirect load chain. |
| High shared wavefronts, if externally available | With bank conflicts check the compiler-selected swizzle/layout. With clean conflicts check scalarized conversions, repeated landing and redundant staging. The reference archives provide no admissible wavefront or stall bands. |
| Large-prefix time high or launch crash | D0.4 check full/mixed classification and descriptor dispatch, then D1.1 confirm traffic and occupancy on the affected shapes. The archived oracle trial 107942 reports runtime errors on two large-prefix shapes and one smaller grouped shape [MEASURED, official submission 107942]. Smoke those paths separately. |
| Long route dominates its device span | D1.3 attribute producer work, scratch bytes and join work using per-launch timing if available. Use total device span for KEEP. |

## 6. Rules

- Use the operator tree, the explicitly supplied oracle/source references, licensed local prior material and the SM100 Triton KB. Source reading and license-permitted reuse in the student's implementation are allowed. The existing seed remains the starting point. `prior/SOURCES.json` marks its license unknown, so carry the provenance and obtain a permitting license before lifting code from it into another implementation. Apply its documented mechanisms and comparisons to the supplied working tree. Keep the milestone free of implementation bodies. Public material may inform prose mechanisms, with GPU certification before a KB entry earns measured status. Reject copied online code in the milestone, KB, or probes and bypasses of frozen evaluation, input-derived work in the timed call, or official integrity rules.
- The unit of delivery can be one decision or a bundle. Submit the phase gate row alone. After green, a KEEP delivery marked `[CLOSES: M<k>-gate]` may reuse its reading for the separate gate row. Measure each delivery once, except pre-green build commits recorded NEUTRAL and checked by compile plus GPU probes. Record timings and claims with provenance. Bundle IDs use `+` and record shared resource budgets and knobs. A bundle's REVERT prices the composite entry and unbundling is the default retry. Keep the device-time watermark and ignore ordinary measurement noise. Post-green companion parts require compile and correctness PASS, with the performance account settled at phase closure.
- Mount each new launch-risk mechanism separately and smoke it immediately. If the same multi-decision bundle FAILs twice in a row, unbundle it and isolate the last risky mechanism. In a diagnostic branch only, a temporary masked-store replacement for descriptor writeback can isolate a reproducible descriptor failure. Declare `[PLACEHOLDER: D0.4 → descriptor store]` and restore it with `[RESTORED: D0.4]` before the M0 gate. Measure the restored real tree. Keep the prior best on later correctness or performance regression.
- Record PASS with one measured job line. Use N/A only to remove a preset line proven structurally inapplicable at runtime. DEFERRED requires all three conditions together. The reference reaches the predicate within the same resource envelope, or first-principles reachability applies when reference shape evidence is absent. Measurements show that local levers fail to move it, with a cause. A named later milestone owns a planned lever with a directional prediction. The receiving gate tests that prediction once. A failed prediction requires a final INFEASIBLE ruling or a meta correction to the contract. Correctness and structural completion are rigid. All deferred lines receive a final ruling in M1.
- INFEASIBLE requires a metric-by-metric reference comparison and a genuine reachability counter-proof. The driver can stop on meta's `cause_class: INFEASIBLE` only when reachability is BLOCKED and `floor_opt > target × 1.20` per policy. A reachable measured reference rejects that ruling. A lever whose source value lost the complete sweep while the gate still misses triggers meta's joint cross-layer verdict probe. A topology amendment belongs back in M0. Exhausted with a remaining rank gap is an input to meta diagnosis and patching.
- Use `[MEASURED, job N]` for banked job readings and `[ESTIMATE]` for analytic forecasts, candidate values and source-derived expectations. Hardware specifications and frozen evaluator/dispatch values cite their sources. Measure in the locked device window with the exact workload roster. Keep the official SOL score and full-coverage official result alongside the device geomean.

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

### Shape roster and active dispatch

Frozen definition and fixture facts from `eval/leaderboard/problem.json` and the two indptrs and page list of each archived fixture. H = 32 query heads, G = 8 KV heads, D = 128, PS = 1, grouping ratio = 4. Active Q is the sum of the request-local minima of query and KV lengths. Fused-short and fused-grouped each include the empty-row program range. The nominal B200 takes the split-capable route on wl37. Q = 0 returns before launching.

| Workload | Requests | Q | J | Cache pages | Active Q | Oracle route |
|---|---:|---:|---:|---:|---:|---|
| wl0 | 1 | 34 | 1 | 2 | 1 | fused-short |
| wl1 | 1 | 1 | 34 | 51 | 1 | direct |
| wl2 | 28 | 13515 | 28 | 2 | 28 | fused-grouped |
| wl3 | 32 | 12734 | 33 | 86 | 33 | fused-grouped |
| wl4 | 1 | 16 | 3 | 87 | 3 | fused-short |
| wl5 | 2 | 78 | 4 | 13719 | 4 | fused-short |
| wl6 | 52 | 10749 | 99 | 20585 | 97 | fused-grouped |
| wl7 | 11 | 8981 | 16 | 20585 | 16 | fused-grouped |
| wl8 | 30 | 4803 | 66 | 111721 | 66 | fused-grouped |
| wl9 | 40 | 8140 | 104 | 136181 | 92 | fused-grouped |
| wl10 | 3 | 202 | 7 | 174706 | 7 | fused-grouped |
| wl11 | 43 | 6558 | 101 | 175078 | 99 | fused-grouped |
| wl12 | 12 | 1286 | 35 | 178800 | 34 | fused-grouped |
| wl13 | 1 | 178 | 3 | 59402 | 3 | fused-short |
| wl14 | 4 | 70 | 13 | 222053 | 13 | fused-grouped |
| wl15 | 12 | 7009 | 30 | 70149 | 30 | fused-grouped |
| wl16 | 1 | 16384 | 3 | 25634 | 3 | fused-short |
| wl17 | 1 | 42 | 3 | 13719 | 3 | fused-short |
| wl18 | 1 | 398 | 3 | 14547 | 3 | fused-short |
| wl19 | 2 | 14 | 4 | 181871 | 4 | fused-short |
| wl20 | 16 | 6102 | 41 | 256226 | 39 | fused-grouped |
| wl21 | 7 | 7419 | 25 | 270692 | 25 | fused-grouped |
| wl22 | 1 | 2 | 3 | 13469 | 2 | fused-short |
| wl23 | 4 | 134 | 10 | 383616 | 10 | fused-grouped |
| wl24 | 38 | 7140 | 97 | 399096 | 97 | fused-grouped |
| wl25 | 1 | 10447 | 1 | 2 | 1 | fused-short |
| wl26 | 3 | 123 | 12 | 135698 | 12 | fused-grouped |
| wl27 | 26 | 7786 | 74 | 397053 | 74 | fused-grouped |
| wl28 | 1 | 2473 | 2 | 176551 | 2 | fused-short |
| wl29 | 20 | 2002 | 67 | 508530 | 56 | fused-grouped |
| wl30 | 1 | 30 | 1 | 2 | 1 | fused-short |
| wl31 | 7 | 10393 | 17 | 395233 | 17 | fused-grouped |
| wl32 | 10 | 4950 | 25 | 296392 | 25 | fused-grouped |
| wl33 | 1 | 1171 | 4 | 439455 | 4 | fused-short |
| wl34 | 1 | 5 | 2 | 682 | 2 | fused-short |
| wl35 | 41 | 8298 | 143 | 605498 | 142 | fused-grouped |
| wl36 | 1 | 17 | 2 | 552310 | 2 | fused-short |
| wl37 | 17 | 3478 | 2560 | 716370 | 40 | long + join |

### M0 starting values from the oracle call sites

The table provides source values for conformance [ESTIMATE from oracle dispatch for the corresponding GPU launches]. Four warps means 128 threads/CTA. The dot batch is one CTA, with hardware fragment assignment chosen by the compiler. No custom producer/consumer warp split is declared by the source.

| Route | Exact source configuration and launch shape |
|---|---|
| Direct | One request, Q ≤ 2 and 4 < J ≤ 64. Page width is next power of two of J with a floor of 16. Page widths 16/32/64 all use 32 output channels per CTA, 4 warps and explicit stage count 1. Grid is (4 channel groups, 8 KV heads, Q). QK M = 16 padded head rows, 4 real, reduction width D = 128. The real wl1 instantiates N = 64 and launches (4, 8, 1). |
| Fused short | For J = 0/1/2/3/4 the short width table is 1/1/2/4/4, respectively. HEADS = 1. Active range size is `min(Q,J) × 32`. Each program maps to one active query and one query head. The 4-warps launch uses compiler-default stages. |
| Fused grouped | M = 16 with flattened (4 query rows × 4 query heads sharing a KV head), D = 128. Active range size is `(ceil(min(Q,J)/4) + R − 1) × 8`. Source non-split dispatch is N = 32 for Q > 2 and N = 64 otherwise, both at 4 warps. The graded non-split grouped calls take N = 32 because wl1 exits via the direct branch. Request vectors in ragged scheduling pad to the next power of two of R. |
| Empty section | The fused and long producer grids append `ceil(Q/ZQ)` CTAs. ZQ = 1 when Q < 512 and 4 otherwise. The wide full tile uses a contiguous (Q × 32, 128) descriptor with (128, 1) strides and a (128, 128) BF16 tile. The other write cases use the same D0.4 masking rule. The threshold is tunable, measured round by round in D1.1. |
| Long producer | Host queries actual device SM count for J ≥ 512. The optional `FK_TARGET_SMS` budget is clamped to 1 through physical SM count, with unset or invalid values taking device count. Host uses this branch when the resulting effective SM budget S is at least 8. Set base width W = 128. The host part extent U is `min(ceil(J/W), S)` and cap C is S only when the uncapped extent exceeds S. For a request with 1 ≤ active ≤ 16 and klen ≥ 512, use width W, or the greater of W and `ceil(klen/(C×W))×W` when C is active, then `ceil(klen/width)` parts. Other requests use one part. The active CTA range is `8 × min(ceil(min(Q,J)/4) + R − 1 + 4×U, floor(S/8))`. Persistent task stride in tile/part units is the active range divided by 8. Q tiles have M = 16, split N = 64 and unsplit N = 32 even within the same long launch. Launch uses 4 warps. |
| Join | Grid (R, 32) with 4 warps and part reduction extent next power of two of U. Each CTA handles its request/head and iterates its active-local rows. The padded partition lanes are masked. Scratch shape is (U, R, 16, 32, 132) FP32. Last-axis offsets 0–127 are the numerator, 128 the base-2 maximum, 129 the mass, and 130–131 unread padding. |

The wrapper is oracle lines 319–373. Source constants are at lines 20–36, 215–219 and 224–317. The grouped and long launches omit an explicit stage setting. The local Triton 3.6 NVIDIA backend reports a default of 3 [ESTIMATE for the GPU job until its backend reports the same value]. It is a starting value, tunable and measured round by round in D1.2. The direct value of 1 describes a single-beat launch rather than a streaming loop. No independent wait-depth control, explicit swizzle setting or descriptor-fed MMA is specified in the source.

### Traffic, residency and resource account

- Let A be active Q, U_visible the number of distinct physical pages referenced by all visible positions, and F the total visible query-key pairs across requests before the head factor. Compulsory logical payload [ESTIMATE] is `8320×Q + 8192×A + 4096×U_visible` bytes plus up to `4×(J + 2×(R+1))` metadata bytes. That includes BF16 O and FP32 LSE for every row, Q only for active rows, and both compact referenced K/V faces. Count `16384×F` FLOPs for QK and PV at the frozen head/dimension sizes. This arithmetic omits padding, repeated operand loads and online softmax overhead. The nominal hardware ridge is about 292 FLOP/B [ESTIMATE, 2.25 PFLOP/s divided by 7.7 TB/s].
- wl16 writes 136,314,880 bytes of O/LSE even with three active rows. At nominal HBM peak this is a payload-only 0.0177 ms floor if all bytes reach HBM in the window [ESTIMATE, bytes divided by 7.7 TB/s]. wl25 writes 86,919,040 bytes of O/LSE. These are mandatory streaming writes with no reuse. The largest referenced K/V footprint is at most 10,407,936 bytes [ESTIMATE, wl37 has 2,541 distinct listed page IDs × 4,096 B]. Even wl1's 34 pairs over its 34 referenced pages reach only about 3.6 FLOP/B [ESTIMATE from the formula], the highest approximate compulsory intensity in the fixture scan. The named reference does not provide cache hit rate or a reread signature. The cacheable KV working set fits comfortably within the family capacity envelope, even though the allocated page capacity or streaming output may exceed it. The source dispatch needs no load-bearing inter-CTA residency contract or DRAM acceptance band.
- Per grouped CTA the logical resident payload is 4,096 B BF16 Q, 8,192 B FP32 numerator and 128 B FP32 max/mass [ESTIMATE, shape times element widths]. In segment A the largest current non-accumulator tile payload is 4,096 B FP32 score at N = 64 plus 16,384 B BF16 K during QK. In segment B expect at most 2,048 B BF16 packed P and 16,384 B BF16 V at N = 64, with the FP32 score lifetime retired by the pack. The transient non-accumulator budget is thus one 20 KiB tile payload peak, plus resident Q, index/predicate vectors and row scalars [ESTIMATE, excluding compiler padding, duplication and physical register assignment]. The packed shared P face is 1,024 B at N = 32 and 2,048 B at N = 64. The wide zero descriptor's staging face is 32,768 B [ESTIMATE, 128×128 BF16]. These are logical costs. Compiler allocation can alias staging across disjoint phases or branches.
- A local offline SM100 compile using Triton 3.6 and the oracle source with representative signatures produced shared metadata of 512 B for narrow short, 13,312 B for narrow grouped, 12,288 B for wl1 direct, 32,768 B for wide-short and the tested long producer, and zero for join. These are compile observations only. They support the M0 probe hypotheses [ESTIMATE for an actual GPU job]. The emitted grouped/direct BF16 instruction atom was warp MMA m16n8k16 with FP32 accumulation. Grouped P used STSM family writes and LDSM family reads at line 134, with an x2 write for the 32-key example and an x4 write for the 64-key example. Zero-store TTGIR stages the output constant and performs bulk local-to-global copy (line 172). D0.3 and D0.4 rely on these compiler-managed access families, with no exposed Triton access-atom control.
- wl37 has one eligible request with 1 active query and 2,509 keys. For S ≥ 20 the starting W gives 20 parts, a 32-lane logical part reduction and 640 valid records for this split request. The allocated scratch is 91,914,240 B [ESTIMATE, U=20 × 17 × 16 × 32 × 132 × 4]. The split records actually write and read 332,800 B in each direction [ESTIMATE, 640 records × 130 live floats × 4 B]. A partition that is allocated and causally empty for a row still writes its neutral record. Other requests finish through the producer when unsplit. Size the allocator by U and evaluate the merge by live records.

### M1 candidate domains and terminal experiment

| Decision | Source starting value and finite domain [ESTIMATE for resulting performance] | Scope of the priced comparison |
|---|---|---|
| D1.1 | Source cutoff 512. Try 256, 1,024, 4,096 and 16,385 as alternative cutoffs. The last value selects the already-delivered narrow variant on the entire fixed roster. | Use wl16 and wl25 for absolute output impact and the workloads straddling each cutoff for dispatch attribution. Check the full/mixed tile result and run the official group before keeping a change. |
| D1.2 | Source toolchain default starts at 3 for the grouped launches. Price 1, 2 and 3, with one supplied page tile per paired dot beat. | Start on multi-beat split producer wl37 and check one fused-grouped workload for codegen and any regressions. Evaluate an apparent win on the group. If the launch knob is compile-equivalent across all candidates, price an explicit loop-staging formulation once at the source depth and one neighboring depth. |
| D1.3 | Source W = 128 and S = device count. Price W from {64, 128, 256} at the source S, then S from {actual device count, approximately three quarters, approximately one half}, rounding reduced budgets down to a multiple of 8 with floor 8. | wl37 distinguishes the settings. Keep the split consumer's N = 64. Re-evaluate part and scratch bounds using the paired launch formulas after any cap shift. Use full-roster timing for a promoted variant. |

At the terminal experiment, compare the incumbent and each final correct variant on the frozen full-roster device timer and retain the fastest accepted configuration. Record the per-workload local SOL contribution using the frozen T_b and T_SOL and identify which remaining device spans account for the official rank gap. The phase closes with accepted levers or measured non-gains. Remaining rank gap after traversal, or an architecture-parity stop before traversal, goes into the meta handoff with the measured best and the unexecuted or exhausted decisions.
