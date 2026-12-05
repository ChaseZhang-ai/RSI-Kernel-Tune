# rsi-fb-019 milestone

## 0. Problem statement and target

target_ms: 1.9569179874062397
target_window: device

Causal paged multi-head latent attention prefill with shared compressed keys/values and separate positional keys. The goal is rank 1 on SOL-ExecBench B200 across the frozen workload group. The correctness gold is the eager definition in `eval/leaderboard/problem.json`. Run through `eval/bench.py` using the board workload definitions and CUPTI kernel-span timing.

**Timing anchor.** [MEASURED, job unrecorded] `arch_baseline.json:ms_device` is the board's frozen B200 T_b geomean, 1.9569179874062397 ms. The requested ARCH_REF device-parity threshold uses that value directly. `ref_baseline.json:ms_device` records the same board statistic in its separate library role. Report library improvement separately. The two archived fields coincide, and the archive does not carry a same-job reference comparison. The teacher's Triton warmstart supplies the architecture and has separate board and native profile evidence in the Worked Example. The device-parity stop is weaker than the leaderboard goal and takes precedence over the separate card seed of 0.0011783232 ms (configured in task.toml) when the driver reads this milestone. Assess rank using official per-workload SOL scores.

**Window.** `window.toml` gives both calls the same inputs and outputs, with DPS buffers supplied to the student. Each timed sample contains one call. Split production and merge are both within the CUPTI span. There are no priced asymmetries or banked reference segment times. Include any introduced work in the same span. Use the cold-L2 board protocol and report device geomean over the complete group.

**Hardware.** B200, SM100 (CC 10.0), with cold L2 at the start of each sample. [ESTIMATE] Specification envelope for resource and roofline calculations is 148 SMs, 8 TB/s HBM, about 2.25 PFLOP/s dense BF16, a 126 MB class L2, 65,536 32-bit registers/SM, 255 registers/thread, 228 KiB shared/SM and 227 KiB user shared/CTA. The board stack specifies fbtriton 3.7.1. The specification envelope comes from the local target profile and NVIDIA's hardware documentation. [B200 target profile](../../../../target/B200.json) · [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [NVIDIA HGX B200 specifications](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf)

## 1. Problem contract (Math Spec)

**Entry shape.** `run(q_nope, q_pe, ckv_cache, kpe_cache, qo_indptr, kv_indptr, kv_indices, sm_scale, output, lse)`. Positional DPS with in-place output stores.

| Tensor | Dtype | Dense layout |
| --- | --- | --- |
| q_nope, q_pe | BF16 | [Q,H,D], [Q,H,E] |
| ckv_cache, kpe_cache | BF16 | [P,page_size,D], [P,page_size,E] |
| qo_indptr, kv_indptr, kv_indices | INT32 | [B+1], [B+1], [K] |
| sm_scale | FP32 | scalar |
| output, lse | BF16, FP32 | [Q,H,D], [Q,H] |

For request b, let q0 and k0 be its pointer starts, and qlen and klen the corresponding differences of adjacent offsets. For local query i, head h and request-relative key j, gather the compressed row C and positional row E from the page named by the index at k0+j. A key is visible when it is inside the request and j ≤ klen−qlen+i. The logit for a visible key is sm_scale times the sum of the compressed and positional inner products for that query and head. The output is the sum of C weighted by natural softmax over those logits, rounded to BF16. LSE is log of the same exponential sum expressed in base two. There is one independent distribution per query and head. All heads share the same cache rows.

A request with no KV has zero output and negative-infinite LSE. A nonempty cache with an entirely masked row gives negative-infinite LSE and the eager definition's undefined softmax output (NaN). Preserve exact sentinel semantics where supported by the workload judge. An empty query interval writes no rows. Causality follows request-local position even when physical page IDs are repeated or reordered.

## 2. Decision DAG + phase order

**M0 → M1.** M0 establishes the full route map, producer–consumer handoff, precision and dataflow, then closes on correctness and structure. M1 prices stage depth and split width under the frozen topology. Full-group device geomean is the structural performance ladder. Per-workload SOL impact orders experiments and determines board progress.

**M0 build order.** Wire split producer → merge end to end with the actual ABI (D0.1) using the real numeric and gather forms in D0.2 and D0.3. Exercise nonempty and empty splits together. Mount route-specific grid and tiles (D0.4) with the appropriate arithmetic route (D0.5) and the wide operand exchange and issue order (D0.6) as each route is brought up. D0.4 ⊗ D0.5 ⊗ D0.6 is a performance companion group on the wide route. Compile and use focused layout or coverage probes between mounts. Smoke each newly mounted runtime-sensitive form in the whole delivery before adding another and smoke the final tree at real launch shapes. The M0 Gate is a separate action.

**M1 build order.** D1.1 prices pipeline depth on the existing dense routes. D1.2 independently prices partition count on split. Both depend on the completed M0 architecture. After their finite candidate sets, close M1 on the best eligible full-group tree. A remaining gap belongs to meta diagnosis, with the first discriminating failed measurement attached.

## 3. Decision details

### D0.1 Split and merge contract

- **Action** — Dispatch short-query long-prefix work as split production followed by a stable merge, and let every other route write DPS outputs directly. [VERIFY: correctness]
- **Purpose** — Expose independent key-range work when the query grid cannot fill the GPU.
- **Trigger condition** — Use the split branch of the call-site table in the Worked Example. Divide the live causal tile interval of each query CTA into contiguous ceil-divided ranges. Empty partitions still own a pair of partial stores.
- **Cost** — FP32 partial value and FP32 base-two LSE per row and partition, plus one launch and one full merge read. With row = token-major, head-minor, the scratch footprint is 4·Q·H·S·(D+1) bytes [ESTIMATE, ABI arithmetic].
- **Depends on** — ⇒ D0.2 D0.4 D1.2.

| Intermediate | Producer and layout in device global memory | Allocation and initialization | Consumer and order |
| --- | --- | --- | --- |
| Normalized partial value | Split prefill, plain store, row × partition × feature, FP32 | Entry allocates uninitialized scratch. Producer writes every valid row/partition, including zero value for empty work. | Merge loads contiguous features per partition on the same stream after the producer completes. |
| Base-two partial LSE | Split prefill, plain store, row × partition, FP32 | Entry allocates uninitialized scratch. Producer writes every valid row/partition, including negative infinity for empty work. | Merge loads every partition for the row on the same stream after the producer completes. |

Source: `warmstart.py`, split stores and merge, lines 131–161, and paired launches, lines 181–197 [ESTIMATE, source transcription for launch and ABI]. Cost and falsification at M0: each scratch value has exactly one producer and one merge consumer, and the split route emits exactly two named timed activities. Perturb real query or cache inputs and vary split occupancy with the same tensor addresses. A stale, untouched or constant output falsifies the handoff even when isolated kernels run. Scratch has no zero-fill launch.

### D0.2 Numeric domain and row state

- **Action** — Use FP32 stable online statistics and accumulation, convert only the tensor-path probability tile to BF16 for the value dot, and combine split results in base-two log space. [VERIFY: correctness]
- **Purpose** — Keep score, normalization and partial-merge work local while preserving dynamic range.
- **Trigger condition** — Every visible row. Fold the base change into the host scalar once per call. Preserve the live caller scale.
- **Cost** — FP32 max and normalizer per query-head row, one FP32 value accumulator per output element, and one BF16 probability tile at the value-dot boundary. Carry the scalar direct branch's probabilities in FP32 through its feature reduction.
- **Depends on** — ⇐ D0.1 ⇒ D0.5 D0.6.

Use a new row maximum after each tile and rescale the prior sum and prior value numerator by the same change of pivot. Normalize once on store. Merge normalizes weights proportional to the exponential of each partial LSE relative to the maximum partial LSE, then forms their weighted value sum and the combined LSE. Treat an all-empty partition set without undefined infinity subtraction. This fixes normalized FP32 partials plus base-two FP32 LSE. Unnormalized external numerators or natural-log partials would require a different ABI and merge. Reject both for this topology. Reject lower-precision LSE or accumulator and any precomputed per-request scale or state surviving a call. [ESTIMATE, source contract `warmstart.py` lines 48–72, 89–96, 112–161, 170–174] [EXPR: A=`tl.dot(..., out_dtype=tl.float32)` and `.to(tl.bfloat16)` | B=`tl.dot(..., acc=<fp32 tile>)` | C=->]. B is an alternate Triton surface for accumulation. Print the real operand and accumulator types from job compiler IR. The input operands are BF16 so the FP32 input-precision setting does not select TF32 arithmetic here.

### D0.3 Live paged feed and query ownership

- **Action** — Assign query tiles to requests on device and gather only the legal current key tile from the live page table, sharing CKV between score and value work. [VERIFY: correctness]
- **Purpose** — Keep page gathers, metadata lookup and causal pruning within the attention CTA.
- **Trigger condition** — Every call reads live metadata. The one-request branch reads the pointer pair directly. For multiple requests, count per-request query tiles, prefix-sum across a power-of-two padded batch and select the owner by its tile interval. Guard surplus grid slots and request-tail rows.
- **Cost** — Per-CTA metadata scan for ragged batches, a page-ID tile before feature loads, and one CKV and one KPE gather per live trip. The source uses one page list shared by the two streams. Launching a global pregather would add a launch and global materialization to this window. Reject that intermediate ABI.
- **Depends on** — ⇐ D0.1 ⇒ D0.4 D0.5 D0.6.

[GATHER: serial] applies to both CKV and KPE. Issue order in `warmstart.py` lines 40–60 and 97–111 is current tile page-ID vector → both current tile feature gathers. Within that group issue independent key lanes and contiguous features together. There is no source-level index prefetch before an empty-buffer wait. Direct relies on concurrent token/head CTAs and vector loads to hide latency. Tiled routes amortize the chain across packed heads and give compiler staging the opportunity to overlap supply across iterations. Predicate page IDs and feature gathers at the last valid request-level key, then apply the query-specific causal mask before the row reduction. Fresh metadata and the last visible key must move both outputs in the boundary probe.

[VERIFY: none] The automatic gate has no `stall_long_sb` route. The manually archived warmstart reading is advisory in §5. Verify the read/consumer dependence in compiled IR and with live-metadata changes. A source listing alone does not establish scheduled overlap.

### D0.4 Route map and CTA footprint

- **Action** — Select direct, short, split, medium and wide tiles from the entry shape and launch the source query/head or query-tile grid. [VERIFY: correctness] Use an instrumented launch-and-coverage probe with compiler metadata and real grid observations.
- **Purpose** — Match capacity to available query parallelism while sharing cache rows across heads on tiled paths.
- **Trigger condition** — Use the exact branch order, tile tuples and grids in the Worked Example. Shape metadata drives host dispatch while device indptr values drive ownership and causal extent.
- **Cost** — Padding at request boundaries. A tiled CTA carries only its own query rows and key trip. The wide path spends most shared capacity on its compiled operand staging, with one resident CTA per SM in the board replay [ESTIMATE, recorded bytes and SM capacity in the Worked Example].
- **Depends on** — ⇐ D0.1 D0.3 | ⊗ D0.5 D0.6 | ⇒ D1.1 D1.2.

Predicate at the starting configuration: per route observe `kernel_count`, `block_size = 32 × num_warps`, and `grid_size` equal to the Worked Example dispatch table [ESTIMATE, source launch arithmetic]. The warmstart native `wl0` trace independently checks the short branch [MEASURED, job 1796479994]. Probe the other routes against the source-derived launch counts because there is no matched board T_b signature for those routes. An unexpected launch, uncovered row or empty-slot write falsifies the mapping. Stage values in the table are **tunable, measured round by round in M1+**. Warps and tiles are the M0 starting architecture, with no post-freeze retile.

### D0.5 Query-stationary dot path and probability exchange

- **Action** — Keep the query tile and row state CTA-resident, reuse the live CKV tile in both score and value work, and keep one value accumulator across trips. [VERIFY: correctness] Use compiled-resource and local numeric probes.
- **Purpose** — Amortize page traffic across heads and avoid a separate score or probability launch.
- **Trigger condition** — Route by D0.4. Direct uses FP32 multiply/reductions. Narrow dots use query-head-major value accumulation. Wide dots use one feature-major value accumulator, with positional score as the starting compressed-score accumulator.
- **Cost** — Per-trip BF16 probability operand exchange and retained FP32 value state. Source orientations, payloads and compiler evidence are below and in the Worked Example.
- **Depends on** — ⇐ D0.2 D0.3 D0.4 | ⊗ D0.4 D0.6 | ⇒ D1.1.

| Tile and consumer | Actual producer orientation | Consumer operand orientation | Ruling and falsification |
| --- | --- | --- | --- |
| Narrow probability → value | M=query-head, N=key in score MMA, then FP32 row softmax and BF16 conversion | A=query-head × key | [SOURCE: smem] Orientation agrees. The accumulated score layout and A layout in the offline Triton short and medium compilations differ at the softmax/pack boundary. Use the observed CTA-local exchange through the compiler. A pure-view lane/element bijection plus a no-spill launch on the graded stack would falsify the reason for choosing the exchange. |
| Wide probability → value | M=query-head, N=key in score MMA, then FP32 row softmax and BF16 conversion | A=feature × key is CKV. Probability is B=key × query-head. | [SOURCE: smem] This consumer uses the probability tile with reversed axes. Offline IR shows the BF16 shared tile and a descriptor transpose. If actual compiled M/N ownership shows matching lanes with a direct alternate handoff, revise the ruling after a compiled-layout and launch probe. |
| Wide positional score → compressed score | M=query-head, N=key | Same M/N, accumulator input of compressed dot | Same FP32 accumulator dependency via `tl.dot(..., acc=)`. This is the C accumulator chain, with no A/B operand exchange to budget. Offline IR can materialize a transfer between score accumulators. Numerical and compiler probes must confirm the dependency. |

| Endorsed exchange surface | Source expression | Write family | Read family | Owner, lifetime and payload |
| --- | --- | --- | --- | --- |
| Narrow BF16 P | `warmstart.py` lines 124 and 129 | Matrix store in offline short/medium PTX | Matrix load into dot A in the same compilations | CTA, from current trip's conversion until current PV consumes it, 2·BM·BN bytes logical [ESTIMATE]. |
| Wide BF16 P | `warmstart.py` lines 124 and 127 | Shared element stores in offline wide PTX for the probability tile | MMA B shared-descriptor read | CTA, same lifetime with a transposed view, 2·BM·BN bytes logical [ESTIMATE]. |

The write/read families describe an offline SM100 `triton==3.5.0` source compilation for short, medium and a batch-one wide specialization [ESTIMATE, compiler-dependent interpretation]. Exact board access atoms and swizzle were not banked. Verify on the actual stack and record the missing footprint as an evidence gap if the artifacts are unavailable. Keep the compiler exchange as the only probability staging. Compiler-managed input staging for resident Q and streaming CKV/KPE, plus reduction workspace, belongs to the launch resource account, separate from the MMA-to-MMA exchange inventory. CKV can have multiple compiler views of the same loaded values. The structural predicate is one per-trip CKV gather in the dataflow, feeding both dots, and one softmax-to-PV handoff. Resource bounds apply at M0, then stage-driven allocation drift is checked by M1. [EXPR: A=`tl.dot(probabilities, ck, acc=...)` / `tl.dot(tl.trans(ck), tl.trans(probabilities), acc=...)` | B=`tl.permute(..., (1, 0))` for the wide operand view | C=->]. Record actual IR operand types, axes and exchange paths in the probe job.

### D0.6 Issue order and segmented live set

- **Action** — Preserve the per-tile score → row update → value chain and the wide form's single-buffered, feature-major value recurrence. [VERIFY: correctness] The smoke and mechanism probe read compiler launch resources and scheduled IR in addition to output values.
- **Purpose** — Leave room for compiler scheduling of the next supply while avoiding a second wide accumulator.
- **Trigger condition** — Wide source selects its accumulation orientation and `tl.range(disallow_acc_multi_buffer=True)`; medium starts pipelined with its ordinary accumulator. [SYNC: none] No explicit producer/consumer warp role in source. [PHASE: none] No alternating same-role consumer groups. Compiler-generated synchronization and row reductions occur within the CTA.
- **Cost** — At most one logical live FP32 value tile across trip boundaries. Tile-dependent transient budget and resource caps are in the Worked Example.
- **Depends on** — ⇐ D0.2 D0.3 D0.4 D0.5 | ⊗ D0.4 D0.5 | ⇒ D1.1.

**Segment A, supply and score** [ESTIMATE, source `warmstart.py` lines 89–116]. Q lives across trips. Read page IDs of tile t before fetching its CKV/KPE. Score for tile t consumes tile t operands as soon as ready. Wide positional MMA for t precedes and supplies the initial FP32 accumulator of the compressed MMA for t. Narrow source forms the two scores independently and combines them for t. Prior PV state from t−1 is live up to the update in Segment B, beside the score and addressing fragments.

**Segment B, softmax and PV** [ESTIMATE, source lines 117–132]. Softmax for t waits on score t, consumes it once and produces BF16 P for PV t. PV t waits on P t, the same CKV t and completed PV state t−1. The change of scale consumes the old value state as PV t's accumulator input. The BF16 conversion ends the FP32 probability live range after its FP32 contribution to the sum. End KPE and page/address live ranges after their last consumers. The tail waits for the final PV before normalization and store. There is no explicit cross-iteration async wait or prologue in source. The offline wide specialization shows immediate compiler waits for each of the two score dots and the PV dot of the current trip. It does not establish a measured next-tile overlap on the board. Source-explicit warmup is zero beats. Preserve independent supply motion allowed by the compiler, and measure actual generated prologue/wait behavior at the staged start. Do not introduce explicit wait-depth or swizzle knobs where the plain Triton source exposes none.

**Over budget.** Shorten address and FP32 softmax live ranges first, then inspect layouts for duplicate CKV loads or a second wide value accumulator. Probe the starting knob values and report allocation plus spill count. Persisting spills after these fixes falsify the live-set budget and go to meta for contract review. The benefit of the D0.4 ⊗ D0.5 ⊗ D0.6 wide group is realized only when D0.6 completes the wide schedule: packed dots share a fetched CKV operand and the transposed recurrence avoids a second live wide accumulator. [EXPR: A=`tl.range(..., disallow_acc_multi_buffer=True)` | B=`tl.range(...)` with a single loop-carried FP32 value tile | C=->]. B needs compiler proof of the same single-buffered recurrence before it can satisfy the contract.

### M0 Gate

- [ ] Entry certificate. Whole-machine B200 smoke at real shapes for every delivery route and both split launches. Each lowers and completes. Record a job-backed `PROBE PASS` for the complete smoke. Archive the job and clear the placeholder ledger before submitting the gate.
- [ ] [VERIFY: correctness] Both DPS outputs pass the frozen full-group judge. D0.1 split rows respond to query and cache changes, with the expected scratch overwrite and empty-partition sentinels confirmed by a device probe.
- [ ] [VERIFY: correctness] D0.4 launch-and-coverage probe PASS. Observe the `kernel_count`, `block_size` and `grid_size` predicates in D0.1/D0.4 at the starting configuration. [MEASURED, job 1796479994] Warmstart short control uses one `_prefill` activity per call, grid (33,1,1) and block (256,1,1) on wl0. [ESTIMATE] Other launch footprints follow directly from the source call-site table. Print launch records from the job.
- [ ] [VERIFY: correctness] Mechanism-verification line for D0.3/D0.5/D0.6. A B200 job probe compares the real masked dot path to the numeric gold and checks the compiled dataflow. Require three BF16 matrix products per live score/value iteration on tensor routes (two score and one value), one current-trip global CKV input tile feeding both contracted consumers, one BF16 probability handoff, and one carried FP32 value tile. [ESTIMATE, source math and live-set account] This catches a scalar tiled fallback and breaks in CKV reuse. Require compiler `regs_per_thread <= 255`, `smem_static + smem_dynamic <= 232448 B`, and observable `n_spills == 0` [ESTIMATE, hardware cap and no-local-round-trip intent]. Use compiled kernel resource metadata from the actual smoke. Record `wl0` measured warmstart resources and the board wide replay footprint as starting-stack comparisons, with different-compiler differences attributed explicitly.

The archived NCU reading is for warmstart wl0 only. Board T_b has no profile and the automatic run has neither a comparable NCU collection path nor a SASS census. The mechanism probe above substitutes for unavailable tensor utilization, wavefront and scoreboard lines. It does not certify instruction overlap or bank-conflict rate. A mechanism miss alongside correct output must be attributed before closure. No absolute time at M0.

### D1.1 Supply depth within the same key trip

- **Action** — Price staging depth without changing the per-trip key tile, the exchange path or the accumulator topology.
- **Purpose** — Check whether increased operand overlap is worth the shared footprint given the target compiler's schedule.
- **Trigger condition** — For medium and wide if long workloads remain expensive or generated supply has little lookahead, use the source's two-stage control and compare one stage on both, then three stages only if the compiled resource cap permits and the consumer trip still matches the supply tile [ESTIMATE, one step either side of source]. Keep direct, short and split at their starting depth where short trips or small masks give little steady-state pipeline. If trip and supply granularity differ in the generated control, price a joint coarse/coarse versus fine/fine verdict probe for meta before attributing anything to stage depth alone.
- **Cost** — Each extra fully buffered BF16 cache trip adds up to 2·BN·(D+E) bytes of logical staging [ESTIMATE, shape arithmetic]. Keep the single carried wide accumulator and check spills and resource occupancy. [EXPR: A=`num_stages` launch option | B=`tl.range(..., num_stages=...)` | C=->]. Print effective stage behavior and compiler resource deltas. A knob with unchanged compiled supply behavior is an inert result.
- **Depends on** — ⇐ D0.4 D0.5 D0.6.

Price each legal candidate against the retained control on B200 with same-job runs of both student variants. Compare medium and wide workloads separately first, then confirm the selected table with full-group correctness and timing. Keep a depth change only when the generated pipeline responds and device timing improves beyond noise, with full-group KEEP. A failed launch on the stock stack goes through §6. If the full sweep misses its gate and the source depth lost, send the joint granularity test and resource observations to meta. A losing joint test leaves the measured winner and an open source-scheduling question.

### D1.2 Split work versus merge cost

- **Action** — Tune the partition count on the existing split producer and merge ABI together.
- **Purpose** — Fill idle SMs on long-prefix calls while cutting partial traffic for empty or tiny partitions.
- **Trigger condition** — Split branch only. Compare source S with S/2 and S/4 when these remain ≥2 and with min(32, 2·S) if distinct [ESTIMATE, adjacent power-of-two candidates and source cap]. Price long- and short-request mixtures with the split route active. Keep the source policy if alternatives regress or generate missing samples.
- **Cost** — Producer grid and scratch traffic scale with S. Each extra partition adds 4·Q·H·(D+1) bytes of scratch capacity and an equal logical merge read, even if its segment is empty [ESTIMATE, D0.1 ABI]. Only select a value based on the complete producer-plus-merge span. [EXPR: A=`SPLIT: tl.constexpr` and `grid=(total, partitions)` | B=`tl.num_programs(1)` for the producer partition grid extent while the merge retains compile-time reduction width | C=->]. Print actual launch grid, scratch shapes and effective merge width.
- **Depends on** — ⇐ D0.1 D0.3 D0.4.

### M1 Gate

- [ ] [VERIFY: correctness] Full-group correctness and valid CUPTI activities. Each planned trial has a job reading, or a documented compile/resource rejection. Keep the best eligible tree using measured paired comparisons with the source-setting control.
- [ ] [VERIFY: correctness] Mechanism-verification line. Compiler-report/probe PASS for the selected stages and split count. If staging wins, show changed staged supply or its compiler footprint for the respective trip and no new spills. If split count wins, observe an exact proportional change in grid extent and partial bytes as predicted by D1.2, with the two activities intact and both outputs correct. If the source settings win, verify the control's active route footprints and attach the measured reason each alternative lost. [ESTIMATE, tile staging and split ABI arithmetic] No automatic tensor/stall proxy.
- [ ] Whole-group device geomean ≤ 1.9569179874062397 ms. [MEASURED, job unrecorded, ARCH_REF `ms_device`] Final structural performance ladder at parity. Record official mean SOL and the board rank gap separately, using valid times for every workload. When the mechanism line misses, attribute the pass on time before closing.

**Gate four-state ruling.** PASS records one line with measurement and job. DEFERRED requires all of same-envelope measured reachability, local measured nonresponse with an explanation, and a named later milestone and mechanism that can change the metric. The receiving gate falsifies the hypothesis if the mechanism lands and the metric still fails. Reissue all evidence at each hop, and only defer a metric with a real receiving lever. Correctness and structural completion are rigid. INFEASIBLE requires the §6 counter-proof. N/A removes a structurally inapplicable line only when discovered at runtime. Inapplicable counters identified at authoring are already excluded. No authored predicate is pre-judged PASS. Resolve all open lines at the last gate as PASS or INFEASIBLE, recording any proxy absorbed by a higher-level reading.

## 4. Known dead ends

| Decision | Symptom | Trigger iteration | Retry precondition |
| --- | --- | --- | --- |
| — | No student trajectory for this milestone | — | — |

## 5. Global correctness / performance gate

Use the frozen definition and every workload's resolved SOL tolerance for each output and round. [ESTIMATE, evaluator contract read from `eval/leaderboard.py` and workload tolerance overrides] The finite acceptance rule is `abs(error) <= 0.01 + 0.01 * abs(ref)` with matched fraction at least 0.99, and matching negative infinities are enabled for this workload group. Both buffers must be populated in place. Validate mixed request lengths, boundary masks, reordered/repeated page IDs, empty splits and same-pointer metadata changes. Require valid CUPTI timings on all listed workloads. Rank by the arithmetic mean of official scores using each workload's own frozen T_b and T_SOL. The loop's geomean compares to the ARCH_REF device anchor.

| Advisory signal | Diagnosis order |
| --- | --- |
| Correct LSE, wrong output | Check CKV value reuse, probability cast and feature-major return orientation, then merge weighting. |
| Both outputs fail at sequence boundaries | Check ownership, right-aligned mask, local key offsets and live metadata. Test split producer overwrite and stream order before changing numerics. |
| Low tensor activity with high barrier stalls | Check actual wait targets first, then whether anything independent is scheduled between issue and wait. For the source-style compiler lowering check for extra reductions or staging barriers. Treat barrier share as advisory. |
| Low tensor activity with high long scoreboard and ordinary barrier traffic | Inspect page-ID-to-feature dependence, vector feature loads and compiler scheduling. Identify the applicable key-trip stage before increasing depth. |
| Low tensor activity with ordinary barrier, scoreboard and bytes | Check dot lowering and operand layout, then supply lookahead and CTA tails. There is no manual ping-pong phase to reproduce. |
| High shared conflict count | Inspect physical layout and compiler access families on the probability exchange. |
| High shared wavefront volume with clean conflicts | Check scalarization, repeated landing, or redundant CKV/probability staging before changing layout. |
| High local-memory traffic or compile-resource failure | Check co-residency per segment, single-buffer lowering and shared size. Distinguish wheel incompatibility from genuine allocation limits. |
| Split path improves producer and slows span | Price merge read/write traffic including all empty slots. Apply D1.2 to the pair. |

**Advisory profile scope.** [MEASURED, job 1796479994] Warmstart wl0 on upstream Triton 3.5.0 had tensor utilization median 1.385%, DRAM throughput 0.915%, long-scoreboard ratio 3.075 and barrier ratio 0.775. Median DRAM reads were 668,416 B. Local load/store sectors were zero. These are short-route diagnostic readings on a mostly empty grid and do not transfer to the wide case or serve as T_b health bands.

## 6. Rules

- Before first green use compile plus a local GPU probe per build step. Build substeps are NEUTRAL checkpoints. A gate is submitted alone, with whole-machine smoke before M0. After green every changed tree is evaluated, with an existing KEEP reading reusable for an unchanged notes-only gate. A KEEP delivery annotated `[CLOSES: M<k>-gate]` can create a separate gate row with the same reading.
- Deliver in any dependency-respecting slices. For a split companion group declare `part k of n` in the first sentence of change, with n ≤ 4 per policy. Post-green intermediate commits inside it need coarse hygiene (compile + correctness PASS). Bundle records join decision IDs with `+` and record shared registers, shared memory, synchronization and knobs. A failed bundle is one composite dead-end entry and is reverted as a unit. Unbundle before retrying, or document the changed precondition.
- If the same build bundle FAILs twice, unbundle and isolate the failing mount. A temporary conservative fallback is permitted only on that failure path, to recover local smoke or correctness, followed by restoration one change at a time. For a wide compiler failure, first rerun the exact geometry using the board-compatible compiler. Then isolate the wide lowering with a real-shape compile/smoke and bring the evidence to meta if the two stacks remain incompatible. If isolation needs a conservative placeholder, log `[PLACEHOLDER: <decision> → <real form>]` and clear it with `[RESTORED: <decision>]` on restoration. The gate requires all real forms restored.
- Except for declared intermediate companion commits, revert regressions beyond the template's approximately 1% measurement noise [ESTIMATE, template A.6 convention]. Record one measured reading per evaluated tree, preserve the best correct tree, and do not refine differences within noise. After M0 freeze the DPS signature and resource topology. Later work prices the declared levers. A topology change requires an M0 amendment through meta.
- Use `[MEASURED, job …]` for actual readings and cite the board result or archive when a local job ID is absent. `[ESTIMATE]` identifies arithmetic, specified resource envelopes, and source or compiler-derived expectations awaiting GPU verification. Read licensed local sources from the provided reference and prior allowlists, the card and its eval, and this SM100 Triton KB. The teacher oracle is read under the teacher role. `prior/kernel.py` is the preserved warmstart and has unknown licence per `prior/SOURCES.json`. Reuse its decisions, with no incorporation of that source body under the current manifest. Other existing code can be incorporated only when the manifest establishes permission. Public online material can inform mechanisms. Online code does not enter the milestone, KB, or probes. Certify mechanism claims on the graded GPU before promoting them to KB evidence. Reject unlicensed copying, fenced paths, timing or evaluation tampering, hidden work, and metadata caches keyed by input identity.
- Submit one Python `submission.py` with top-level positional DPS entry, Triton kernels, and only the card's allowed dependencies. No FlashInfer, FlashAttention, FlashMLA or DeepGEMM imports. No timing monkey patches, out-of-window streams, background work, lazy outputs or invalid constant results.
- INFEASIBLE needs a metric-by-metric reference comparison and a reachability counter-proof. Same-envelope reference success defeats the claim. A stop goes through meta diagnosis `cause_class: INFEASIBLE` only with reachability BLOCKED and `floor_opt > target × 1.20` [ESTIMATE, template policy threshold]. If reachability is OPEN, continue within the graph or submit a diagnosis after it is exhausted.

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources does not support
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.
>
> Correctness lines and structural completion items are not subject to tightness tiers — rigid /
> binary throughout, with no relaxed version and no deferral.

## Worked Example

**Frozen group.** [ESTIMATE, values read from card and prior manifest, not performance measurements] H=16, D=512, E=64, page size 1. The card's wl0–wl37 have Q=1–16,384, K=5–17,759, B=1–56, and P=989,669. Every exact axis tuple and frozen score constant is in `eval/leaderboard/problem.json` and the injected `prior.md`. Use all workloads. The launch table gives the complete ordered specialization rules without peeking at device contents on the host.

| Order and shape predicate | Route | (BM rows, BN keys, num_warps, initial num_stages) | Grid and launches |
| --- | --- | --- | --- |
| Q=0 | return | — | no launch |
| K≤16 | direct | (1, max(4,next power of two of K), 4, 1) | (Q,16), one scalar reduction launch |
| Q≤128 and K>256 | split | (16,32,4,1) | (Q,S), then (Q,16) merge with four warps and initial one stage |
| Remaining Q≤128 | short | (16,32,4,1) when K≤32, (16,64,8,1) when 32<K≤64, (16,128,8,1) otherwise | (Q,), one tiled launch |
| 128<Q<512 | medium | (32,32,4,2) | (ceil(Q/2)+B−1,), one tiled launch |
| Q≥512 | wide | (64,64,8,2) | (ceil(Q/4)+B−1,), one tiled launch |

All table values [ESTIMATE, exact source settings from `warmstart.py:_TILES` and `run`, lines 11–21 and 164–209]. S starts at min(32, next power of two of max(2,ceil(4·device SM count/Q))). Query the device SM count and apply the source's optional `FK_TARGET_SMS` clamp to [1, actual SMs]. `wl16` with Q=22 and K=17,759 selects S=32 on 148 SMs, for a 704-CTA split launch and 352 merge CTAs, with 23,113,728 bytes of partial scratch [ESTIMATE, call-site formula and ABI]. Inspect the whole two-activity span.

**Staging and live-set bill.** [ESTIMATE, shape arithmetic] Q/positional Q logical payload is 2·BM·(D+E) bytes, one streamed CKV/KPE payload is 2·BN·(D+E) bytes, and BF16 P is 2·BM·BN bytes. In wide these are 73,728 B, 73,728 B per trip and 8,192 B respectively, before lifetime reuse, padding or replication. The wide FP32 value tile has 32,768 words and narrow tiles have BM·D words. The source carries one such accumulator. On the logical PV dependency, retain the rescaled previous value only as the accumulator input of the current PV dot. A wide FP32 score tile is 4,096 words. For Segment A the unreplicated non-accumulator logical cap is one query payload, one current key payload plus one payload per compiler lookahead trip, BN index words and BM row-address words. For Segment B the cap retains the current CKV tile, resident query, lookahead payload, at most one FP32 softmax tile before packing, one BF16 P tile during conversion, and three BM-word FP32 row vectors (maximum, normalizer, rescale). The old FP32 probability tile and KPE die at their last use. For wide with one trip of lookahead, these logical caps are 55,424 and 59,584 32-bit words respectively, including packed/smem/TMEM values as appropriate. These are logical live sets across spaces, with no allocation split imposed on compiler registers. Read actual `regs_per_thread`, local spills and allocated shared bytes. The native short control on wl0 has 158 regs/thread, 149,504 B of dynamic shared and 0 B static [MEASURED, job 1796479994]. The separate fbtriton replay reports 221,736 shared bytes on the two-stage wide variant [MEASURED, reference-review.md archived replay, job unrecorded]. One such allocation fits in 228 KiB and a second does not. Offline upstream SM100 compilation of selected source specializations showed narrow warp MMA `m16n8k16` BF16 and wide fifth-generation BF16 MMA with K steps of 16 [ESTIMATE, PTX/IR observation for specific offline variants]. The corresponding wide score tile is logically 64×64 and single CTA. Lowering selection and physical allocation are compiler results. The replay with fbtriton compiled its full set, whereas some upstream wide specializations failed per the reference review.

**Residency ruling.** [ESTIMATE, shape and hardware arithmetic] Distinct touched CKV/KPE footprint is at most 17,759·1,152 B = 20,458,368 B. The full physical cache size is irrelevant to that bound because each call reads only referenced pages. Per visible query-key pair over all heads, tensor work is 2·16·(2·512+64)=34,816 FLOPs. With ideal inter-CTA reuse, compulsory bytes are at least 2·Q·16·(2·512+64)+4·Q·16 plus one touch of each distinct visible cache page and live INT32 metadata. Using distinct pages and a full causal span as the traffic model gives about 16 FLOP/B on wl1, about 17 FLOP/B on wl0 and roughly 7,918 FLOP/B on the single-request wl25. For these cases use Q·(2K−Q+1)/2 visible pairs and model the first K page references as distinct. The dense BF16 versus HBM ridge is about 281 FLOP/B. Short requests can be feed or launch bound. Long requests have enough theoretical reuse to be compute bound on compulsory traffic. In wl25, streaming each tile's live prefix from HBM independently would reread aggregate CKV/KPE roughly 2,049 times relative to one touch per key. Its referenced cache arrays together are only about 19 MB and fit in nominal L2 within the call. There is no measured hit-rate signature establishing a mandatory raster and no residency hard line. Use bytes and scheduling only for attribution.

**Board context.** [MEASURED, official result 107558 in the injected prior] Warmstart passed all 38 and scored 0.970082 SOL, with 48.527 µs board latency. [MEASURED, official result 103897 in the frozen 2026-12-05 prior] The archived leader was at 0.992937 SOL and 15.986 µs. These are separate leaderboard results and do not replace the ARCH_REF stop anchor. Use actual paired per-workload device deltas to rank work. [ESTIMATE, frozen score formula applied near T_SOL] An extra 5 µs on wl1 at the bound costs about 0.000300 aggregate SOL, compared with about 0.000001 for wl25. Include wl0, wl17, wl21 and wl23 in B200 smoke coverage for one-request compile/run issues, wl16 for split handoff, and long wide calls for resource pressure. The full evaluation remains the deciding coverage.
