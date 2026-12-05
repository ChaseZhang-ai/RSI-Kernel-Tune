# rsi-fb-019 milestone

## 0. Problem statement and target

Batched causal MLA prefill reads a page-size-one KV cache. Each query head has a content and a positional component. CKV supplies the content key and the value, and KPE supplies the positional key. The frozen card and the route of every workload are in the Worked Example. The correctness golden is the eager FP32 Torch definition embedded in `eval/leaderboard/problem.json`, run by `eval/bench.py` through the SOL judge in `eval/leaderboard.py`.

target_ms: 1.9569179874062397
target_window: device

- **ARCH_REF and equivalence.** [MEASURED] `arch_baseline.json:ms_device` records 1.9569179874062397 ms for board scoring baseline T_b, the geometric mean across the frozen B200 group. The archive has no job ID. The configured parity calculation divides this device reading by 1.0. The timing archive supplies the target. The local warmstart supplies the architecture taught below.
- **REF_BASELINE and rank.** [MEASURED, job 1796497370] The validated local control has 0.0466 ms device and 0.0926 ms end-to-end geomeans. Use its device times for improvement attribution and the full-card mean SOL score to judge rank progress. [MEASURED] The archived board result cited in the task's `prior.md` gives the historical leader (103897) 0.992937 SOL and the warmstart (107558) 0.970082 SOL. The objective is first place by mean SOL. The validated control already clears device parity with T_b, so the configured driver may stop before the rank objective is reached.
- **WINDOW.** Each sample makes one call with identical logical inputs and outputs. Both paths provide the metadata at entry and the student writes DPS outputs. There are no priced asymmetries or banked per-kernel tables. Every actual student launch, including partition production and merge, belongs to the device sample. Record end-to-end timings independently. This run supplies no NCU collection path or Triton SASS census. Where a source-only constraint has a meaningful runtime substitute, the gate uses a GPU probe or CUPTI.
- **Hardware.** B200 SM100 (CC 10.0, accelerated ISA `sm_100a`), 148 SMs, 32 threads per warp, 8 TB/s nominal HBM and 2.25 PFLOP/s nominal dense BF16 tensor throughput. The device has about 126 MB of L2, flushed before each timed call, 64 Ki 32-bit registers per SM (255 per thread max), and 228 KiB shared per SM (227 KiB addressable per CTA). The card locks SM/memory clocks at 1500/3996 MHz (`target/B200.json`). Hardware specs are ceilings. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) · [NVIDIA HGX B200 specs](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf) · [B200 L2 and compute specifications](https://jax-ml.github.io/scaling-book/gpus/)
- **MMA envelope.** The source specifies logical BF16 dot tiles and FP32 accumulation. It leaves the hardware atom, fragment allocation and wait placement to the SM100 Triton compiler. No fixed instruction-level atom can be transcribed from the Python call site. Read the emitted dot lowering in an SM100 compile probe if that distinction affects diagnosis. See `hw_kb/triton/sm100/dot_tile_and_warp_count.md`.

## 1. Problem contract (Math Spec)

Let Q be the total query tokens, H the number of heads, C and E the content and positional widths, P the number of allocated pages and R the number of requests. At page size one the page index selects a single KV row. Dense tensors are row-major with the last dimension contiguous.

| Positional arguments, in order | Shape | Dtype |
|---|---|---|
| q_nope | [Q,H,C] | BF16 |
| q_pe | [Q,H,E] | BF16 |
| ckv_cache | [P,page_size,C] | BF16 |
| kpe_cache | [P,page_size,E] | BF16 |
| qo_indptr | [R+1] | INT32 |
| kv_indptr | [R+1] | INT32 |
| kv_indices | [number of page references] | INT32 |
| sm_scale | scalar | FP32 value |
| output | [Q,H,C] | BF16 |
| lse | [Q,H] | FP32 |

For request b let q and k be the lengths of its query and KV intervals in the two indptrs. For local query i the visible logical positions are j in [0,k) with j ≤ k−q+i. Let c(j) and e(j) be the cache rows selected by `kv_indices[kv_indptr[b] + j]`. Repeated IDs contribute separately, and physical ID order has no effect on causal position. For a visible key and head h the logit is sm_scale times the sum of inner products of the corresponding content and positional vectors. The output is the softmax-weighted sum of c(j) over visible j and LSE is log₂ of the sum of the exponentials of the same logits.

Empty query intervals write no rows. Empty KV intervals yield zero output and negative-infinite LSE. If an auxiliary input has KV entries but no visible key for a query, the eager definition has undefined softmax (NaN output, negative-infinite LSE). The official judge still requires valid outputs on all frozen workloads. A wrong answer with finite values often comes from causal alignment to the wrong end of the request, crossing an indptr boundary, weighting with rounded probability mass, or reporting natural-log LSE.

For a logical KV subset a, write its normalized output O_a and its log normalizer L_a in base two. Summing the unnormalized values and scalar normalizers over disjoint subsets gives O = Σ_a 2^(L_a−L) O_a and L = log₂ Σ_a 2^L_a. An empty subset contributes zero mass and zero value. This identity applies regardless of how subsets are formed.

## 2. Decision DAG + phase order

**M0 → M1.** M0 mounts the final dataflow, dispatch and operating shape. First wire **dataflow end to end**, including the real split producer and merge ABI (D0.1 with the dispatch and arithmetic provided by D0.2–D0.4). Verify split writes, including inactive partitions, with the real consumer before closing the full assembly. Mount live metadata and indirect supply, then the range-bounded online loop with its per-route dot orientations and wide live-trip guard (D0.5–D0.7). These are assembly steps and local compilation/probe checks. Add one runtime-risk mechanism per whole-machine smoke. Finish with a separate M0 Gate row.

M1 prices the frozen tile schedule's stage depth and exact single-trip specialization, then prices split fanout. Each can be measured with the other knobs held fixed. These decisions have one structural closing gate. The score ordering within a round follows the actual per-workload SOL headroom. After the last decision, the trajectory returns to meta if the objective is unmet.

`D0.1 ⇐ none`, `D0.2 ⇐ D0.1`, `D0.3 ⇐ D0.1 / D0.2`, `D0.4 ⇐ D0.2 / D0.3`, `D0.5 ⇐ D0.2 / D0.4`, `D0.6 ⇐ D0.4 / D0.5`, `D0.7 ⇐ D0.5 / D0.6`. D0.6 ⊗ D0.7 join the wide accumulator orientation and its lifetime/guard. M1's individual prerequisites are on the corresponding decision lines.

## 3. Decision details

### D0.1 DPS and partition handoff

- **Action** — Use direct DPS writes on the unsplit route and a normalized partial-value/base-two-log-mass ABI on the split route. [VERIFY: correctness]
- **Purpose** — Split the long-prefix case across CTAs while keeping all visible mass and both output tensors valid.
- **Trigger condition** — The split predicate from D0.2 holds. Zero total queries return without launching.
- **Cost** — A second launch and [ESTIMATE] `4×Q×H×S×(C+1)` bytes of scratch for S partitions, written once and read once. `warmstart.py:133–161,181–197` provides every handoff below.
- **Depends on** — None

| Producer | Storage and layout | Allocation and zeroing | Consumer | Write/read and dependency |
|---|---|---|---|---|
| Split prefill | FP32 `partial[Q*H,S,C]`, token-major, then head, then partition, feature contiguous | Host `run` allocates uninitialized scratch each split call. Producer writes every valid query/head/partition slot including zero values for empty partitions. | Merge | Masked plain stores for valid query rows, plain loads by row and partition. Same stream, producer submission precedes merge. |
| Split prefill | FP32 `stats[Q*H,S]`, same flattened row order, partition contiguous | Host `run` allocates uninitialized scratch. Producer writes a value to every slot, with negative infinity for empty partitions. | Merge | Plain row-stat store/load with the same stream-order dependency. |

Contract choices settled here. Fold log₂(e) into the incoming scale on the host once per call, then use that base-two scale in every route. Cross-kernel ABI uses normalized FP32 vectors and FP32 log₂ mass. Reject natural-log partial statistics, unnormalized BF16 partial output, and a global score/probability tensor. The source emits neither an extra normalizer surface nor a global logits buffer. Merge subtracts the maximum partial LSE, weights each partial by its relative mass, divides by total relative mass and restores the LSE. An all-empty reduction needs the same empty-KV versus masked-nonempty distinction as the direct route.

### D0.2 Shape dispatch and program ownership

- **Action** — Select the direct, short, split, medium or wide program family by live call extents and use query ownership for every output row. [VERIFY: correctness]
- **Purpose** — Avoid matrix/loop setup on tiny inputs, amortize CKV across query heads on tiled inputs and expose work for a long prefix with few queries.
- **Trigger condition** — Use the ordered source branches and launch table in the Worked Example (`warmstart.py:14–26,164–209`). Short tile width follows the call's page-reference band. Medium and wide use a fixed tile for their respective query bands.
- **Cost** — Overlaunch near request tails is bounded by the grid formula. The split producer balances visible KV *tiles* by taking contiguous chunks of ceiling-divided trip count. Early partitions can be empty if a request's visible prefix is short. The merge consumes the entire declared partition axis.
- **Depends on** — ⇐ D0.1

Keep one CTA per program, with all warps in the same Triton SPMD role. Logical shape and launch count are checked against D0.2 via probe launch metadata and CUPTI activity grouping. Neither timing reference carries a topology signature. The values in this contract come from the actual source dispatch and the pinned replay, where available.

### D0.3 Live request geometry and causal bounds

- **Action** — Derive tile ownership and per-row causal bounds from live indptr data. [VERIFY: correctness]
- **Purpose** — Preserve per-request alignment without building a global task map or doing a metadata round-trip.
- **Trigger condition** — Query tile ownership depends on request boundaries. For a single request use its endpoints directly. For multiple requests take a padded device scan of per-request tile counts and identify the unique interval containing the program tile. Unowned tail CTAs exit before touching KV or output.
- **Cost** — [ESTIMATE] One power-of-two-padded request scan per multi-request query program. Bound the CTA's key loop by the last active query's visible interval; retain the finer causal mask per row. Keep the live mask on query loads and final writes. Source `warmstart.py:29–43,78–105,108–118,138–139`.
- **Depends on** — ⇐ D0.1 D0.2

### D0.4 FP32 online state and route-specific reductions

- **Action** — Keep the query and running state CTA-local across KV tiles with a base-two online softmax. [VERIFY: correctness]
- **Purpose** — Fuse all steps of attention on an unsplit route and provide the same mathematical state to split merge.
- **Trigger condition** — Direct uses FP32 feature reductions, row max/sum and FP32 value reduction. Tiled uses BF16 content and positional dot operands with FP32 scores (`tl.dot` with `out_dtype=tl.float32`). Leave `input_precision` at its default for BF16 inputs.
- **Cost** — Keep a row maximum, FP32 sum and FP32 vector numerator. On each tile, rescale previous sum and numerator to the new maximum. The mass counts full FP32 exponential weights. Only the value-dot weights are converted to BF16. [ESTIMATE] The persistent state is `M×C + 2M` FP32 values (logical size, before layout or duplication). Empty state uses a finite pivot for subtraction and a safe normalization denominator. Source `warmstart.py:54–72,83–96,112–139`.
- **Depends on** — ⇐ D0.2 D0.3

### D0.5 Batched indirect supply and CKV reuse

- **Action** — Load each tile's live ID vector before its paired masked CKV and KPE gather, and reuse the CKV tile for the value product. [VERIFY: correctness]
- **Purpose** — Share one page lookup and one CKV source load across score and value use within a CTA.
- **Trigger condition** — Both cache streams depend on the same live page vector. [GATHER: prefetched] The source batches IDs at tile granularity. **Issue order** within each trip is masked vector ID load, then row-address formation, then masked contiguous-feature loads for both caches. No explicit empty-buffer wait exists at this level. The compiler may pipeline the loads. The direct route batches the tile once. Source `warmstart.py:55–64,106–116,124–129`.
- **Cost** — [ESTIMATE] Per full tile, one `4N`-byte logical ID vector and `2N(C+E)` bytes of BF16 input operands. Each route uses masked `tl.load` with zero fill and the default cache policy. The contiguous feature axis and in-bounds row base permit compiler vectorization. No explicit TMA descriptor, swizzle, alignment override or cross-call page cache is required.
- **Depends on** — ⇐ D0.2 D0.4

### D0.6 Dot ownership and intermediate paths

- **Action** — Preserve query-major output accumulation for narrow tiles and feature-major PV for the wide tile. [VERIFY: correctness]
- **Purpose** — Use the same gathered CKV in both dots and fit the wide dot/accumulator combination with D0.7's single live numerator.
- **Trigger condition** — D0.2 picks the wide route. Wide uses positional dot as the FP32 accumulator input to the content dot, with CKVᵀ × weightsᵀ as its value product. Short, split and medium sum independent FP32 score dots and use weights × CKV as their value product. Source `warmstart.py:91–96,112–116,124–133`.
- **Cost** — [ESTIMATE] BF16 weights consume `2MN` logical bytes immediately before PV; the FP32 numerator consumes `4MC` logical bytes through the loop. Transpose the wide numerator view at the epilogue. The benefit of D0.6 ⊗ D0.7 is realized once the wide value dot has the required orientation and only one loop-carried numerator, with the guarded same-trip score chain mounted. Both decisions share the tile/accumulator and shared-memory budget.
- **Depends on** — ⇐ D0.4 D0.5 | ⊗ D0.7

| MMA result and consumer | Actual ownership and required view | Consumption-path ruling and falsification |
|---|---|---|
| Wide positional score → wide content score | Query/head × key, passed as the existing FP32 C accumulator of the second dot. The consumer's A remains the original query tile. | Accumulator continuation, outside the MMA-to-A/B operand ledger. Falsify the chaining claim if compiled IR exposes separately materialized score results followed by a sum on the wide path. |
| Narrow score → softmax → PV | Score accumulator owns query/head × key. PV A requires query/head × reduction-key. The intermediate reaching A is a newly computed BF16 softmax tile. | There is no direct MMA-produced operand to alias. Axis agreement alone gives no fragment bijection across max/sum, exponential and conversion. Falsify by showing a same-thread compatible lowering for the *converted* operand. This would document compiler layout evidence without introducing an exchange. |
| Wide score → softmax → PV | Score accumulator owns query/head × key. PV A is feature × key (CKVᵀ), and B is key × query/head (converted weightsᵀ). | There is no direct score-to-A consumer. Score-to-weight conversion and the B-layout transpose belong to the compiler-selected data path. Falsify any claim of a copy-free transposed B by inspecting layout conversions in compile artifacts. |

The explicit MMA-to-MMA A/B exchange buffer ledger is empty. Both the source and the run mode leave physical staging to the compiler. The logical supply faces are stationary Q/QPE and per-trip CKV/KPE, with a transient converted weight operand. A compiler probe can report local allocations and access lowering. Source load and dot consumers are identified in D0.5 and this decision. Assigning physical write/read atoms or a physical swizzle to these faces would require a per-buffer lowering trace, which the archived signatures lack. [VERIFY: none] for physical atom, buffer-placement and swizzle claims.

### D0.7 Trip ordering and live-state budget

- **Action** — Keep the wide value recurrence single-buffered and guard its score chain by same-trip validity. [VERIFY: correctness]
- **Purpose** — Allow staged CKV/KPE input supply at the source tile size with a viable compiler schedule.
- **Trigger condition** — Iterating the tiled route. Start from the per-route `num_stages` in the Worked Example, tunable, measured round by round in M1+. The wide `tl.range` uses `disallow_acc_multi_buffer=True` from `warmstart.py:106–107`. Use the validated control's wide live-trip guard (`kernel.py`, `_tiled_attention`) for the stock compiler. The guard keeps both score MMAs inside the region for `trip_start < stop`. [MEASURED, job 1796485543] The unguarded wide path failed the stock verifier. [MEASURED, job 1796488358] The guarded control passed and timed every workload.
- **Cost** — [ESTIMATE] For the wide source start, each staged CKV/KPE operand pair is 73,728 B of logical shared payload if staged together. The loop-state and the compiler's layout allocations are separate costs. [MEASURED, job 1796487585] The guarded synthetic route launched with 221,712 shared bytes and reported 70 spills. Treat the spills as a performance symptom and use D1.1 for pricing.
- **Depends on** — ⇐ D0.5 D0.6 | ⊗ D0.6

[SYNC: none] [PHASE: none] The CTA has a single logical SPMD consumer and compiler-managed supply. There is no source-level warp-specialized protocol or inter-group statistic exchange.

| Segment | Ordered dependencies and allowed coexistence |
|---|---|
| Entry and staged supply | Q/QPE and row state become resident in the CTA. First-trip scores wait for the first CKV and KPE slot. At source depth two, the intended overlap is one following KV tile's supply during the current tile's score/softmax/value work. [ESTIMATE] One lookahead beat at the starting depth, an expectation to inspect in compiler IR, since the source has no explicit prologue, group waits or independent `wg_wait` knob. Trip t consumes its own tile even when the compiler issued that load in the preceding iteration. Query and prior FP32 state remain live. |
| Score and reduction | Both score contributions precede row work. Wide consumes the current positional accumulator into the current content score. Narrow holds the two same-trip scores until the add. Softmax waits for the current trip's completed score. The previous trip's PV must be ready before scaling its numerator for the current trip's PV. Only supply of future inputs has an independently described overlap opportunity. |
| Conversion and PV | Use current-trip weights and CKV. KPE can die after its score dot. The score/FP32 weight tile dies at the FP32 mass update and BF16 conversion. Retain only the converted operand through its consuming dot, and a single FP32 numerator through the wide loop. Output waits on the final trip's PV result before normalization and stores. |

[ESTIMATE] Non-accumulator logical non-addressing allowance is one Q/QPE pair `M(C+E)/2` words, the source-depth CKV/KPE operand pairs `num_stages×N(C+E)/2` words, and at conversion at most `MN/2 + 4M` words (one packed BF16 tile plus row scalars). The score tile(s) and numerator are accumulators. Allow one active ID vector and live geometry/address scalars in addition, with compiled allocation bound by the device. This counts logical 32-bit words across memory spaces and does not predict register assignment. If over budget, inspect duplicate CKV, shorten KPE and FP32 weight lifetimes, then check for duplicate numerator or late layout conversion. If the compiler still spills, retain the launch-proven topology and measure stage depth in D1.1. A failure at both supported depths with the same lifetime evidence falsifies the budget model and returns to meta.

### M0 Gate

- **Entry checkpoint.** Whole-machine smoke certificate with `PROBE PASS` for real launch shapes covering direct, each short width, split producer plus merge, medium and wide. Run one smoke after each newly mounted runtime-risk mechanism. [VERIFY: correctness]
- **Correctness and continuity (D0.1–D0.7).** Both outputs pass §5 for the whole card. On the split route a same-shape perturbation to valid Q/CKV or visible page IDs must move the end-to-end output as predicted by the golden. Poison scratch before an auxiliary probe and include empty partitions. No poison reaches the consumer, including zero-mass partitions. [VERIFY: correctness]
- **Architecture conformance (D0.1–D0.3).** Probe and CUPTI corroborate `kernel_count` grouped by invocation and the launch grids in the Worked Example. [ESTIMATE] One launch for nonempty unsplit calls and two for split, from the source dispatch and ABI. Probe records `block_size = 32×num_warps` and checks program ownership for each documented shape. Source topology values, corroborated by a `PROBE PASS` on B200. [VERIFY: correctness]
- **Mechanism-verification line (D0.5–D0.7).** A route-local B200 probe on multi-trip and tail cases certifies the masked indexed tile and reports the compiled indirect-feed IR for a live trip. Expect [ESTIMATE] one vector page-index load feeding both cache row loads, one CKV gather feeding both dot consumers, and the tiled FP32 dot lowering present. Falsify with a repeated CKV gather, sequential per-key feed, missing dot lowering or incorrect tail/second-trip execution. This is the toolchain substitute for `stall_long_sb` and `tensor_pct`, whose measurements are unavailable. [VERIFY: correctness]
- **Physical resource backstop (D0.6/D0.7).** The pinned GPU toolchain launches the guarded wide tile. Report compiled shared bytes, registers and spills inside the job. [ESTIMATE] Shared bytes ≤ 227 KiB (per-CTA hardware limit). Apply the same executable test on the rest of the launch table. Inspect the wide single-buffered recurrence and same-trip guard in compiled IR. [VERIFY: correctness]

The target archive gives no per-kernel topology, stall, or tensor-active signature. These probe predicates supersede NCU-only acceptance where collection is absent. The supported source-based predicates are ruled once here. M1 may change stage-dependent sizes and registers within the hardware limits. A lost dot/tail probe or a wrong split ABI goes back to the owning M0 decision. No absolute timing is required at this gate.

### D1.1 Price stage depth on medium and wide separately

- **Action** — A/B the same tile at each supported staging depth while retaining causal bounds, operand layout and the wide guard.
- **Purpose** — Trade supply lookahead against allocation, spill and scheduling costs.
- **Trigger condition** — After M0 smoke and correctness. Compare on multi-trip medium and wide calls. Sweep [ESTIMATE] `num_stages` in {1,2} independently for each family, starting at the source's 2. [ESTIMATE] Wide depth three already needs 221,184 bytes of logical CKV/KPE plus stationary operand and other allocations if fully staged, so this is a bounded sweep. The source stage and loop consumer use the same logical KV trip. If emitted IR exposes different supply granularity, price an aligned supply/consumer pair through a meta verdict experiment before interpreting a depth sweep.
- **Cost** — The candidate sacrifices or adds one trip of lookahead. [MEASURED] Teacher review lines 40–52 document the earlier same-width compile comparisons and stock verifier result. The selected form must launch and pass numerics on B200, with compiler metadata and the staging form printed by the probe. Prefer lower device time on the affected workloads, then recompute mean SOL; keep the previous form on a tie. [EXPR: A=`num_stages=1` / `num_stages=2`; B=`tl.range(..., num_stages=1)` / `tl.range(..., num_stages=2)` if loop-specific steering is needed]
- **Depends on** — ⇐ D0.2 D0.5 D0.6 D0.7

### D1.2 Specialize the existing short single-trip path

- **Action** — Price removal of loop control on the short route when its live extent fits a single unchanged KV tile.
- **Purpose** — Reduce startup and loop bookkeeping for short calls with high score sensitivity.
- **Trigger condition** — Keep source short tile bands and all lanes/warp counts. If the total page-reference extent proves at most one trip, the same holds for every request in that call. Otherwise test a device predicate on the live per-CTA trip count with arms for zero, one and the original multi-trip loop. Use the latter formulation only if the shape-proven single-trip form leaves a repeatable short-route opportunity and the branch cost is covered. Include tiny single-query requests as measured short workloads; the direct scalar route already has no loop.
- **Cost** — Additional specialized code or a device branch. Hoist the single beat without changing BF16 conversion or launch count. Compare against the same tile's original loop on short cases, include empty KV and a two-trip case for fallthrough, then keep only repeatable device/SOL improvements. Job must print which form was compiled and certify which branch the live probe exercised. [EXPR: A=`tl.range` single-trip specialization via `tl.constexpr`; B=`if` on the live trip count around the unchanged tile arithmetic]
- **Depends on** — ⇐ D0.2 D0.3 D0.4 D0.5 D0.7

### D1.3 Price partition fanout within the frozen split ABI

- **Action** — Compare the source split fanout with smaller power-of-two fanouts while keeping the partition layout and launch forms.
- **Purpose** — Balance long-prefix occupancy against empty partitions, partial-vector writes and merge work.
- **Trigger condition** — Split route only. [ESTIMATE] Screen S at the source fanout, half and one-quarter of it (floor 2, unique candidates). These candidates halve the launch grid and scratch at each step without removing the merge route. Keep per-partition intervals balanced by live trip count and retain the source fanout if a smaller fanout fails to improve complete-call device time.
- **Cost** — Fewer CTAs can lengthen populated partitions and reduce parallelism. Time producer plus merge, and certify complete coverage of the visible KV interval and correctly initialized empty slots. On this group the split route is represented by wl16. The same experiment at another grid binding or with a new scratch layout belongs to meta because M0 fixes the mapping. [EXPR: A=`SPLIT: tl.constexpr` with a host-selected power of two; B=unchanged compiled partition capacity with a live partition count and masked merge lanes, to test only if A cannot represent the measured configuration]
- **Depends on** — ⇐ D0.1 D0.2 D0.3 D0.5

### M1 Gate

- **Correctness.** Both outputs and valid CUPTI timings on the full card. Rerun the pinned evaluator on the exact candidate before promotion. [VERIFY: correctness]
- **Performance.** Device geometric mean ≤ 1.9569179874062397 ms [MEASURED], the parity line from `arch_baseline.json:ms_device`. Grade paired B200 route timings and the full-card mean SOL as in §5, using the post-M0 tree as the A/B control. The end-to-end window is diagnostic.
- **Mechanism-verification line.** Each kept lever has a `PROBE PASS` on its real specialization with a directly discriminating observation. For depth, print the compiled/pipelined loop form and selected depth on multi-trip input plus allocated shared bytes. For the short path, the retained single-trip specialization must omit the KV loop backedge on that branch and execute the original trip loop for a multi-trip input in the live-branch variant. For fanout, compared with the source fanout the producer grid's partition axis and scratch contract must agree with the smaller S and the merge must consume exactly that updated axis. [ESTIMATE] Relative grid and scratch change is S_new/S_old from D0.1 and D0.2. With no winning lever, certify the selected control and record each rejected candidate. [VERIFY: correctness]
- **Closure.** A timing PASS with a mechanism miss requires attribution before closure. Settle each line and any received deferral here. If all candidates have been priced and the taught reference value lost its own sweep while the gate is still short, send meta the coupled supply/consumer hypothesis for a joint verdict. Route other exhaustion to meta with the paired workload and compiled-resource evidence.

### Gate verdicts

- **PASS** records one line with the measured job and reading.
- **DEFERRED** requires measured reachability in the same resource envelope, measured nonresponse within the current phase with a causal account, and a named later gate with a planned receiving lever. The receiving test falsifies the attribution if the signal stays unchanged after that lever lands. Settle it there as PASS or INFEASIBLE. A further hop requires a fresh three-condition case. Use analytical reachability only where the template's degraded form applies and execute the receiving falsification test. Correctness, structural completion and levers owned by the current milestone are rigid.
- **INFEASIBLE** requires a metric-by-metric reachability counter-proof under §6. The final gate resolves every open line, recording any higher-level measurement that absorbs a proxy.
- **N/A** removes a line only when structural inapplicability first surfaces at runtime. Counter collection already known to be absent is handled by the documented substitutes above.

## 4. Known dead ends

| Decision or bundle | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No v1 student trajectory yet | — | — |

## 5. Global correctness / performance gate

- Use the frozen SOL judge for both outputs on every workload. Card source `eval/leaderboard/problem.json` allows matching negative infinities; defaults in `eval/leaderboard.py` are absolute and relative coefficients 0.01 and matched ratio ≥ 0.99 per output, with the judge's finite/nondegenerate checks. Test ragged lengths, shuffled and repeated live page IDs with unchanged pointers, partial tails, empty requests, an empty prefix and split slots containing no tiles. Include the historical runtime failure cases listed in the Worked Example.
- [MEASURED] The full-group timing anchor is the archived T_b device geomean in §0. Use the default timed CUPTI window and require finite, positive samples for every workload. Compare like windows and board protocol. Report per-workload `S = 1 / (1 + (T_k − T_SOL)/(T_b − T_SOL))` and its arithmetic mean from the frozen card. Rank tested changes by measured improvement in mean SOL and inspect any affected route's device timings before adopting. [MEASURED, job 1796497370] The library control's 0.0466 ms device geomean is the product comparator; the board stop threshold stays §0.
- Diagnosis order is ownership/ABI and numerical errors, launch/compile and spill symptoms, then route timing. For a stalled route, first check its actual wait targets and whether the compiler placed future supply between issue and wait. If diagnostics become available, barrier-stall share, long scoreboard and tensor activity are advisory. The relevant fork is early buffer handoff vs address-dependent supply vs missing independent work. See §7.

## 6. Rules

- Free delivery granularity. During build, decisions get local compilation and GPU probe self-checks, and intermediate scaffold rows are NEUTRAL. After green, measure every code-changing delivery once. Revert a clear regression on the device watermark outside declared companion deliveries. Treat roughly ±1% as repeatability noise (template A.6). A distinct gate row carries acceptance only. A notes-only close can reuse the same tree's KEEP reading. After green a kept delivery with `[CLOSES: M<k>-gate]` can file a separate closing row with its reading.
- Use composite decision IDs joined by `+` and record the shared tile, resource and synchronization budgets for each bundle. Preserve resolution at bundle granularity. On a reverted bundle, unbundle to isolate the cause, or record what changed before retrying it. A split performance companion group declares `part k of n` first in the change ledger, with n ≤ 4 under the template. Close its deferred performance account on delivery of the combination. After green, each partial delivery still compiles and passes correctness.
- One new high-risk runtime mechanism per whole-machine smoke. If the same bundle FAILs whole-machine twice, unbundle before retrying. If needed after those failures, temporarily use a compiler-default schedule to isolate the failure and write `[PLACEHOLDER: D<x>.<y> → <real form>]` as the first change sentence. Restore the real form, write `[RESTORED: D<x>.<y>]`, and clear the ledger before closing the gate. A build stub is limited to synthetic data and suppressed writes. M0 freezes the DPS ABI and resource topology on closure. Lever values remain tunable in their named phase.
- Mark measured evidence with its source/job and projections [ESTIMATE] with their derivation. Treat source configuration and fixed card data as transcriptions and identify their files. Keep historical diagnostic evidence out of the stop target and numerical gate bands.
- Reuse the active local `kernel.py` control and read the openly supplied reference mechanisms, `task/prior.md`, licensed local implementation sources, and `hw_kb/triton/sm100`. Check provenance and licence before incorporating local code. The byte-identical warmstart under `prior/kernel.py` has unknown licence and is read-only reference material for incorporation purposes. Online public material is mechanism research only. Copying code seen online into the milestone, KB or a probe is forbidden. KB additions require GPU certification. Kernel implementation bodies, including renamed or line-by-line transcriptions, stay out of the milestone. Evaluate the standalone positional DPS Triton submission with the dependencies and restrictions in `prior.md`. Preserve input contents, timing, live metadata and the measured execution path; the judge rejects disallowed dependencies and timing manipulations.
- INFEASIBLE requires a metric-by-metric reference and hardware comparison. A reference that reaches the metric in the same envelope rules out that counter-proof. Only the meta diagnosis `cause_class: INFEASIBLE` can stop the loop on this basis, and the driver requires BLOCKED reachability and `floor_opt > target × 1.20` (template A.6). Exhausted decisions return control to meta for diagnosis.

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

## 7. Decision tree quick reference

| Symptom | Decision or evidence to check |
|---|---|
| Constant split output, or unchanged diff after an input perturbation | D0.1. Inspect offsets/strides, full overwrite in empty partitions and stream ordering. |
| Short or ragged failures, LSE offset, or page-permutation mismatch | D0.2–D0.5. Check the owner, bottom-right mask, live page vector and base-two scale. |
| Wide compiler error or bad tail launch | D0.6–D0.7. Check the live-trip guard, single-buffered numerator and compiled resource report. |
| Spills, slow tensor path, or low activity with a high barrier share if available | D0.7 then D1.1. Check wait target and issue distance first, then fragment lifetimes and stage delta. |
| Low activity with high long scoreboard if available | D0.5. Check the vector page-index dependence and whether two cache streams share the lookup. |
| Short path pays disproportionate fixed latency | D1.2. Measure single-trip and multi-trip arms separately. |
| Tiny batch with uneven prefix and expensive reduce | D1.3. Compare both kernel times as one device call. |

## Worked Example

The following constants and variable axes are from `eval/leaderboard/problem.json`. H=16, C=512, E=64, page size=1, allocated pages=989,669 for every workload. R is `len_indptr−1`; Q and K below are total query tokens and total page references. The arrays carry each request's actual lengths. The ordered routes are transcribed from `warmstart.py:14–26,164–209`. Stage values are tunable starting values.

| Ordered predicate and branch | M × N, warps, start stages | Grid and flags |
|---|---|---|
| Q=0 | — | return |
| K≤16, direct | 1×{4,8,16}, 4, 1 | (Q,H), key tile is next power of two of K, min 4 |
| Q≤128 and K>256, split + merge | 16×32, 4, 1; merge has 4 warps, 1 stage | Producer (Q,S); merge (Q,H). S starts at min(32, next power of two of max(2, ceil(4×target_sms/Q))). Use actual device SM count with documented clamped `FK_TARGET_SMS` override. |
| Remaining Q≤128, short | 16×32 with 4 warps; 16×64 or 16×128 with 8 warps; 1 stage each | (Q,), key tile is next power of two of K clamped to 32–128. |
| Remaining Q<512, medium | 32×32, 4, 2 | (ceil(Q/2)+R−1,), two tokens per tile. |
| Remaining Q≥512, wide | 64×64, 8, 2 | (ceil(Q/4)+R−1,), four tokens per tile. Single-buffer wide accumulator. |

The direct route and merge use head as the second program axis. Tiled rows flatten token then head, with all heads of a token in the same tile. Batch metadata padding is the next power of two of R. The source's multi-request scan finds the actual per-request tile intervals, and surplus CTAs have empty ownership. [ESTIMATE] On the full B200 the wl16 split starts at S=32, for 704 producer and 352 merge programs, with 23,113,728 B of partial storage from D0.1 (including FP32 statistics). The split allocation scales linearly with S. The same split window has both launches and no separate clear launch.

| Case | Q | R | K | Route |
|---|---:|---:|---:|---|
| wl0 | 33 | 1 | 34 | short/64 |
| wl1 | 1 | 1 | 34 | short/64 |
| wl2 | 17 | 1 | 19 | short/32 |
| wl3 | 52 | 4 | 67 | short/128 |
| wl4 | 376 | 1 | 381 | medium |
| wl5 | 287 | 1 | 288 | medium |
| wl6 | 5 | 1 | 7 | direct/8 |
| wl7 | 1187 | 3 | 1205 | wide |
| wl8 | 10 | 1 | 12 | direct/16 |
| wl9 | 3 | 1 | 5 | direct/8 |
| wl10 | 13 | 1 | 14 | direct/16 |
| wl11 | 26 | 2 | 32 | short/32 |
| wl12 | 8987 | 56 | 14390 | wide |
| wl13 | 29 | 1 | 34 | short/64 |
| wl14 | 2 | 2 | 53 | short/64 |
| wl15 | 1028 | 1 | 1038 | wide |
| wl16 | 22 | 22 | 17759 | split |
| wl17 | 15 | 1 | 18 | short/32 |
| wl18 | 69 | 3 | 90 | short/128 |
| wl19 | 3024 | 3 | 3029 | wide |
| wl20 | 1954 | 28 | 2044 | wide |
| wl21 | 199 | 1 | 203 | medium |
| wl22 | 473 | 5 | 491 | medium |
| wl23 | 96 | 1 | 98 | short/128 |
| wl24 | 6053 | 11 | 6091 | wide |
| wl25 | 16384 | 1 | 16387 | wide |
| wl26 | 43 | 1 | 46 | short/64 |
| wl27 | 6 | 6 | 109 | short/128 |
| wl28 | 805 | 4 | 814 | wide |
| wl29 | 58 | 1 | 60 | short/64 |
| wl30 | 123 | 2 | 185 | short/128 |
| wl31 | 4 | 4 | 121 | short/128 |
| wl32 | 3842 | 20 | 3916 | wide |
| wl33 | 15883 | 18 | 15937 | wide |
| wl34 | 15092 | 26 | 15187 | wide |
| wl35 | 138 | 4 | 151 | medium |
| wl36 | 8 | 1 | 12 | direct/16 |
| wl37 | 10870 | 2 | 10875 | wide |

**Resource and traffic account.** [ESTIMATE] BF16 Q/QPE supply totals `2M(C+E)` logical bytes and a full CKV/KPE beat totals `2N(C+E)`, or 73,728 B for the wide tile. The wide accumulator is a single logical 131,072 B of FP32 values. It is compiler-distributed across the available resources. [MEASURED] The warmstart's fbtriton compile replay reported 221,736 shared bytes for the wide starting shape (teacher review line 18). [MEASURED, job 1796479994] The source's wl0 short path on stock Triton was 149,504 dynamic shared bytes and 158 registers/thread. These are useful source-diagnostic readings; the timing reference's archived signature contains neither one. [ESTIMATE] A 221,736 B wide allocation admits one CTA per shared-memory carveout on this SM. Wl0 also fits only one CTA by shared bytes at that observed compiler allocation. Stage tuning uses the compiled deltas from each actual candidate.

**Residency ruling.** [ESTIMATE] The widest distinct page inventory used by any call is bounded by 17,759 references × 1,152 B ≈ 20.46 MB plus IDs. The resident reusable KV subset therefore fits in B200 L2. The full allocation is ~1.14 GB, but most rows are never touched. The long case wl25 accesses ~18.9 MB of distinct cache rows at most, alongside ~571 MB of compulsory query/output traffic over the call. Counting 2(2C+E) FLOPs per visible query/head/key and 16 heads over its triangular prefix gives ~4.67×10¹² useful FLOPs, or ~7.9×10³ FLOP/B against ~281 FLOP/B nominal ridge (dense BF16 peak / HBM peak). In wl1 the same model gives ~16 FLOP/B and only ~39 KB of reusable KV. The analytical wl25 repeated-read envelope without any L2 reuse is ~38.7 GB for the wide tiling (teacher review line 66); those are logical CTA reads, and concurrent streaming queries can evict cached lines. There is no measured high hit-rate fingerprint of a required CTA rasterization. The working set and compulsory intensity support retaining the source grid with no residency hard line.

**Coverage anchors.** [MEASURED] Historical subject 107436 had runtime failures on wl0, wl17, wl21 and wl23 (task prior). Exercise each in short/medium validation, including all routes in the full-card check. [MEASURED, job 1796485543] Wl7 exposed the unguarded wide verifier failure. [MEASURED, job 1796488358] The guarded control passed and timed the entire frozen group. Use wl4/wl5/wl21 to price medium, wl7 plus wl25/wl37 to price wide, and wl16 for the split path. [MEASURED, job 1796497370] Local mean SOL was 0.9705. The wide wl25 and wl37 ran at 14.7575 ms and 4.0828 ms device, with SOL scores of 0.9176 and 0.9064. The medium wl4 and split wl16 scored 0.9070 and 0.9943. These readings prioritize experiments and supply no gate thresholds. [ESTIMATE] With all other workloads fixed, even moving wl16 to exact SOL recovers only (1−0.9943)/38 ≈ 0.00015 of mean score. The archived rank gap requires gains across route families. Derive each change in score with that workload's own T_b and T_SOL.
