# rsi-fb-017 milestone

## 0. Problem statement and target

- Operator — batched ragged causal grouped-query attention prefill. The workload table in Worked Example is the full frozen card.
- Correctness reference — the definition's eager FP32 attention in `eval/leaderboard/problem.json`, judged by `eval/bench.py --mode all`. The scoring baseline is the board's `T_b` in `arch_baseline.json`. Use `gpu_entry.sh` for locked-clock bench and scoped NCU jobs.
- Target hardware — NVIDIA B200 Blackwell SM100/SM100a. Use GB300 SM103 for local directional validation and check the portable SM100 path before export. The B200 bounds are listed in Worked Example and `prior/HARDWARE.md`.
- Objective — maximize official B200 SOL with full correctness and timing coverage. The configured device-window stop target is the fraction of the archived same-window baseline given in Worked Example; its reachability is OPEN.

target_ms: 0.0001624965
target_window: device

[ESTIMATE, configured target] See Worked Example for the ratio to the measured B200 baseline.

## 1. Problem contract (Math Spec)

- Let `Tq`, `Tk`, `Hq`, `Hkv`, `D`, and `B` denote total query tokens, total KV tokens, query heads, KV heads, head width and request count. Inputs are BF16 `q[Tq,Hq,D]`, `k[Tk,Hkv,D]`, `v[Tk,Hkv,D]` in token-major, head-then-feature order, INT32 prefix-offset arrays `qo_indptr` and `kv_indptr` of length `B+1`, and the FP32 scalar `sm_scale`. The offsets delimit corresponding contiguous request slices.
- Frozen destination-passing interface `run(q, k, v, qo_indptr, kv_indptr, sm_scale, output, lse)` writes BF16 `output[Tq,Hq,D]` and FP32 `lse[Tq,Hq]` into the provided tensors.
- For local query row `i` in a request of lengths `Lq,Lkv`, eligible local KV indices satisfy `0 ≤ j < Lkv` and `j < i+1+Lkv-Lq`. Head `h` uses KV head `floor(h/(Hq/Hkv))`. A valid score `s_j` is `sm_scale * dot(q[i,h,:], k[j,kv_head,:])`.
- The output is the softmax-weighted sum of the corresponding value vectors, cast to BF16. LSE is `ln(sum_j exp(s_j))/ln(2)` over eligible keys. The definition leaves an empty request's output zero and LSE negative infinity when there are query rows and no KV rows. A fully masked row in a nonempty KV request has negative-infinite LSE and the definition's undefined softmax. The frozen card has matched query and KV request lengths.

## 2. Decision DAG + phase order

`M0: D0.1 → D0.2 → D0.3 → M0-gate`

- Start with `D0.1` on the current `kernel.py`. It matches the staged seed in `prior/submission.py`, whose source header declares Apache-2.0. Check the existing entry and report or repair a demonstrated delivery miss under the corresponding decision.
- Baselines — the archived B200 CUPTI device-span geomean anchors the stop target. The locked GB300 eager and seed NCU signatures in Worked Example anchor the launch, supply and handoff checks. The board baseline archive has no NCU counters.

## 3. Decision details

### M0 — First runnable architecture

#### D0.1 Fused destination-passing attention [VERIFY: correctness]

- **Action** — Use the staged Triton entry point with a single fused attention launch per nonempty call, one CTA owner for each output row/head, and both outputs written by that owner.
- **Purpose** — Establish a runnable path for the full card with device-resident request offsets, native KV head sharing, and a tile-local reduction. The on-chip state carries row maxima and normalization sums and the weighted value accumulator in FP32. The seed uses BF16 probability operands for the tensor paths and FP32 score and value arithmetic in the scalar paths. LSE is stored in base two, and the interface has no cross-kernel intermediate.
- **Trigger condition** — First runnable decision on an empty trajectory. Start by smoke-launching the seed through `run` on the singleton and ragged examples. Confirm both destinations are covered before recording the decision. A seed that already satisfies the contract can be delivered through the build self-check and its notes. Extend the certificate to the rest of the launch paths before closure.
- **Cost** — Tile-local probability and accumulator state plus masked work at ragged tile boundaries. Operator-allocated global attention scratch is zero [ESTIMATE, seed source]. Launch and timing attribution are part of the gate.
- **Depends on** — None | ⇒ D0.2

#### D0.2 Dispatch and CTA resource topology [VERIFY: ncu-direct]

- **Action** — Retain the seed's singleton and tiny scalar paths, short tensor tile, general ragged tensor streaming, and contiguous long Gluon path using the dispatch guards and initial tile parameters in Worked Example.
- **Purpose** — Preserve the short paths' small launch footprint and the ragged paths' parallel ownership of query tiles. The general path keeps the query tile stationary and streams the fully visible KV prefix and the masked causal tail. The long path keeps Q stationary and hands KV tiles from one TMA producer to one matrix role, with one softmax consumer group.
- **Trigger condition** — Use the paths selected by input sizes, request count, and tensor layout. Check one real launch of every path and the compiled B200 resource envelope. A wrong grid or block for the profiled examples, an unsupported SM100 launch, or a resource oversubscription falsifies the topology.
- **Cost** — Scalar paths use a CTA-local reduction. Standard Triton owns the tensor paths' internal layouts and staging. The long path budgets one resident CTA per SM at the starting tile and carries a shared Q tile, a paired K/V ring, handoff barriers and TMEM score, probability and output tiles. Include the in-flight buffers, compiler padding, rounded register allocation and spill scratch in the resource check [ESTIMATE, seed source and measured launch footprint].
- **Depends on** — ⇐ D0.1

| Path | Handoff, feed and phase rulings |
|---|---|
| Singleton and tiny scalar | [SYNC: none] [GATHER: none] [PHASE: none]. Contiguous request-local rows and a single CTA reduction role. |
| Short tensor and general ragged | [SYNC: none] [GATHER: serial] [PHASE: none]. On batched inputs, resolve request ownership and the KV offset pair before the first K/V load. The dependency is paid once per CTA and amortized across its query rows and KV work. The single-request short route uses direct addressing. |
| Contiguous long | [SYNC: mbarrier-pipeline] [GATHER: serial] [PHASE: none]. Resolve the KV base before the TMA prologue and amortize the lookup over the streamed tiles. The producer can fill another free slot while the matrix and softmax roles consume earlier work. |

**Intermediate consumption-path ledger**

| Path and consumer | Orientation and residence | Producer write → consumer read | Cost and falsification |
|---|---|---|---|
| Short tensor, probability × V | Query rows × KV columns at both the score accumulator and the probability operand. The seed uses compiler-managed `tl.dot` exchange. | At the batched short anchor, compiled MMA consumes register fragments and the kernel includes shared matrix stores and loads [MEASURED, GB300 compiled seed]. Leave exchange allocation to Triton and record the compiled footprint. | Report compiler shared and local memory. A global probability handoff or an extra launch falsifies the fused decision. |
| General ragged, probability × V | Query rows × KV columns at score accumulation and probability consumption. The anchor's compiler selects a TMEM probability tile. | FP32 scores read from TMEM, then normalized BF16 probabilities written to TMEM for the value MMA [MEASURED, GB300 compiled seed]. | Report compiler shared, TMEM and local memory. A global probability handoff or an extra launch falsifies the fused decision. |
| Long, Q × K and probability × V input supply | Q rows × features, K features × KV columns in the matrix view, V KV rows × features. [SOURCE: smem] | Descriptor TMA write → matrix shared-descriptor read [MEASURED, GB300 compiled seed]. Q lives for the CTA, and a K/V slot lives through its final consumer. | Shared tile and ring allocation. Missing shared allocation or exceeding the B200 envelope falsifies this path. |
| Long, probability × V probability operand | Query rows × KV columns at score accumulation and probability consumption. TMEM probability operand. | Matrix score to FP32 TMEM, softmax reads score and writes BF16 to the TMEM probability tile, matrix role consumes that tile [MEASURED, GB300 compiled seed]. | Resident score and probability tiles plus the FP32 TMEM output accumulator. A missing TMEM allocation or global intermediate falsifies this path. |

- **Long issue and live-set contract** — [ESTIMATE, staged source]. The score tile is released once softmax has read it. The matrix role can issue the next score ahead of the prior probability × V update. Softmax owns row max and sum, and waits for the prior value update before any accumulator rescale and the next probability publication. The score-processing live set is one score fragment plus row statistics and address state. Its BF16 conversion ends the FP32 probability fragment's lifetime. The rescale/epilogue can hold one FP32 output fragment plus row scalars, with the durable accumulator in TMEM. Use compiler metadata and local-traffic counters to report spills. If the budget fails, shorten temporary live ranges, then remeasure and send persistent failures to meta with the measured constraint.

#### D0.3 Long-path issue order and live-set budget [VERIFY: ncu-direct]

- **Action** — Complete D0.2's long-path topology with the wait-target and live-set contract below.
- **Purpose** — Give softmax a window for score processing while the matrix role advances, and bound the temporary payload held across the prior value update.
- **Trigger condition** — On the contiguous long path, check the compiled seed schedule against the worked anchor and record the wait targets and simultaneous fragments. A correct schedule that already satisfies the contract can be delivered with build self-check evidence. Waiting for the current tile's value MMA before publishing that tile's probability would block its producer. Deferring the prior-tile wait until after rescale or probability publication would risk overwriting an operand or racing the accumulator.
- **Cost** — The current FP32 probability fragment stays live across the prior-value wait and can coexist with an FP32 accumulator reload during correction. Account for both fragments in the B200 resource check. The non-accumulator caps below budget logical data and auxiliary state. Compiled register allocation and local-memory traffic are checked separately.
- **Depends on** — ⇐ D0.2

**Wait targets and coexisting fragments** [MEASURED, scoped seed compilation and locked GB300 run in Worked Example]. Let `i` be the current logical KV tile, `S` the ring depth and `L` the last tile. The matrix issue round and the softmax round use the same tile numbering.

| Segment | Wait target and overlap window | Coexisting lane-distributed fragments |
|---|---|---|
| Warmup and supply | Matrix waits once for the prologue's stationary Q transfer and then for the K/V pair of current tile `i`, posted by the producer ahead of consumption. The producer can fill all initially free slots. On reuse for tile `i` it waits for the slot release on completion of the value MMA for tile `i-S`, issued in matrix round `i-S+1`. The first score chain primes the loop. The first round has no prior score-read or value wait. | Softmax row max, sum and causal limit. The supply and matrix roles carry descriptors, addresses and phase state. |
| Score read and release | Before issuing the score MMA for `i`, matrix waits for softmax's read of score `i-1` from the previous round. Softmax waits for score MMA `i` from the current matrix round. It reads that score from TMEM and completes the same-tile read rendezvous before releasing the score slot. | One FP32 score fragment and row, index and handoff state. |
| Mask, scale and online softmax | After issuing score MMA `i`, matrix waits for publication of probability `i-1` from the previous softmax round, then issues value MMA `i-1` in matrix round `i`. Softmax applies causal mask and scale, reduces the row max, forms the exponentials and correction factor, and reduces the tile sum before waiting for that value chain. This work can cover value MMA `i-1` and, after releasing the score slot, score MMA `i+1` when there is a next score. | One FP32 score-to-probability fragment, row max and sum state, the correction factor and mask/address temporaries. The probability transform consumes the score fragment. |
| Prior-value wait and correction | Softmax waits for value MMA `i-1` from matrix round `i` before it touches the output accumulator or reuses the probability slot. Conditional accumulator correction can run while score MMA `i+1` is outstanding. | FP32 probability `i`, row state and the correction factor can coexist with one FP32 output accumulator reload during rescale. End the reload's lifetime at its TMEM writeback. |
| Probability publication | BF16 packing, the running sum update and the same-tile TMEM write rendezvous can also cover score MMA `i+1`. Signal publication after the rendezvous. Packing consumes the FP32 probability values and ends their live range. Value MMA `i` then reads that tile in matrix round `i+1` or in the drain. | A converting probability fragment and row/address state. During packing, charge the unconverted FP32 values and the already packed BF16 values to the same fragment budget. |
| Drain and epilogue | Matrix's final probability wait targets tile `L` from the last softmax round, and its drain issues value MMA `L`. Softmax carries the denominator into the wait for that drain MMA. Final accumulator load and normalization occur after the wait. The empty stream skips both drain waits. | Final row max and sum, output and LSE addressing, and one transient output fragment through normalization and BF16 conversion. No score or probability fragment survives into the drain. |

- **Spill yield order** — If the fragment cap or compiled B200 envelope is exceeded, or local spill traffic rises above the matched seed reading, first shorten mask, predicate and address live ranges. If pressure persists at correction, test a smaller transient slice of the accumulator reload [ESTIMATE, candidate] while keeping the wait and publication order. Recheck paired correctness, tensor utilization and local sectors. If pressure persists, report the failing segment and the measured resource bill to meta.

### M0-gate

- [ ] **Entry prerequisite** — Attach a passing whole-machine smoke certificate on the gate tree. The actual DPS entry lowers and completes on every real card workload, covering every dispatch path. Record the workload, kernel activity and synchronization result with `max_diff=n/a`.
- [ ] **Correctness** [VERIFY: correctness] — The unscoped card judge passes both output tensors on every workload under §5. Where the eager reference uses multiple launches, record output response to changed inputs and inspect per-tensor diffs if correctness fails.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Each timed call has exactly one attention-kernel launch [ESTIMATE, fusion contract], with no extra launch for staging, output initialization or LSE. At the tiny reference example this reduces total launches from the eager count in Worked Example to the seed count [MEASURED, locked GB300 NCU]. Count distinct launch IDs per invocation in scoped NCU or GPU activity in a locked-runner smoke probe. Measure per-call activity for all card cases, including prior board timing misses.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the seed's block shapes at the worked anchor inputs [MEASURED, locked GB300 NCU], verify the corresponding query-tile grids, and check resource ceilings on every path using compiled metadata. For the long path, record shared and TMEM allocations and compiler spill footprint. The shared allocation must fit the B200 envelope and accommodate the live Q and KV tiles.
- [ ] **Sync mechanism-verification line** [VERIFY: ncu-direct] — On the long anchor the median `stall_barrier` is at most the matched seed reading times the band factor in Worked Example [ESTIMATE, anchored to locked GB300 NCU]. Use scoped NCU through the card runner because the automatic run hook is disabled.
- [ ] **Feed mechanism-verification line** [VERIFY: ncu-direct] — For the batched short, general ragged and long anchors, the median `stall_long_sb` is at most each matched seed reading times the same band factor [ESTIMATE, anchored to locked GB300 NCU]. Pair each reading with its own launch footprint.
- [ ] **Overlap mechanism-verification line** [VERIFY: ncu-direct] — On the long anchor, the median `tensor_pct` must meet the lower bound in Worked Example [ESTIMATE, anchored to locked GB300 NCU]. Compare the same kernel scope and launch footprint. If it misses, check the tile targeted by each wait and the work between issue and wait. Use `stall_barrier` as attribution evidence for this overlap check.
- [ ] **Coverage and timing health** — Record positive harness timing for every case, the device-span basis, and the unscoped device geomean versus archived `T_b` [MEASURED, gate job]. M0 closure requires a valid full-group reading and has no absolute speed cutoff.

Submit `M0-gate` alone. A fast geomean with a missed mechanism line requires attribution before closure.

| Ruling | Evidence and disposition |
|---|---|
| PASS | Record the satisfied criterion and measured job on one line. |
| DEFERRED | Requires a same-envelope reference pass, measured local nonresponse with a mechanism explanation, and a named later structural gate responsible for the falsification test. Correctness and structural completion are rigid. M0 is the last structural phase in this graph, so closure requires final resolution of applicable lines. |
| INFEASIBLE | Record a metric-by-metric reference comparison and the measured counterproof under §6. Hand the finding to meta for the stop ruling. |
| N/A (workload-structural) | Remove a line only upon evidence of structural inapplicability. The launch and correctness requirements apply to the whole frozen card. |

## 4. Known dead ends

The iteration-zero trajectory has no evaluated decision, so the dead-end table is empty.

## 5. Global correctness / performance gate

- Correctness uses the SOL-ExecBench shape, dtype, sanity, matched-ratio and integrity checks on the original card, with thresholds in Worked Example. Check the request slice and head mapping for value errors, and the causal offset and logarithm base for LSE errors. Equal negative infinities are allowed under the card's sanity rule.
- Compare full-group geomeans only on the archived `cupti_kernel_span` basis. Preserve the card's workloads, inputs, correctness rounds and timings. Use official B200 evaluation to compare SOL and verify complete timing coverage.

| Signal | Health check |
|---|---|
| Missing GPU activity on a workload | Confirm the selected path launches and writes both outputs on real inputs, then verify profiler activity attribution with the existing runner. |
| Excess launch count | Inspect work outside the fused launch, including allocations that trigger initialization and any separate metadata or epilogue launch. |
| Excess barrier stalls | Inspect long-ring slot release and the score/probability handoff against the matched seed. |
| Excess long-scoreboard stalls | Inspect the request-offset prologue and K/V supply on the matched path. |
| High local traffic or over-budget allocation | Check compiled register/scratch metadata, active CTA limits, and the tile-local live set. Report loss of residency or persistent spills with the profile. |

## 6. Rules

- Delivery can use one or several decision commits. Build commits are NEUTRAL and require local self-check evidence. The closing gate is a standalone row and owns whole-machine correctness and acceptance. After green, measure changed trees and keep the best valid result within measurement noise.
- Record a bundled row under joined decision IDs and name the shared tile, register, memory and synchronization budgets it uses. Attribute one reading to the bundle. If the same bundle FAILs twice in a row, unbundle, isolate the failing mechanism and smoke each repair before reassembly. Any newly mounted high-risk runtime mechanism gets its own whole-machine smoke. Apply the driver placeholder and restoration ledger rules if a temporary failure workaround is necessary.
- Freeze the signature and resource topology at M0 closure. Later changes require a milestone decision. Tag readings [MEASURED] with workload, platform and job and tag proposed numbers [ESTIMATE] with their basis.
- Permitted inputs are the card and checked-in starting `kernel.py`, licensed files under `prior/`, the milestone, and the Triton hardware KB. Respect the driver's reference-source fence and sealed-reference restrictions. Online code may not be copied into the milestone, KB or probes. The harness rejects integrity or source-fence violations. Keep hardware interface examples in the KB and kernel bodies in the student's implementation.
- For INFEASIBLE, compare every missed line with the reference, document the resource and mechanism limit, and give meta the counterproof. The stop takes effect through meta's `cause_class: INFEASIBLE` with BLOCKED reachability and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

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

- [MEASURED, frozen card] `Hq=32`, `Hkv=8`, `D=128`, so each KV head serves four query heads. The 21 workloads have `Tq=Tk`; offsets are those in the card's paired indptr inputs.

| Workloads [MEASURED, frozen card] | Requests | Query/KV tokens | Seed dispatch |
|---|---:|---:|---|
| wl1, wl7, wl13 | 1 | 1 | singleton |
| wl0, wl6, wl12 | 1 | 7 | tiny scalar |
| wl10, wl11 | 1 | 18 | short tensor |
| wl2, wl8, wl9, wl14, wl15 | 1 | 35 | short tensor |
| wl17, wl18 | 1 | 71 | short tensor |
| wl3 | 2 | 81 | short tensor |
| wl20 | 5 | 92 | short tensor |
| wl16 | 15 | 982 | general ragged |
| wl19 | 10 | 12571 | contiguous long |
| wl5 | 36 | 12845 | contiguous long |
| wl4 | 25 | 13557 | contiguous long |

| Path | Starting parameters [ESTIMATE, transcribed from staged seed] |
|---|---|
| Singleton | One request and one token on either side. One warp, one CTA per query head. |
| Tiny scalar | One request, `Tq ≤ 35`, `0 < Tk ≤ 8`, after singleton selection. One warp per query row/head CTA. |
| Short tensor | `Tq ≤ 128` and `0 < Tk ≤ 128` after smaller paths. Tile has 16 packed query rows, four heads per KV head, power-of-two KV tile with a 16-column minimum, four warps and one initial stage. |
| General ragged | Other inputs after the eligible contiguous long route. Tile has 64 packed query rows and four heads per KV head. Prefix and masked-tail KV widths are 64 and 32, with four warps and two initial stages. |
| Contiguous long | `Tq ≥ 4096`, `Tk > 0`, with the seed's contiguous tensor guard. Tile has 32 query tokens by four heads, KV width 128, one TMA warp, one matrix warp and four softmax warps. Start with two KV slots and the seed's softmax margin of 8 in its base-two score units. The payload estimate is 160 KiB shared per CTA before control state and padding. Use compiled TMEM allocation for residency. |

| Anchor | Locked GB300 NCU of staged seed [MEASURED] | Banded gate threshold [ESTIMATE] |
|---|---|---|
| wl0 tiny scalar | Existing preflight job 1795757890: eight launches over eight calls, block 32, grid 7 × 32, zero static/dynamic shared. Local eager reference probe: 31 GPU kernel launches in one call. | One launch per call, or 30 fewer than the matched eager reference. |
| wl1 singleton | One launch per call, block 32, grid 32, zero static/dynamic shared. | Match the launch geometry. |
| wl3 batched short | One launch per call, block 128, grid 21 × 8, 36864 B dynamic shared, `stall_long_sb` median 2.745. | `stall_long_sb ≤ 3.43125`. |
| wl16 general ragged | One launch per call, block 128, grid 600, 81952 B dynamic shared, 256 allocated TMEM columns in compiled metadata, `stall_long_sb` median 2.08. | `stall_long_sb ≤ 2.60`. |
| wl4 long | One launch per call, compiled block 256, grid 3576, 164156 B dynamic shared, 512 allocated TMEM columns in compiled metadata, `stall_barrier` median 2.06, `stall_long_sb` median 1.30. Local load/store sectors were 5347712 and 4457632 per launch. | `stall_barrier ≤ 2.575` and `stall_long_sb ≤ 1.625`. The stall bands use 1.25× the seed median, allowing run variation while catching excess handoff or feed waiting. |

- [MEASURED, wl4, locked GB300 runner reading 1795759030] The seed's `_gluon_long` cubin and compiler IR show the score and value issue order and the two TMEM rendezvous. The producer can start two K/V transfers before slot reuse. The matrix prewarms one score MMA beat before any value MMA. The softmax layout has 128 lanes with one packed query row per lane. A full score, FP32 probability or FP32 output fragment is 128 words per lane. The packed BF16 probability or output is 64 words per lane. The compiled rescale loads a full output fragment while the FP32 probability is still live. Across eight matching NCU launches, median `tensor_pct` was 23.33% (23.03–23.37%). The local load/store sectors matched the long-anchor row above.
- [ESTIMATE, D0.3 overlap gate] Require median `tensor_pct ≥ 21.0%` on the matched long anchor. This is about 90% of the measured seed median and leaves more room for run variation than the observed spread.

| D0.3 segment | Non-accumulator working-set cap [ESTIMATE, 32-bit words per softmax lane] |
|---|---|
| Warmup and supply | ≤32 auxiliary words for row, address and synchronization state. |
| Score read and release | ≤160 words for the 128-word score and the auxiliary allowance. |
| Mask, scale and online softmax | ≤160 words for the 128-word score-to-probability payload and the auxiliary allowance. |
| Prior-value wait and correction | ≤160 non-accumulator words for the 128-word probability and the auxiliary allowance, plus up to 128 words of transient FP32 accumulator outside this cap. |
| Probability publication | ≤160 words during conversion, falling to ≤96 after conversion with only the packed BF16 probability and auxiliary state. |
| Drain and epilogue | ≤32 words before accumulator load. Budget up to 160 including the transient normalized output and auxiliary state, falling to ≤96 after BF16 conversion. |

- [ESTIMATE, D0.3 cap basis] The auxiliary allowance is 32 words per softmax lane for row scalars, indices, addresses and handoff state. The limits describe logical fragment payloads and temporary headroom. Account separately for the producer and matrix roles' control registers, resident TMEM, rounded CTA register allocation and spill traffic. The two full fragments at rescale total 256 payload words per lane before control state, which explains why this anchor can spill despite fitting the B200 launch envelope.

- [MEASURED, `arch_baseline.json`] Official B200 `T_b` device-span geomean is 0.09606493986770405 ms. [ESTIMATE, configured governor target relative to that baseline] 0.0001624965 ms is about 0.1692% of `T_b`. M0 records the ratio from its own measured reading at closure.
- [MEASURED, `prior/baseline-b200.json`] The public B200 leader snapshot scored 0.95986. The staged seed's standalone submission timed 19 of 21 workloads and has no verified SOL. Its separate collection record identifies missing activity for wl6, wl10 and wl13. These records motivate full activity coverage. Local timing and numerical results still require an official B200 comparison.
- [MEASURED, locked GB300 `gpu_entry.sh all` authoring check] The staged seed passed correctness and recorded CUPTI timing on all 21 workloads. Device geomean was 0.0087 ms, with a local SOL estimate of 0.9102. The harness's separate timer consistency check reported unavailable because of a callback signature error. This run is a seed check; file the closing gate on the student lineage.
- [MEASURED, card judge configuration] Ten input rounds per workload. For each output tensor and round, the match bound is `|error| ≤ 0.01 + 0.01*|reference|` and the required matched ratio is 0.99. The card allows matched negative infinities.
- [ESTIMATE, repository B200 profile and roofline peak table] Use 8000 GB/s HBM bandwidth and 2500 TFLOPS dense BF16 as nominal peaks. The BF16 entry is derived from the profile's dense FP8 throughput.
- [ESTIMATE, B200 profile ceilings from `prior/HARDWARE.md`] 148 SMs. Shared memory is 48 KiB default per CTA, 227 KiB per CTA with opt-in, and 228 KiB total per SM. Registers are at most 255 per thread and 65,536 per SM, with up to 64 warps, 2,048 resident threads and 32 resident CTAs per SM. Each CTA is at most 1,024 threads. This dispatch uses ordinary CTAs. TMEM is limited to 512 columns per SM, including concurrent CTA allocations. HBM budget is 180,000,000,000 bytes including runtime headroom, card tensors, harness and native scratch. Any SM-sized launch or workspace must use the clamped `FK_TARGET_SMS` override when supplied and the queried SM count otherwise.
