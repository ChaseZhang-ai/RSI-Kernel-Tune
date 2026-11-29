# rsi-fb-007 milestone

## 0. Problem statement and target

- Scope is the full FP16 GEMM card in `eval/leaderboard/problem.json`. The fixed workload table is in the Worked Example.
- `gpu_entry.sh` and `eval/bench.py` run the frozen card. The definition reference is eager `A @ B.T`. The timing reference is the official B200 board's `T_b`. `eval/ncu_run.py` supplies scoped local diagnostics.
- [MEASURED, B200 `arch_baseline.json`] Full-card `T_b` is 0.016594995338012168 ms in the device window (`cupti_kernel_span`). [MEASURED, frozen board rows] The target is the same-window geometric mean of the card's `T_SOL` rows. [MEASURED, official campaign archive] The public leader is 1.0 SOL and the campaign has no verified full-coverage result.
- Grade on B200 SM100/SM100a. Use GB300 SM103 for launch, correctness and diagnostic profiling within the B200 envelope in §5.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(A, B, C)`. Inputs are FP16 `A[M,K]` and `B[N,K]`. The caller provides the FP16 destination `C[M,N]`.
- Each logical output is `C[m,n] = sum_k A[m,k] * B[n,k]`, stored in FP16. Index tensors by their supplied layout and write every valid logical output. An empty row extent has no output elements.
- Measure the complete A/B-to-C device span per call under `window.toml`, including all compute and writeback launches.

## 2. Decision DAG + phase order

- M0 certifies the runnable first-green kernel checkpoint. D0.5 is the sole new DAG node and supplies the missing topology and smoke evidence for the D0.4 checkpoint. Close `M0-gate` after the certification. The existing checkpoint supplies the implementation for this phase.
- Use the board `T_b` as the device-time reference. The board archive contains timing and coverage evidence. The exact D0.4 SM100 lowering and the matching inherited persistent profile supply the structural reference. Track their provenance separately in the Worked Example.

## 3. Decision details

### D0.5 Certify the D0.4 workload-scoped M0 topology

- **Action** — Certify the existing dispatch, dataflow and resource topology with workload-scoped compiled signatures and synchronized GPU launch evidence.
- **Purpose** — Establish which path actually executes on each reported failure geometry and where an official B200 launch stops. Distinguish the two-launch partials path, the persistent paths and the single-row reduction even when their outputs or aggregate times look similar.
- **Trigger condition** — The local judge has passed the full card and workload-scoped topology certification is missing. Prioritize the best incomplete official trial's failed workload, then check all four failures from the latest completed trial in the Worked Example on the same candidate source.
- **Cost** — Cross-compile the actual dispatches for SM100, use scoped GB300 runner probes for launch count, allocation and complete writes, and consume the matching official B200 acceptance round for UUID-level launch outcomes. Split-K costs one extra launch and a write/read of each FP32 partial inside the device window. The persistent routes cost CTA-private shared rings and TMEM. The segmented route also needs bounded shared output scratch and a store drain. Charge the workspace, metadata padding and simultaneous allocations against §5. Record each work item's failed route, producer or consumer, resource bound, and first failing operation if a predicate is falsified.
- **Depends on** — The existing first-green checkpoint identified in the Worked Example.
- **Build self-check** [VERIFY: correctness]. Record the source hash, GPU target, real tensor shapes, element strides, dtype and pointer alignment, chosen dispatch, ordered kernel launches and synchronized result in isolated scopes. Record SM100 compiler allocations and attach binary evidence for instruction selection and wait targets. Scope local profiling with `FK_LB_WORKLOAD_SCOPE` and replay full coverage with the scope cleared. Record the certification under `notes/`. Reuse the in-flight official evaluation when its source hash matches the certified tree.

**Algorithm contract and intermediate consumption-path ledger**

| Route | Ownership, dataflow and precision | Intermediate consumption |
|---|---|---|
| Dense single row / thin matrix | Each CTA owns its output columns. The single-row route reduces in FP32 using SIMT. The thin route combines CTA-local FP32 K partials. Both write FP16 directly. | CTA-local reduction, with no MMA result reused as an MMA operand. |
| Dense split-K | A CTA owns an output tile for one disjoint K interval. Scratch is logical `FP32[partition, M, N]`, dense in column order, with one producer per element and a separate same-stream merge. The merge consumes every partition exactly once in FP32 and writes the only FP16 output. Mask invalid rows at the producer. Keep the scratch live through the merge. | Global workspace passes from MMA to a sum. The MMA-to-MMA ledger ruling is none. Falsify the ABI with missing partials, premature reuse, extra writes or an incorrect merge against the card reference. |
| Persistent swapped direct / segmented writeback | Each worker owns its assigned output tiles. Both input streams feed one MMA role and the accumulator resides in FP32 TMEM across K. Swapped direct writeback restores the logical orientation and predicates the tail. Segmented writeback uses bounded FP16 scratch and the destination tensor map for tail coverage. | TMEM feeds the epilogue and is released after its last read. The MMA-to-MMA ledger ruling is none. |
| Stride-aware route | The layout and alignment guard precedes dense dispatch. A CTA owns an output tile through full K with FP32 accumulation and a masked FP16 store at the supplied strides. | CTA-local accumulator. The MMA-to-MMA ledger ruling is none. |

**Hardware topology contract**

- [SYNC: mbarrier-pipeline] on the persistent routes. Supply fills each free operand stage ahead of consumption. MMA waits for the current stage and releases it on retirement, then publishes the finished accumulator tile. The writer waits for that tile and releases its slot after the last TMEM read. On the segmented route, current-segment readback and conversion can overlap the preceding TMA store's source read. Scratch reuse waits for that preceding read, and exit drains the final store. The direct route releases the slot before its global stores complete. Initial stages and slots start free.
- The CTA-owned routes use compiler-managed intra-CTA staging and reductions. [GATHER: none] All GPU feed addresses are affine in logical indices. [PHASE: none] The persistent path has a single MMA consumer role.
- The shared exchanges below feed operands, reduce sums, support local layout changes or stage final output. The MMA-to-MMA consumption-path ledger is **none** for this operator.

| Shared resource | Write atom and owner | Read atom and user | Lifetime / evidence |
|---|---|---|---|
| Persistent logical A and B rings | Supply TMA global-to-shared fills | MMA reads both shared descriptors | Fill completion through same-stage MMA retirement. [MEASURED, inherited persistent binary audit and matching SM100 lowering] |
| Persistent handoff state | Supply transaction arrival, MMA completion and writer release | Phase wait on the corresponding stage or slot | Through the matching stage or slot generation. [MEASURED, same binary evidence] |
| Persistent compiler control state | Scalar shared stores of the TMEM handle and role state | Scalar shared loads by the relevant roles | Setup, role dispatch and teardown. [MEASURED, same binary evidence] |
| Persistent segmented output scratch | Vector shared store by the writer after FP32 conversion | TMA shared-to-global read | One output segment through completion of its source read. [MEASURED, same binary evidence] |
| Split-K operand stages | CTA vector async global-to-shared copies | Matrix loads into MMA registers for the register route. Shared-descriptor reads for the TMEM route. | Through the matching copy wait and final fragment read or MMA retirement. [MEASURED, D0.4 SM100 lowering] |
| Split-K CTA-local exchange | Vector shared stores for partial-output layout conversion and MMA completion arrivals on the TMEM route | Vector shared loads on the register route, matrix loads on the TMEM route, and completion waits | Layout scratch is used during partial writeback. Completion state lasts through the protected MMA stage. [MEASURED, D0.4 SM100 lowering] |
| Merge and single-row exchanges | Merge vector shared stores for lane redistribution. Single-row vector or scalar shared stores for FP32 cross-warp partials. | Merge vector shared loads. Single-row shared loads for the final reduction. | From publication to the corresponding read within the CTA. [MEASURED, D0.4 SM100 lowering] |
| Thin and stride-aware operand staging and layout scratch | Vector async copies into operand stages, with ordinary shared stores where the stride-aware path needs them. Shared matrix or scalar stores in local layout exchanges. | Matrix loads feed register MMA. Matrix or ordinary shared loads consume the layout exchanges. | Input staging lasts through its current slice's reads. Layout scratch lasts through redistribution of the corresponding fragment. [MEASURED, D0.4 SM100 lowering of the Worked Example controls] |

**Issue order and segmented live set**

| Segment | Wait target and permitted overlap | Values allowed to coexist |
|---|---|---|
| Persistent supply and MMA | Reuse only a retired operand stage. Fill future stages during consumption. MMA waits for the current ready stage and a free accumulator slot. Publish readiness after the last K stage. | Supply holds tensor-map coordinates, addresses and phase state. MMA holds shared descriptors, loop state and the TMEM slot handle. Operand payloads reside in the rings and the accumulator stays in TMEM. |
| Persistent writer and drain | The writer waits for the matching output tile. Direct output releases the slot after readback. Segmented output can overlap readback of the current segment with the previous store and release the slot after the final segment's readback. | One direct tile's fragments or one segmented slice's fragments at a time, plus address and predicate state. Conversion ends each FP32 fragment's live range. The drain holds store state only. |
| Split-K fill and compute | Await the current copies before consumption and allow future copies to remain in flight. With descriptor-fed MMA, await the protected stage's retirement before reusing it. | Stage addresses, row predicates, copy/phase state and current operands or descriptors. One FP32 output tile lives in registers or TMEM as specified in the Worked Example. |
| Split-K producer epilogue and merge | Drain the producer's K chain before publishing its partial. Same-stream order makes all partitions visible to the merge. Finish the FP32 reduction before FP16 conversion. | Producer holds one partial tile plus output addressing and any redistribution scratch. The merge holds one output slice's FP32 partials and address state. Conversion ends the FP32 sum's live range. |
| Other direct and stride-aware routes | Complete a stage's operand reads before recycling its shared slots where staged. Drain any CTA-local reduction before the final store. | Current input fragments, local FP32 partials, address and predicate state. Only the final FP32 sum and its progressively converted FP16 values reach writeback. |

- Use the Worked Example's starting live-set budgets and compiled metadata. A wrong wait generation, early scratch reuse, premature FP16 conversion, unexpected launch, or spill invalidates the affected topology item. If a live set spills, shorten converted fragment lifetimes and then address/control lifetimes within the same topology. If the excess persists, record the offending segment and spill sectors. Stage depth and layout mode are starting settings within the observed access families.

### M0-gate — Gate

- [ ] **Whole-machine smoke certificate** — Cite a same-tree runner `PROBE PASS` with synchronized launches at real card shapes for every delivered kernel and every workload. Require official B200 launch smoke for the five priority UUIDs in the Worked Example on this source. Use the official per-UUID completion/timing rows from the unchanged full-card evaluation if a dedicated official smoke endpoint is unavailable. A JIT build, receipt, GB300 launch or missing timing row leaves the corresponding B200 check open.
- [ ] **Correctness and dataflow continuity** [VERIFY: correctness] — Pass the unchanged full-card judge and integrity checks. On the scoped split-K rows, compare output against the definition reference and verify that distinct inputs produce the corresponding complete FP16 outputs. Diagnose constant output, missing partials, tail omissions and nonfinite values before closing.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Use the Worked Example's ordered kernel count, grids, block sizes and compiled resource envelopes on the scoped rows. Check both split-K launches individually. Require zero local spill-load and spill-store sectors on the scoped GPU profiles and enforce §5 for all compiled specializations. Use the binary and live-range records as supporting evidence for storage ownership and wait targets.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Match the scoped launch multiplicities in the Worked Example. Split-K must show one additional native launch relative to the measured persistent control, with the GEMM preceding the merge. On the matched GB300 persistent control, keep `stall_barrier` within the reference band in the Worked Example. If it misses, inspect the operand-ready, operand-free and accumulator-slot handoffs. Re-attribute a mechanism miss even if timing and output pass.
- [ ] **Gate row** — Submit `M0-gate` separately on the certified tree. Record the full-card device geomean and ratio to `T_b` in §0 for diagnosis. Close M0 on correct coverage, topology and mechanism evidence. Official full-coverage B200 SOL determines promotion.

| Ruling | Required record |
|---|---|
| PASS | One measured line with the result and job or official submission identifier. |
| DEFERRED | For an eligible metric, give measured same-envelope reference reachability, measured local nonresponse with attribution, and a named later gate with its planned falsification mechanism. At the last structural gate, close it or rule INFEASIBLE. Correctness and structural completion are binding here. |
| INFEASIBLE | Give the metric-by-metric reference comparison and the reachability counter-proof in §6. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

- The Worked Example's official runtime errors are source-specific observations. Use the first failing launch and route evidence before attributing any of them to a particular mechanism.

## 5. Global correctness / performance gate

- Use the frozen SOL judge, tolerances in the Worked Example, integrity checks and full workload coverage. Compare device geomean with the official `T_b` anchor. Rank and promote only by verified official B200 SOL after complete coverage.
- [ESTIMATE, fixed B200 hardware envelope from `prior/HARDWARE.md`] Per CTA allow up to 48 KiB shared at default and 227 KiB with opt-in, and up to 1,024 threads. Per SM allow 228 KiB shared, 65,536 32-bit registers with a 255-per-thread ceiling, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns (256 KiB). Charge actual allocation granularity and all co-resident CTAs. Use at most 8 CTAs per cluster unless explicit SM100 support and opt-in establish a limit up to 16. Respect a total HBM budget of 180,000,000,000 bytes with runtime headroom for both PyTorch and native allocations.
- [ESTIMATE, B200 scheduling policy] Cap persistent workers and SM-indexed scratch by the smaller of `FK_TARGET_SMS` and the device's actual SM count. Use the actual count when there is no override. Include staging, synchronization, register allocation and TMEM in the limiting-residency calculation. Use B200 = 1.0 for the verified FP16 operation and instruction path.

## 6. Rules

- Free delivery granularity within M0. Record every commit once with evidence provenance, preserve the measured performance watermark outside declared companion groups, and state the shared budgets and knobs if bundling decisions. Submit the gate row on its own.
- Label measured inputs with job, submission or artifact provenance and predicted quantities [ESTIMATE]. Mount high-risk launch mechanisms individually with a smoke before the next mount. If the same bundle fails twice in a row, unbundle and smoke the implicated mechanisms individually before trying the combination again.
- Freeze the signature and the certified topology at M0. Preserve the card, reference and timed window. Use the workspace source, card, licensed prior sources, run evidence and certified KB entries. Public material may inform mechanism descriptions. The milestone contains decisions and interface contracts. Oracle bodies, copied online code, and unlicensed source reuse are rejected.
- Before an INFEASIBLE ruling, give a metric-by-metric reference comparison and a reachability counter-proof. A stop requires meta's INFEASIBLE diagnosis with reachability BLOCKED and the optimized floor above the documented stop margin. Evidence of same-envelope reference reachability calls for continued diagnosis.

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

- [MEASURED, frozen card] `N = K = 4096`. FP16 dense inputs and output have element strides `(4096, 1)`. The frozen judge's defaults are `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99`. Inspect the actual pointer alignment at replay.

| Workloads | M in official card order [MEASURED, frozen card] |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl29 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

- [MEASURED, first-green job 1795823787 and `student/notes/m0-audit.txt`] D0.4 commit `0db00b42cdee5d38044309648510ead20db1b443`, source SHA-256 `090ee36f33bd1c7f8e4be2b76a872df81a2f1268d3ae5ae3328f3a4341f323d5`, passed all 43 workloads on GB300. Submission 107753 is pending for that source in the live feedback. [MEASURED, campaign archive and live feedback] Best incomplete B200 submission 107418 reported 0.410859 SOL with 42/43 timed. Latest completed submission 107714 reported 0.37351 SOL with 39/43 timed. Each marked UUID below returned `RUNTIME_ERROR`.

| Priority | Workload, rows and UUID [MEASURED, official result and card] | Board `T_b` (ms) [MEASURED, frozen B200 card] | Smoke target |
|---|---|---:|---|
| 107418 first | wl28, 32, `5230e6ed-48b8-4765-bc9f-a7cdaabed615` | 0.013984 | Register-MMA split-K producer and FP32 merge. Verify scratch allocation, handoff and complete output. |
| 107714 | wl10, 176, `beb5da20-954c-44ef-8f1b-35a5dd848b06` | 0.013888 | Swapped persistent MMA with masked direct stores. Verify final partial row tile. |
| 107714 | wl19, 104, `faac134d-36e3-4f99-809c-9e544ea5216f` | 0.0133285 | TMEM split-K producer and FP32 merge. Verify producer retirement, row mask and scratch handoff. |
| 107714 | wl34, 1, `e39649a6-6f42-4a1b-9731-b45a9a87f7a5` | 0.0151365 | Single-row SIMT reduction and direct write. Verify full column coverage. |
| 107714 | wl37, 972, `da2a2234-f5e9-4332-b62d-39865128153c` | 0.034432 | Persistent segmented epilogue. Verify tail bounds, last output segment and source-read drain. |

- [ESTIMATE, dispatch parameters from D0.4 source] Dense paths require 16-byte base alignment and contiguity. The stride-aware default uses a 32 × 64 × 64 tile, 4 warps and 3 requested stages. The single-row route uses 4 columns per CTA and 4 warps. The thin route for 2–16 rows uses 16 × 16 output coverage, K chunks of 128 and 4 CTA-local K parts, 4 warps and 3 requested stages.
- [ESTIMATE, D0.4 source] For 17–128 rows, split-K uses a rounded-up power-of-two row tile, 64 columns, K stage 64, 4 partitions, 4 warps and 3 requested stages. The merge covers 1,024 elements per CTA with 4 warps. The partial ABI costs `16 × M × N` bytes plus one write and one read of that span ([ESTIMATE] 2,097,152 bytes allocated on wl28 and 6,815,744 on wl19). The nonpersistent grid covers all output tiles and splits.
- [ESTIMATE, D0.4 source] Above 128 through 256 rows use swapped 64 × 128 × 128 tiles, 4 supply stages and 1 TMEM slot. Above 256 rows use 128 × 256 × 64 tiles, 4 supply stages, 2 TMEM slots and 32-column output segments. Group by 4 row tiles above 1,024 rows and otherwise by 1. Persistent grid is the lesser of output tiles and effective SM count ([ESTIMATE, B200 policy] 148 locally). Use wl0 as the direct persistent control and wl40 for slot rollover.

- [MEASURED, local architecture-reference evidence] Current job 1795823787 profiled wl0 at one persistent launch per call with grid 128 × 1 × 1, block 256 × 1 × 1, 196,844 dynamic shared bytes and zero spill-load and spill-store sectors. The locked GB300 replay of the matching prior seed in job 1795817255 recorded median `stall_barrier = 7.64` on wl0. [ESTIMATE, same-scope band from prior seed] Require `stall_barrier ≤ 9.55` (1.25× the measured median). This band detects added pipeline waiting and admits normal variation. The official architecture baseline has no NCU counters, so this comparison is local diagnostic evidence.

**SM100 specialization and lifetime evidence**

- The D0.4 finish audit confirmed FP16 inputs and FP32 accumulation in the compiled instruction paths. On wl28 the producer emits `HMMA.16816.F32`. The larger split-K specializations and both persistent variants use dense FP16 `tcgen05.mma` and FP32 TMEM. The merge performs FP32 adds. The single-row path uses FP32 SIMT. [MEASURED, D0.4 finish audit and SM100 compilation]
- [MEASURED, SM100 lowering of the D0.4 checkpoint with Triton 3.6.0] The table records captured dispatch from the card inputs, compiled thread count and dynamic shared/TMEM allocations. `cuobjdump` reports zero local and stack bytes on these specializations. On the nonpersistent split producer the register variant has two physical operand stages and the TMEM variants have three. On each route, the staged K slice is the compiler's unit of operand consumption.

| Scope and ordered launch | Grid | Threads per CTA | Dynamic shared bytes per CTA | TMEM columns per CTA | Resident CTAs per SM at most [ESTIMATE, B200 envelope] |
|---|---:|---:|---:|---:|---:|
| wl28 split producer → merge | 64 × 4 → 128 | 128 → 128 | 24,576 → 2,048 | 0 → 0 | 7 → 16 |
| wl19 split producer → merge | 64 × 4 → 416 | 128 → 128 | 73,744 → 2,048 | 64 → 0 | 3 → 16 |
| wl26 split producer → merge, middle row-tile control | 64 × 4 → 192 | 128 → 128 | 49,168 → 2,048 | 64 → 0 | 4 → 16 |
| wl10 swapped persistent | 96 | 256 | 196,844 | 64 | 1 |
| wl34 single-row reduction | 1,024 | 128 | 64 | 0 | 10 |
| wl37 segmented persistent | 128 | 256 | 204,900 | 512 | 1 |
| wl0 / wl40 persistent controls | 128 / 148 | 256 | 196,844 / 204,900 | 64 / 512 | 1 |
| wl42 thin control | 1 × 256 | 128 | 65,536 | 0 | 3 |
| wl28 geometry with non-unit A inner stride, layout control | 1 × 64 | 128 | 20,480 | 0 | 5 |

- [ESTIMATE, B200 occupancy calculation] For the listed starting specializations, bound resident CTAs by the minimum of the register, shared memory, warp, thread, CTA and TMEM limits, using rounded allocation amounts. The compiled shared-memory values are dynamic payload and include pipeline padding. Allow for compiler-reserved storage in addition to payload when checking the target, and apply shared-memory opt-in wherever required. Each persistent specialization fits one resident CTA per SM. The segmented path consumes the full SM TMEM budget. A greater staged allocation, an unexpected second CTA allocation on that path, or a spill falsifies the corresponding resource bound.
- [MEASURED, inherited SM100a/SM103a binary audit in archived run `261127-181539-e04b`, persistent D0.4 Worked Example] The persistent specialization's observed non-accumulator live GPR words per lane / uniform words per warp, for supply, MMA, writer entry, writeback and drain, are respectively **4/30, 5/53, 5/30, 40/30, —** for the swapped route and **13/21, 4/41, 19/14, 29/19, 9/10** for the segmented route. Writeback includes at most 64 and 32 simultaneous FP32 words per lane respectively. The matching D0.4 carryover code uses these as starting segment budgets.
- [MEASURED, SM100 `nvdisasm -plr` of the D0.4 specializations above] Peak live total GPR words per lane are 68 for the wl28 producer, 76 for the wl19 producer, 50 for the wl26 producer, 30 for the merge, 45 for the wl34 reduction, 116 for the thin control and 94 for the stride-aware control. [ESTIMATE, conservative segment budgets] Use each route's measured total as an upper bound on its non-accumulator GPR live set in each named segment. It includes accumulator registers wherever they are live. Record any segment exceeding that starting bound and the corresponding spill outcome. These are live-range audit quantities. The conformance gate bounds hardware allocations without prescribing compiler register assignments.
