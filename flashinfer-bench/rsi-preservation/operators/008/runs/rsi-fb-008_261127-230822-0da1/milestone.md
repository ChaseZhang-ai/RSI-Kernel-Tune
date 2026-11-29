# FP16 GEMM milestone

## 0. Problem statement and target

- Compute the FlashInfer-track destination-passing GEMM defined in `eval/leaderboard/problem.json`. Use its complete workload group, the definition's eager matmul for correctness, and the card's CUPTI device window.
- Architecture timing reference: official B200 SOL-ExecBench `T_b`, with a workload geomean of 0.04686828766748478 ms [MEASURED, official B200 board via `arch_baseline.json`]. The configured equivalence ratio is 1.0 [ESTIMATE, driver default], so the device target equals that geomean. The board archive supplies timings and has no per-kernel topology, wavefront or tensor-utilization trace.
- Official objective: full-coverage B200 SOL. Submission 107453 is the confirmed seed at 0.30316 and the recorded public leader, submission 104637, is at 1.0 [MEASURED, B200 campaign and board archive]. Use GB300 evidence for correctness, compatibility and diagnostics. Budget against B200 SM100/SM100a, applying any stricter physical limit, as specified in `prior/HARDWARE.md`. Normalize same-operation FP16 capacity to B200 = 1.0 [ESTIMATE, hardware-policy normalization].

target_ms: 0.04686828766748478
target_window: device

## 1. Problem contract (Math Spec)

- Inputs are FP16 `A[M,K]` and `B[N,K]`. Write FP16 `C[M,N]` to the caller's destination on the current stream. Respect the supplied layouts and strides for the supported card inputs.
- For every valid output index, compute `C[m,n] = sum_k A[m,k] * B[n,k]` with FP32 products/accumulation semantics and FP16 output rounding. An empty destination has no work. The evaluation card defines numeric tolerances and integrity checks.

## 2. Decision DAG + phase order

- M0 — D0.5 freezes the launch and resource topology, then M0-gate qualifies the whole call. The [MEASURED] official full-coverage seed supplies runtime coverage evidence. The matching seed source and the current D0.5 SM100a compilation supply observable construction evidence. The official timing reference is the sole performance anchor.
- M1 — After M0-gate PASS, test D1.3 as an independent producer loop-control change, then use M1-gate to qualify the result.

## 3. Decision details

### D0.5 Qualify the GEMM launch and resource topology

- Action: Keep a row-vector route for degenerate height, a split-K producer and same-stream finalizer for underfilled GEMM, and a full-K direct producer for the large tiled route, with the operand and output paths below. [VERIFY: correctness] [SYNC: none] [GATHER: none] [PHASE: none]
- Purpose: Cover the card with a resource-feasible FP16 contract and make producer or consumer failures observable by route. Prioritize the upper split and large direct routes exposed by official submissions 107640 and 106689 [MEASURED, official B200]. The lead comparison is the confirmed full-coverage seed. The extra-split configuration is the in-flight D0.5 hypothesis 107724 [ESTIMATE, official result pending].
- Trigger condition: Select the vector route for a single live row, split-K within the short-row tile regimes, and the direct route above them. For the upper short-row regime, use the larger admissible split count when the seed grid undersubscribes the target SM count and K partitions remain whole operand stages. Derive target SM count from the positive `FK_TARGET_SMS` override clamped to the queried count, or the queried count when unset. The launch table gives the starting stage settings. Dispatch is driven by shape, resource and layout properties.
- Cost: Split work improves grid fill at the cost of dense FP32 partials, an additional launch and a full partial reread. The direct route pays for its operand ring and final layout exchange. [ESTIMATE] Budget split storage at `sizeof(FP32) × splits × M × N`, plus its producer write and finalizer read traffic. Charge concurrent CTAs for rounded registers, padded SMEM including barriers and runtime reservation, and allocated TMEM columns. Reject a configuration if the B200 occupancy calculation leaves no resident CTA, maximum concurrent residency exceeds any resource ceiling, or a real-shape runtime check fails.
- Depends on: none. This is the sole construction decision.

**Launch and inter-kernel ledger**

| Route | Ownership and launch sequence | Storage, initialization and handoff |
|---|---|---|
| Vector | Each CTA owns a strip of output columns over the full reduction extent. FP32 thread accumulators feed a terminal reduction. | Input operands and intermediate sums remain local to the launch. Write FP16 directly to the destination. |
| Split | The producer owns one output tile and a disjoint contiguous K partition. The finalizer owns disjoint flat output strips. The producer uses the weight tile as the left MMA operand and presents the result in logical output orientation on writeback. | The caller path allocates dense FP32 `[split,M,N]` workspace. Each producer plain-stores every in-bounds entry of its plane exactly once, so full overwrite is the initialization contract. The same-stream finalizer uses global vector loads of all planes, adds in FP32, then converts and stores to the caller's strided FP16 destination. Producer completion orders all reads. Hold the workspace live through finalizer consumption. |
| Direct | Each CTA owns one output tile and all of K. Use activation-left MMA and grouped M rasterization with the actual height of the last group. | Keep the FP32 tile in TMEM across K, then convert and store FP16 directly to the caller's destination. No inter-kernel workspace. |

Launch ownership and ABI are source-derived from the SHA-matched 107453 seed and current D0.5 tree. The vector and direct routes use one launch and the split route uses a producer plus finalizer [ESTIMATE, launch count from ownership]. GB300 job 1795821473 directly observed both split launches [MEASURED, job 1795821473]. Establish producer-to-finalizer continuity as the first construction self-check. Check K partition coverage, masked output ownership, plane initialization and lifetime with a real same-stream call.

**Intermediate consumption-path and shared-buffer ledger**

MMA-produced intermediates consumed as a later MMA operand: none. The FP32 feedback is accumulator state, the split planes feed a scalar reduction, and the direct accumulator feeds an epilogue. The shared-buffer endorsements below come from SM100a disassembly and compiler IR of the supplied local implementations [MEASURED, SM100a offline compile of 107453 seed and D0.5]. The access atoms serve as report evidence.

| Buffer and consumer | Ruling and lifetime | Write-side atom | Read-side atom | Falsification |
|---|---|---|---|---|
| GEMM activation slot → MMA and weight slot → MMA | [SOURCE: smem] Cooperative affine supply. Own separate, padded FP16 operand rings through the corresponding MMA retirement. Logical transpose is a descriptor view where needed. | Vector asynchronous global-to-SMEM `LDGSTS.128` family for each operand | `UTCHMMA` shared descriptors for both operands | Check both operands and stage indexing if a ring is missing, recopied or rewritten before the consumer retires. |
| GEMM retirement slots → reuse and drain | [SOURCE: smem] Ring-phase state lives through drain. Cooperative supply and a compiler-elected MMA issuer share a CTA. | Barrier initialization and MMA completion arrival | Phase-targeted barrier wait | A wait on the wrong phase or slot fails the contract even when the final launch sometimes completes. |
| Split tile → strided FP32 plane store | [SOURCE: smem] Terminal layout exchange after TMEM load and operand drain. Reuse the drained shared allocation. | Matrix shared store `STSM` | Vector shared load `LDS.128`, then vector global store | An extra landing, missing wait or uncovered plane entry fails the handoff. |
| Direct tile → strided FP16 output | [SOURCE: smem] Terminal layout exchange after TMEM load, with FP16 conversion before landing. Reuse the drained shared allocation. | Vector shared store `STS.128` | Matrix shared load `LDSM`, then vector global store | A second live FP32 copy after conversion or a store outside the output mask fails the epilogue contract. |
| Vector warp sums → final column reducer | [SOURCE: smem] FP32 cross-warp scratch after the final register FMA and warp shuffle. | Scalar shared store `STS` | Scalar shared load `LDS` after CTA synchronization | A wrong column or warp contribution fails the final sum. |

The finalizer has no shared exchange. Its FP32 inputs are vector global loads from the intermediate plane ledger. All index streams are affine. There is no separate producer warpgroup or staggered same-role consumer pair. Compiler-managed copy waits and MMA retirement stay inside the cooperative CTA contract.

**Issue order and segmented live-set contract**

The compiled order below is [MEASURED, SM100a compiler IR/PTX and disassembly of the 107453 seed and current D0.5]. The board timing reference's issue topology remains unobserved. A supply stage holds one operand pair for a logical K beat. The MMA instructions for that beat share a retirement signal. For an operand ring with depth `s`, the starting schedule pre-warms `s−1` tile pairs, issuing activation then weight copies for each pair. The first readiness wait targets the first prologue tile, followed by its MMA and supply into the spare slot. In steady state, the readiness wait for tile `i` targets its previously issued copies. The MMA for `i` issues before the retirement wait for `i−1`. Only then may supply of `i+s−1` reuse the oldest slot, while MMA `i` is in flight. At the tail, retire the last MMA and drain the copy stream before reusing SMEM or reading the accumulator for writeback. Wait depth and swizzle are starting levers within this relation.

| Segment | Allowed concurrent live set | Non-accumulator budget and lifetime |
|---|---|---|
| GEMM prologue | CTA coordinates, split bounds, affine addresses and masks, prologue operand slots, retirement words, one FP32 TMEM tile | At most `s−1` prefetched operand pairs before the first MMA, inside the allocated ring. Use the RF setup cap in the example. |
| GEMM issue and refill | One FP32 TMEM tile, current and retiring descriptors, ring indices, address/mask state and copy destinations | At most `s` live shared operand pairs plus retirement state. Operand payload stays out of the RF. Use the RF stream cap in the example. An overwrite before the previous tile retires or an unconditional per-tile MMA drain falsifies the intended overlap. |
| GEMM drain and writeback | The terminal accumulator, one output layout fragment, output addresses/masks and the terminal exchange | Operand ring and retirement state expire before exchange reuse. Charge terminal scratch by its measured alias high-water mark. Conversion ends the upstream FP32 fragment's live range on the direct route. The split route retains FP32 through its plane store. Use the conservative RF drain cap, which includes accumulator readout. |
| Vector and finalizer | Vector route keeps one FP32 running sum per local element with one current operand fragment per input, then reduces and discards the wider fragment. Finalizer keeps the current output strip's FP32 sums, plane values and addressing. | Bound by the route's RF cap and shared allocation in the example. The final FP16 conversion ends the FP32 live range, and the finalizer uses no SMEM. |

On a spill, shorten address and mask lifetimes and rematerialize cheap affine terms first. Next remove duplicate converted or upstream fragments and narrow the live store group within the same exchange path. If spills persist, report the offending segment, live objects and SM100 metadata for a scoped probe of compiler scheduling at the existing topology.

**SM100 runtime qualification**

- Reproduce the exact submission pairs in the Worked Example with the card's workload, data types, strides and allocator shifts. Record actual pointer alignment, device architecture, driver/Triton build, compiled resource footprint, launch geometry, and producer versus finalizer status. Cross-compile all card specializations for SM100a, including row-mask and alignment variants.
- On GB300, run the unchanged card with the B200 cap and isolate the first failing launch by synchronizing after the producer and finalizer in an untimed smoke probe. For upper split, check partition bounds, shared-memory opt-in, retirement phase before slot reuse, and producer plane coverage. For large direct, check final group geometry, tail predicates, stride/offset arithmetic, kernel resource admission and final store extent. Repeat with the card's shifted addresses and changed inputs to expose stale workspace or alignment/launch assumptions.
- For official B200 qualification, require completion and correctness for the same flagged UUIDs and the full group on the exact evaluated source hash. An incomplete official result falsifies qualification on B200. The failed submissions report only runtime status, so retain stage pressure, synchronization and indexing as testable hypotheses.

### M0 Gate

- Prerequisite — whole-machine smoke certificate with each selected route lowered for its real workload and all local launches completed using the B200 cap. Record a probe PASS with the evaluated tree.
- Correctness [VERIFY: correctness] — the untouched card passes its full group, including the reproduced UUIDs in the Worked Example. Confirm split output responds to changed inputs and matches the reference even when the workspace previously held different values.
- Mechanism-verification line [VERIFY: correctness] — require a launch/continuity probe PASS with a named trace showing the split producer followed by its same-stream finalizer, and a single launch on the vector and direct routes, with complete disjoint output coverage and valid masked tails [ESTIMATE, counts derived from the launch ledger]. The local two-launch split trace is corroborated by job 1795821473 [MEASURED]. For split retirement, check the SM100a compiler trace for the previous-tile wait and refill-before-current-retirement relation, with no slot reuse before its own retirement. Attach compiler/trace observations as evidence.
- Architecture conformance — run the resource check using SM100 compiled allocations and the house limits in the Worked Example. The split route carries exactly its planned FP32 workspace and the other routes carry no global intermediate [ESTIMATE, ABI accounting]. Require zero GEMM spill sectors where measured, or zero compiled local/stack spill footprint at SM100 cross-compile [ESTIMATE, the live-set contract keeps MMA state in TMEM and forbids spilling]. There is no absolute M0 timing line.
- Gate rulings — record PASS as one line with a job or official run. DEFERRED requires measured reference reachability in the same envelope, measured local non-response with a mechanism explanation, and a named receiving gate with a falsifiable prediction. This sole gate settles all lines. Correctness and structural completion are rigid. N/A removes an objectively inapplicable runtime-discovered line. INFEASIBLE requires the §6 comparison and driver ruling.

### D1.3 Unroll the upper split-K producer loop

- Action: Test a two-beat steady-state K loop [ESTIMATE, unroll factor] on the upper split-K producer, holding tile, split count, operand ring depth, wait targets and per-beat issue and retirement order fixed against the qualified D0.5 control.
- Purpose: Reduce loop-control overhead on the dominant producer. [MEASURED, GB300 job 1795821473 and iteration 0 ledger] The GEMM took 90.6% of kernel time, with 36.04% tensor activity and a long-scoreboard reading of 8.05. Use these readings to diagnose exposed latency and use the official B200 result to evaluate the gain. The incomplete deeper-ring result in the Worked Example motivates holding the ring fixed and checking coverage on both affected workloads.
- Trigger condition: Run after M0-gate PASS on the upper split-K route with a steady-state K loop and at least one complete pair of beats [ESTIMATE, minimum work for the unroll factor]. Preserve each partition's accumulator update order and cover any unpaired final beat exactly once. Apply the existing launch qualification to both row-alignment classes.
- Cost: [ESTIMATE] The larger loop body can extend address and descriptor live ranges, raise register pressure, or alter compiler scheduling. Bound the launch by the upper-route SM100 allocations and effective residency in the Worked Example. Treat spill, residency loss, changed wait or slot lifetimes, or unchanged loop back-edge frequency as falsifiers. Split workspace, finalizer, and off-route dispatch follow D0.5.
- Depends on: ⇐ D0.5.

### M1 Gate

- Mechanism-verification line — require a paired `PROBE PASS` on the qualified and candidate SM100a builds at identical launch settings. Use their compiled loop bodies and trip counts to calculate taken steady-state K-loop back-edges per logical beat, with prologue and tail accounted for separately. Expect fewer per beat with the rate approaching one half of the control for long loops [ESTIMATE, two logical beats per steady-state trip]. Record counts by row-alignment class and attach SASS control-flow and wait-target evidence to the probe report. The official timing archive supplies no matched instruction counts.
- Resource conformance — require the probe to confirm unchanged FP16 tensor-core input and FP32 accumulator paths, the D0.5 wait and slot-reuse relations, zero compiled spills, and effective SM100 residency at least equal to the matched control. Use rounded compiled registers, SMEM including the runtime reservation, TMEM, warps and threads to check the Worked Example bounds.
- Correctness [VERIFY: correctness] — run the unchanged full card on GB300 with the B200 cap, including the flagged cases at base and shifted addresses. Isolate the producer and finalizer in untimed smoke when reproducing the runtime failures. Require full official B200 coverage on the exact candidate source before promotion.
- Performance — report the official full-card device geomean relative to the §0 B200 timing reference and compare official SOL to the standing full-coverage seed. Require a higher full-coverage score for promotion. Where the official D0.5 control has matching workload timings, compare the affected producer route's workloads in the same device window to test the unroll's contribution. Record pending official comparisons as pending and use GB300 timings for diagnosis.
- Gate rulings — record a clean PASS with its job or official run. DEFERRED requires measured reference reachability in the same resource envelope, measured local non-response with a mechanism explanation, and a named receiving gate. At the last gate close each deferred line or seek an INFEASIBLE ruling under §6. Use N/A for objectively inapplicable runtime-discovered lines. Correctness and structural completion are rigid.

## 4. Known dead ends

| Evidence | Symptom | Retry precondition |
|---|---|---|
| [MEASURED, official B200 submissions 107640 and 106689] Incomplete timing coverage | Runtime failures on the specific split and large direct cases in the Worked Example. The status does not identify a root cause. | Attach route-isolated launch evidence for the flagged cases and obtain a full SM100 grading result for a changed candidate. |

## 5. Global correctness / performance gate

- Run the unchanged SOL-ExecBench correctness and integrity checks over the complete card. Each workload uses its own tolerance when supplied. Card defaults are absolute tolerance 0.01, relative tolerance 0.01 and required matched ratio 0.99 [MEASURED, `eval/leaderboard.py` configuration]. Preserve the repeat, displaced allocations and input integrity checks.
- Compare the official result to the confirmed full-coverage seed and leader. Separately track the workload geomean in the device window specified in §0. Keep coverage binary and leave the B200 scoring protocol intact.
- Use local launch traces and resource metadata for diagnosis. A missing finalizer or stale output points to the workspace ledger. A launch error calls for per-route resource and mask checks. High shared bank conflicts point to the access layout and swizzle. High wavefront volume with low conflicts points to scalarization, duplicated landings or redundant staging. For weak overlap with normal traffic, inspect wait targets and lookahead before reviewing advisory barrier stall. The archive has no matched reference wavefront or tensor utilization band.

## 6. Rules

- Deliver any construction slice permitted by the decision graph. Before green record neutral build checkpoints with compilation and probe evidence, mounting runtime-sensitive mechanisms individually with smoke coverage. Deliver the gate as its own row. After green record each commit with its measured result and keep the performance watermark within measurement noise. Record the shared knobs and resources of any bundle and use its composite decision ID for attribution.
- If the same bundle fails whole-machine checks twice in a row, unbundle before retrying. Any temporary conservative mechanism is a failure response only. Record it with `[PLACEHOLDER: D0.5 → real form]`, and clear it with `[RESTORED: D0.5]` after the real mechanism returns. Clear outstanding placeholders before closing the gate.
- Keep the signature and the resource topology frozen once qualified. Separate [MEASURED] readings and [ESTIMATE] calculations and cite their sources. Use official B200 evidence for promotion. Retain the confirmed full-coverage artifact while pending variants are graded.
- Read the task card, the current permitted worktree, `prior/`, and certified `hw_kb/` for interface usage. Follow the source licenses. Treat the oracle, hidden references and other unpublished implementation trees as forbidden. Reject copied optimized bodies, including transliterations, and copied online code. Keep the milestone to decisions, values and contracts.
- For INFEASIBLE, document measured local attempts and a metric-by-metric reference comparison with resource envelope and reachability counter-evidence. A reference meeting the metric in the same envelope rules out that exception. Only an INFEASIBLE diagnosis accepted by the driver can stop the loop.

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

- Scope [MEASURED, frozen card and official reference archive]: `N=4096`, `K=14336`, FP16 input and output, and 43 workloads. `M` values are 136 through 256 in steps of 8, 72 through 128 in steps of 8, and 1, 2, 4, 7, 8, 15, 16, 24, 32, 35, 40, 48, 56, 64, 70, 972, 2053, 2379, 8192. `eval/leaderboard/problem.json` supplies the UUID and official baseline for each.
- B200 ceilings [MEASURED, hardware specification in `prior/HARDWARE.md`]: 148 SMs, 48 KiB default/static and 227 KiB opt-in per CTA, 228 KiB SMEM and 65,536 32-bit registers per SM, 255 registers/thread, 64 warps, 2,048 threads and 32 CTAs per SM, 1,024 threads/CTA, 512 TMEM columns per SM and 180,000,000,000 B HBM including all harness and native allocations with headroom. These routes use single-CTA MMA, with no cluster. Normalize FP16 capacity to B200 and count rounded physical allocations.

| Field regime | CTA tile M×N×K or vector block | Split count / stages / warps | Dynamic SMEM B / TMEM columns | GEMM CTA ceiling from SMEM and TMEM |
|---|---:|---:|---:|---:|
| M = 1 | N×K = 2×2048 | 1 / 1 / 4 | 32 / 0 | Apply all resource limits |
| 2 ≤ M ≤ 16 | 16×64×128 | 2 / 3 / 4 | 61456 / 32 | 3 |
| 16 < M ≤ 32 | 32×64×128 | 2 / 3 / 4 | 73744 / 32 | 3 |
| 32 < M ≤ 64 | 64×64×128 | 2 / 3 / 4 | 98320 / 64 | 2 |
| 64 < M ≤ 128 | 128×64×64 | 2 / 4 / 4 | 98320 / 128 | 2 |
| 128 < M ≤ 256, seed grid reaches SM target | 256×64×64 | 2 / 3 / 4 | 122896 / 256 | 1 |
| 128 < M ≤ 256, seed grid below SM target | 256×64×64 | 4 / 2 / 4 | 81936 / 256 | 2 |
| M > 256 | 128×128×64 | 1 / 4 / 4 | 131088 / 128 | 1 |

The tile and initial configuration columns cite [MEASURED, source inspection of SHA-matched 107453 and D0.5 tree]. The resource column cites [MEASURED, Triton 3.6.0 SM100a compiler metadata for the contiguous card layout, including aligned and runtime-masked row cases]. The CTA ceilings are [ESTIMATE, floor of B200 SMEM and TMEM budgets divided by per-CTA allocation, including the 1024 B cubin reservation on these producer samples]. The occupancy limit is the minimum over all resources. Examples of starting shared-space accounts [ESTIMATE] are `2 × 2 B × 64 × (256+64) + 16 B = 81936 B` for the upper four-split operand banks and retirement slots, and `4 × 2 B × 64 × (128+128) + 16 B = 131088 B` for the large direct route. Terminal exchanges alias the drained ring. At M=256 the four-split workspace is 16 MiB [ESTIMATE, `4 × 256 × 4096 × 4 B`], with 256 producer CTAs from a 128-CTA seed grid against a 148-SM target [ESTIMATE, grid formula]. This is a nonpersistent grid. The respective finalizers start at 256 and 1024 output elements/CTA, four warps, and zero SMEM/TMEM [MEASURED, SM100a compile with two and four planes]. The direct grid starts with M groups of eight tiles [MEASURED, 107453 seed source].

| RF segment | B200-safe working-set budget in 32-bit GPRs per thread | Basis |
|---|---:|---|
| GEMM setup | ≤112 | [ESTIMATE, rounded SM100a static GPR liveness for setup and prologue] |
| GEMM stream | ≤112 | [ESTIMATE, rounded SM100a static GPR liveness for copy/issue/refill while the accumulator stays in TMEM] |
| GEMM drain and exchange | ≤192 | [ESTIMATE, rounded SM100a static GPR liveness for accumulator readout/terminal layout and stores, conservatively counting the whole readout] |
| Vector accumulation / reduction and store | ≤72 / ≤16 | [ESTIMATE, rounded SM100a static liveness including vector sums and terminal reduction state] |
| Finalizer load and sum / store | ≤40 / ≤16 | [ESTIMATE, rounded SM100a static liveness including both plane-count variants] |

These caps describe allowed live sets. For occupancy use compiled register allocation rounded at hardware granularity. [MEASURED, SM100a cubin disassembly of the current four-split route] the no-row-divisibility variant peaks at 105 setup, 107 stream and 149 drain live GPRs, and the row-divisible variant peaks at 100, 99 and 185. [MEASURED, GB300 job 1795821473] The current four-split route showed 81936 B dynamic SMEM, a 128-thread CTA, a 64×4 producer grid, and zero local load/store sectors on wl0. [MEASURED, GB300 job 1795821128] The current tree passed local correctness on all 43 workloads. The B200 runtime outcome for this hash remains pending.

| Official B200 evidence | Card workload and shape | Priority runtime check |
|---|---|---|
| 107640, 0.333145, 40/43 [MEASURED] | wl8 M=192 `b33eab64-ca2c-4e16-b880-0bb7059e515f`, wl10 M=176 `726e6d54-da22-468e-bc4b-b4c1b2e99d06`, wl11 M=168 `37318eb4-8bc9-4813-90ce-4bd0139f619c` | Isolate upper split producer and merge. Check both row-alignment classes and SMEM opt-in/slot lifetime. The submitted four-stage upper route reported 163856 B dynamic SMEM and 256 TMEM columns in the campaign's cross-compile [MEASURED, `prior/B200_CAMPAIGN.json`]. |
| 106689, 0.39931, 38/43 [MEASURED] | wl6 M=208 `9788b814-c382-4dfe-ab2f-8d49d8dd55c6`, wl14 M=144 `15753be8-7edf-465b-8779-5126e94c0c59` | Check upper split partition and plane coverage with real allocation shifts. |
| 106689, same incomplete trial [MEASURED] | wl39 M=2053 `f26dcf61-735a-4465-b3db-46195e4ba5df`, wl40 M=8192 `86b21a3d-66e2-4837-9e15-948f282ed2df`, wl41 M=2379 `917fc869-5332-4d61-8d62-ce03ed0d83b8` | Check the large direct layout and admission over a full tile multiple and partial output tiles, including partial M groups. |

[MEASURED, campaign queue] Submission 107724 evaluates this D0.5 source and remains pending. Require an official full-coverage result to rank it against 107453. A route-specific runtime failure or failure to improve the confirmed full B200 score falsifies promotion of the extra-split hypothesis.

- D1.3 loop trips [ESTIMATE, `K / (splits × tile_K)` from the card and D0.5 launch table]: the upper four-split and two-split partitions have 56 and 112 logical beats, respectively, giving 28 and 56 paired trips before compiler peeling. Use compiled trip counts for the actual taken-back-edge comparison.
- D1.3 resource bounds [ESTIMATE, D0.5 launch table and B200 capacity]: the upper four-split/two-stage variant has a dynamic SMEM budget of 81936 B plus the runtime reservation, and the upper two-split/three-stage variant has a budget of 122896 B plus the reservation. Each has 128 threads and at most 256 TMEM columns per CTA. With the 1024 B reservation, their SMEM/TMEM ceilings are respectively two and one CTAs per SM. Preserve the actual rounded-resource residency of the matched control and account for HBM using the same FP32 workspace.
- D1.3 coverage evidence [MEASURED, latest completed official B200 trial]: the five-stage upper-route submission 107670 scored 0.341692 with 41/43 timed. Reproduce wl9 (M=184, `578e2ace-fb97-4bff-9ef1-c6977b6ed23f`) on the upper split route and wl27 (M=40, `b59efd2c-08e8-40ec-b18f-33b0847fda3e`) on the lower split route. For wl9 check launch admission, wait/slot retirement and finalizer continuity at the fixed D0.5 depth. For wl27 check the existing lower producer and finalizer path independently. Retest the five failures of 106689 listed above in the same full-card run.
