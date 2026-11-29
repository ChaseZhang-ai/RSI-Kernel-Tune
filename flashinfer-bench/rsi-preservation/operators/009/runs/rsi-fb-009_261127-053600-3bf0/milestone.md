# FP16 GEMM milestone

## 0. Problem statement and target

- Operator — destination-passing dense GEMM with weights stored as rows. The caller owns the output. The scored group and its fixed axes are listed in Worked Example.
- Scoring reference — [MEASURED] B200 board `T_b` geomean of 0.020025820182257865 ms in `arch_baseline.json`. The run compares device times on the `cupti_kernel_span` basis defined by `window.toml` and `eval/leaderboard.py`. The board reference has latency data and an empty NCU signature. The in-job correctness reference is the card's eager PyTorch matmul. `eval/bench.py` runs the full group and `eval/ncu_run.py` profiles one scoped workload.
- Target — reproduce the board's group SOL timing. [MEASURED, board card] The geomean of per-workload `t_sol_ms` supplies the governor's target (an implied [ESTIMATE] ratio of about 2.31574 from the board `T_b` geomean). The official comparison uses the device window on B200.

target_ms: 0.0086476865
target_window: device

- Starting evidence — [MEASURED, archived B200 submission 106253] The prior passed the full scored group at 0.026049 ms geomean and official SOL 0.375971. [MEASURED, archived B200 submission 104667] The public leader scored SOL 1.0. Use `prior/submission.py` for architecture decisions and `prior/baseline-b200.json` for those archived results. A new official evaluation is required to compare the delivered tree against either result.
- Hardware — B200 SM100/SM100a is the grading target. [ESTIMATE, B200 hardware envelope from the run constraints and `target/B200.json`] Use 148 SMs, 8 TB/s peak HBM bandwidth, a 180,000,000,000-byte HBM budget, 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM. Apply the 65,536-register/SM, 255-register/thread, 64-warp/SM, 2,048-thread/SM, 32-CTA/SM, 1,024-thread/CTA and 512-TMEM-column/SM limits using actual allocation granularity and concurrent residency. The diagnosis uses [ESTIMATE] 2.25 PFLOP/s dense FP16 peak for its compute floor. [MEASURED, job 1795757830] Local profiling uses GB300 SM103a at locked SM/memory clocks of 1500/3996 MHz. Use the local runner for directional evidence and verify SM100 lowering for official workloads.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Layout and ownership |
| --- | --- | --- | --- |
| `A` | `[M,K]` | FP16 | Activation rows with reduction index along the inner dimension |
| `B` | `[N,K]` | FP16 | Weight rows with reduction index along the inner dimension |
| `C` | `[M,N]` | FP16 | Caller-provided destination with one column per weight row |

- Interface — `run(A, B, C)` writes the destination in place. The card supplies contiguous tensors. The starting entry also handles valid strided or descriptor-misaligned views.
- Definition — `C[m,n] = cast_fp16(sum_k A[m,k] * B[n,k])`. Sum over the full reduction extent. The accumulation contract in §3 retains FP32 through the reduction.
- Check the interpretation of the physical weight rows, output stride, and the last partial output tile against the card reference.

## 2. Decision DAG + phase order

**M0 → M0-gate.** Establish dispatch, tile ownership, numeric precision and the persistent resource topology together so the finished entry covers the scored group. The archived seed is already present in `kernel.py`. Inspect and self-check each contract in construction order, adapting the seed where a contract requires it, including the target SM cap.

| Order | Decisions | Build self-check |
| --- | --- | --- |
| Interface | D0.1 | Confirm the DPS entry and its output ownership. |
| Direct paths | D0.2, D0.3 | Lower the vector, pointer and raster configurations. Smoke the descriptor supply separately and check the strided pointer path and partial tiles. |
| Persistent ownership | D0.4 | Check complete, disjoint tile assignment, including a partial group, a grid-limited case and a CTA that owns consecutive tiles in its local sequence. |
| Persistent supply | D0.5 | Smoke TMA input, the stage handoff and warp specialization individually as they are introduced. Exercise ring reuse. |
| Persistent destination | D0.6 | Check TMEM slot reuse and smoke the TMA output path separately, including a partial last M tile and the final store drain. |
| Persistent operand lifetime check | D0.7 | Verify the wait targets and segment caps together on the compiled persistent path, including an operand ring wrap across output tiles. |
| Acceptance | M0-gate | Submit a separate gate row on the completed tree after the full launch smoke certificate. |

## 3. Decision details

### M0 — first runnable architecture

### D0.1 Destination and reduction contract

- Action: Dispatch one GPU kernel per nonempty call and keep each output tile's complete reduction in that kernel, with FP32 accumulation and one final FP16 conversion. [VERIFY: correctness]
- Purpose: Preserve the DPS ABI and give each output element a single owner without an inter-kernel intermediate or split-K reduction.
- Trigger condition: Every scored call. A valid empty-row call completes without a launch.
- Cost: The active output accumulator remains live through the full K reduction. Global workspace for intermediate reductions is zero [ESTIMATE, single-owner dataflow from the seed].
- Depends on: — | ⇒ D0.2 D0.3 D0.4

### D0.2 Vector and pointer paths

- Action: Use output-column-parallel FP32 vector reduction for the narrowest aligned row regime and a stride-aware, nonpersistent tensor-core tile for the next short-row regime and descriptor-ineligible views. [VERIFY: ncu-direct]
- Purpose: Expose enough independent work with few activation rows and preserve coverage for the seed's non-descriptor inputs.
- Trigger condition: Apply the layout check before the row-regime dispatch in Worked Example. The pointer tile guards partial rows and uses the supplied strides. [SYNC: none] [GATHER: none] [PHASE: none] These paths have affine feeds and no specialized cross-role handoff or paired consumer partitions.
- Cost: The vector path streams weights with an FP32 weight fragment per program and reuses it for the activation rows in that program. The pointer path holds an FP32 accumulator and compiler-managed operand tiles for its reduction. Bound residency from the compiled thread, register and shared-memory allocations. [MEASURED, job 1795757830] The representative pointer launch used no local load or store sectors.
- Depends on: ⇐ D0.1

### D0.3 Descriptor raster path

- Action: Use one CTA per output tile with grouped M rasterization, descriptor-fed operands and a weight-first tensor dot. Restore logical output orientation at the epilogue. [VERIFY: ncu-direct]
- Purpose: Reuse weight tiles across adjacent M tiles while keeping the direct launch geometry of the prior.
- Trigger condition: Descriptor-eligible calls in the intermediate row regime in Worked Example. Guard the partial M tile at the destination. [SYNC: none] [GATHER: none] [PHASE: none] This path uses affine descriptors and compiler-managed staging within a single CTA tile.
- Cost: The logical `T_N × T_M` FP32 accumulator stays live across K. Compiler-managed A/B staging can overlap load of later K tiles with consumption of the current tile. The store conversion ends the FP32 fragment's lifetime. Use the seed warp allocation and compilation metadata to bound staging and registers. The stage counts are starting values.
- Depends on: ⇐ D0.1

### D0.4 Persistent work ownership and resource limits

- Action: Give each persistent CTA a disjoint grid-stride share of the grouped output-tile raster, with one input producer, one MMA issuer and a separate epilogue partition. [VERIFY: ncu-direct]
- Purpose: Reuse the same CTA's allocations across output tiles and allow independent supply, compute and store progress.
- Trigger condition: Descriptor-eligible calls in the large row regimes in Worked Example. Derive the ISA at runtime. Query the real device SM count and, when `FK_TARGET_SMS` is set, use the smaller of the override and the query.
- Cost: The grid is `min(effective_sms, output_tile_count)`. Charge compiled physical threads, including warp-specialization padding, and rounded registers, all shared memory and all TMEM for simultaneous resident CTAs. The Worked Example computes the initial persistent footprint and bounds its residency. Reject a configuration whose actual allocation exceeds the B200 envelope.
- Depends on: ⇐ D0.1 | ⇒ D0.5

### D0.5 Persistent operand supply and consumption

- Action: Use a CTA-owned ring of paired FP16 operand faces with TMA writes and descriptor-backed SM100 tensor MMA reads. Retire a stage only after that stage's MMA has finished reading it. [VERIFY: ncu-direct]
- Purpose: Permit later K-face copies while an earlier face is consumed and retain a CTA-local FP32 accumulator in TMEM throughout each tile's reduction.
- Trigger condition: The persistent path only. [SYNC: mbarrier-pipeline] Ready and free are distinct per-stage handoffs. [GATHER: none] Addresses are affine. [PHASE: none] There is one MMA issuer partition.
- Cost: Shared input payload is `S × (T_M + T_N) × T_K × sizeof(FP16)`, plus barrier state and compiled padding. A supply stage holds one K beat of both operands for the consumer. The prior's S is a starting value. Cross-tile operand sequencing keeps the stage phase valid through ring wrap.
- Depends on: ⇐ D0.4 | ⇒ D0.6

| Operand face | Owner and lifetime | Write atom | Read atom |
| --- | --- | --- | --- |
| Activation and weight faces | Producer owns a free stage through publication. The issuer owns the reads until MMA retirement releases it. | TMA bulk input | Tensor MMA shared descriptor |

- [ESTIMATE, prior source] At launch the producer can fill available stages ahead of the issuer, up to the starting ring depth. First MMA waits for the current tile's first beat. Each later MMA waits for its own beat's ready phase. On a wrapped stage the producer waits for retirement of the earlier beat that last used that physical slot, which can belong to the preceding output tile. Supply keeps advancing while MMA work is in flight.
- [ESTIMATE, prior source] Supply live set consists of descriptors, coordinates and handoff state plus the shared ring. MMA live set consists of one current operand-face pair by descriptor, current TMEM slot and loop/control state. Keep payloads in the declared memories and cap register working sets with the compiled B200 register budget in §0. A wrap probe that shows premature reuse, stale phase or a hang falsifies the handoff contract.

### D0.6 Persistent accumulator handoff and destination

- Action: Alternate completed FP32 tiles through two CTA-private TMEM slots and drain each tile through a single reusable FP16 shared output face to the caller's destination. [VERIFY: ncu-direct]
- Purpose: Let the epilogue convert and write the previous tile while the MMA partition computes the next tile in the other slot.
- Trigger condition: A completed persistent output tile is ready for store. Release its slot after the final TMEM read and protect the shared output face until its previous async store retires.
- Cost: Two unpacked FP32 TMEM tiles plus one FP16 store face, its handoff state and compiled padding. Charge the face as `T_M × P × sizeof(FP16)` for store chunk width `P`. Count both TMEM slots against concurrent SM residency. Keep one store chunk's worth of data live in epilogue registers and end FP32 liveness on conversion.
- Depends on: ⇐ D0.4 D0.5

| Output face | Owner and lifetime | Write atom | Read atom |
| --- | --- | --- | --- |
| FP16 output chunk | Epilogue owns the face and keeps it intact through the consuming store. | Cooperative register-to-shared store with the descriptor-compatible layout | TMA bulk output |

- [ESTIMATE, prior source] The epilogue waits for completion of the tile it is draining. The issuer waits on slot reuse for the older tile that last owned that slot. The slots start available so the issuer can advance to the alternate slot before the first epilogue finishes. The store-face reuse wait refers to the preceding issued store. Drain the final outstanding store before kernel completion.
- [ESTIMATE, prior source] The epilogue live set includes addressing and synchronization state plus one TMEM read/conversion chunk. The FP16 pack replaces the upstream FP32 values as they are consumed. The cap for the non-accumulator working set across each segment is the physical B200 register budget after accounting for other live work in the same CTA. Worked Example gives the chunk's per-lane load at peak. If spilling appears, first end stale coordinate and descriptor lifetimes, then limit the live conversion fragment within the store face. Persistent spills or excess allocations after those checks falsify the live-set budget.

**Intermediate consumption-path ledger** — None. No MMA result is consumed again as an MMA operand. The faces listed above are input supply and final-output transport, so the source-reuse ledger has no exchange buffer to endorse. The face families and wait relations come from the seed source [ESTIMATE]. No persistent memory-access or schedule trace was supplied.

### D0.7 Persistent operand issue order and working-set caps

- Action: Complete the D0.5 operand contract by pairing each persistent issue segment and its wait target with the fragments allowed to coexist and the corresponding live-word cap in Worked Example. [VERIFY: correctness]
- Purpose: Keep younger TMA copies eligible to run during older MMA work while bounding the register state carried across each wait.
- Trigger condition: Each persistent specialization, including a CTA that advances to another output tile after wrapping the operand ring. [EXPR: A=tma.async_copy_global_to_shared, mbarrier.wait, bw.tcgen05_commit; B=cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes, mbarrier.try_wait.parity.shared.b64, tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64; C=-]
- Cost: Count the peak live non-accumulator general and uniform register words together in each role and segment. The accumulator occupies TMEM. [ESTIMATE, transfer from the local SM103 measurement] Use the measured segment peaks as candidate caps for SM100 and check actual compiler allocation and concurrent residency against §0.
- Depends on: ⇐ D0.5 D0.6

Let `b` be the CTA-local beat ordinal across all its output tiles, `S` the operand ring depth, `q` the CTA-local output tile ordinal and `Q` the number of TMEM slots. The issue order and wait targets below come from the compiled starter path [MEASURED, job 1795760059 artifacts]. The ready phase is `floor(b/S) mod 2` and the free wait uses its complement. The done phase is `floor(q/Q) mod 2` and the slot-release wait uses its complement. These dependencies establish where overlap is possible. Dynamic overlap duration is unmeasured.

| Segment | Issue order, wait target and overlap | Fragments allowed to coexist | Non-accumulator cap |
| --- | --- | --- | --- |
| Supply tile setup | Prepare the current tile coordinates while earlier beats can remain in flight. Keep the beat ordinal across tile boundaries. | Tile and loop coordinates, source descriptor handles and ring control state. Previously issued payloads stay in the shared ring. | Supply setup peak in Worked Example |
| Supply beat | Wait on the free phase from beat `b-S` for the same physical stage, or the initially free phase on first use. Arm the ready handoff for the combined bytes, then enqueue activation followed by weight to that handoff. Advance to later free stages while older MMA groups can still be in flight. | Current beat coordinates, descriptor handles, stage addresses and handoff state. Younger copied faces and older MMA-read faces can coexist in different shared stages. | Supply beat peak in Worked Example |
| Issuer tile handoff | Acquire the TMEM slot released by the epilogue for tile `q-Q`, or its initial release on first use. Publish `done` for `q` after committing the last beat's retirement. The epilogue can wait on and drain `q-1` while the issuer works on `q` in the alternate slot. | Current output slot address, tile and ring control state, and release/done handles. The prior tile's payload stays in its TMEM slot for the epilogue. | Issuer tile peak in Worked Example |
| Issuer beat | Wait on the ready phase for beat `b` of the current tile. Issue that beat's MMA group into the current TMEM slot, then request the retirement arrival that frees the stage for beat `b+S`. The next wait targets its own ready beat. First MMA needs the first paired beat ready. The producer may prefill up to `S` stages without a fill-to-depth wait. | The current beat's shared descriptor group, destination address, ring counters and barrier state. A/B payloads stay in shared memory. End beat-specific descriptor lifetimes at their last issue. | Issuer beat peak in Worked Example |

- Verification uses a runner probe that checks the compiled issue and wait relations, including the two input copies sharing the current beat's ready handoff and a free wait that refers to a beat in the preceding tile. Check each segment's live-word count and confirm correct output on the reused stage and slot. Keep disassembly as report evidence and use the probe verdict for the schedule and live-set check. Use the existing M0 spill check for runtime resource evidence.
- If a segment exceeds its cap or spills, end dead coordinate and descriptor lifetimes at their last issue, then rematerialize cheap beat-local address arithmetic near its use. Recheck the same wait targets. A persistent excess, spill, stale phase or premature stage reuse falsifies the candidate.

### M0 Gate

- [ ] **Whole-machine smoke certificate.** On the delivered tree, a passing runner probe launches and synchronizes every branch at its scored shapes, covering the entire group. Include a valid strided or descriptor-misaligned call to exercise the additional pointer dispatch. Use the smoke verdict without comparing outputs.
- [ ] [VERIFY: correctness] Full-group `eval/bench.py --mode all` reports correctness PASS for every workload under §5. Submit `M0-gate` as its own row.
- [ ] [VERIFY: ncu-direct] Architecture conformance. A scoped launch census on the same tree records exactly one GPU kernel per scored call and the branch grid from Worked Example [ESTIMATE, prior dispatch and tile ownership]. Match compiled physical CTA sizes, registers, spills, shared memory and TMEM allocations against the B200 bounds. Collect the launch evidence for every workload and use compiled resource metadata per distinct specialization where automatic counters are unavailable.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] The launch census confirms persistent work reuse. Wherever persistent tile count exceeds the effective SM count, the measured grid equals the capped CTA count and is strictly smaller than the number of output tiles [ESTIMATE, D0.4 tile-ownership accounting]. Where the tile count fits, the measured grid equals that count. A work-ownership probe checks full, disjoint tile coverage and at least one prior-slot reuse on a multi-tile CTA. This catches a fallback to one CTA per output tile even when the final values match. The board reference has no launch census.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] Verify tensor-pipe engagement with positive `tensor_pct` on a scoped pointer, raster and persistent launch, and zero persistent spill load/store sectors [ESTIMATE, tensor-MMA dataflow and on-chip resource budget]. Compare the representative pointer reading with the matched starter preflight in Worked Example. The floor catches a missing tensor path and allows variation in effective utilization. The vector reduction uses a different execution pipe.
- [ ] [VERIFY: ncu-direct] Record `stall_barrier` on the persistent representative with its tensor and DRAM readings. Use it to attribute a missed mechanism line to wait targets, stage retirement or store backpressure. The board reference and prior supply no matched persistent stall band. Apply POLICY §3's advisory treatment of the absolute stall share.

**Four-state ruling**

| State | Record and disposition |
| --- | --- |
| PASS | Record one line with the mechanism, measured result and job, using `[MEASURED, job N]`. |
| DEFERRED | Requires measured same-envelope reference reachability, measured local lever nonresponse with a mechanism explanation, and a named later gate that owns a falsifiable change. Correctness and structural completion stay at this gate. M0 is the final gate in this patch, so close or rule any outstanding line here. |
| INFEASIBLE | Apply the evidence and stop protocol in §6. |
| N/A | Remove a line only if runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

The run log and governor ledger record a pre-evaluation exit caused by the missing milestone. No student decision has a measured dead-end ruling.

## 5. Global correctness / performance gate

- Correctness — preserve all scored workloads, inputs, precision checks and output tolerances. [ESTIMATE, thresholds specified by `eval/leaderboard.py`] The card uses `|C-ref| ≤ 0.01 + 0.01 × |ref|` with matched fraction at least 0.99, subject to the official validator's finiteness and other checks. Use the runner's verdict and per-output diffs.
- Performance — keep the card's locked-clock, cold-L2 per-call device protocol and the full-group geometric mean. Compare the official B200 reading with the board reference and target in §0. Report GB300 readings as directional evidence. The M0 gate has correctness, architecture and mechanism criteria.
- Advisory NCU — use `FK_LB_WORKLOAD_SCOPE` with the card NCU entry for per-workload profiles. Compare the representative pointer signature with the preflight. On persistent launches, low tensor utilization with elevated barrier stalls routes to the ready/free and done/released handoffs. Local spill traffic routes to the live-set budget. Use shared-memory, DRAM and warp metrics for attribution within each regime.

## 6. Rules

- The student may deliver any dependency-respecting slice. For a multi-decision delivery, join decision IDs with `+`, record the shared resource and knob budgets, and keep one reading and one ruling per bundle. A rejected bundle gets a dead-end row under its composite ID. Retry a smaller bundle or change the condition that caused the failure.
- Pre-green commits record `NEUTRAL` with compile and local GPU self-checks. Smoke each newly mounted high-risk runtime mechanism separately. The gate is a standalone acceptance row. After green, each delivery gets one reading under the driver's reuse rules and must preserve correctness and the performance watermark within measurement noise.
- If the same bundle fails the whole-machine run twice, unbundle it. If that failure requires a temporary conservative form, record `[PLACEHOLDER: D<x>.<y> → <real form>]` and restore each independent mechanism with a measured swap-back and `[RESTORED: D<x>.<y>]`. Clear the placeholder ledger before the gate.
- Freeze the signature and topology at M0. Stage counts are starting values. A future tuning decision must be added to the DAG before it is executed.
- Mark readings `[MEASURED, job N]` or with their archive source and mark derived expectations `[ESTIMATE]` with the formula or source. Use the B200 hardware limits for all local candidates and maintain allocator headroom for the judge and runtime.
- Read the delivered seed `kernel.py`, `prior/`, `eval/`, and the operator-agnostic Triton `hw_kb/` entries. Restricted sources include oracle code, competitor implementations and other student runs. Check licensing before taking any code from the prior, whose manifest lists an unknown license. The seed can be adapted in place. Reject imported kernel bodies or copied online code in the milestone, KB or probe. A hardware mechanism learned online requires GPU certification before it can enter the KB.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison. Escalate a disproven target through meta's `cause_class: INFEASIBLE` channel only when reachability is BLOCKED and the supported floor exceeds `1.20 × target` [ESTIMATE, template rule]. A metric the ref meets within the same envelope establishes reachability.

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

**Scored group** [MEASURED, board card `eval/leaderboard/problem.json`]. Fixed `N=5120`, `K=2048`. There are 25 workloads.

| Workload | M | Workload | M | Workload | M |
| --- | ---: | --- | ---: | --- | ---: |
| wl0 | 6 | wl9 | 64 | wl18 | 492 |
| wl1 | 1 | wl10 | 63 | wl19 | 14915 |
| wl2 | 34 | wl11 | 2 | wl20 | 32 |
| wl3 | 17 | wl12 | 93 | wl21 | 12853 |
| wl4 | 952 | wl13 | 4 | wl22 | 11006 |
| wl5 | 16 | wl14 | 289 | wl23 | 8828 |
| wl6 | 172 | wl15 | 5 | wl24 | 128 |
| wl7 | 16294 | wl16 | 25 | | |
| wl8 | 12251 | wl17 | 8 | | |

**Dispatch and starting values** [ESTIMATE, transcribed from `prior/submission.py`]. Dispatch from top to bottom. Tile order is `T_M × T_N × T_K`. `S` is the starting stage count and `P` is the output store chunk width.

| Predicate | Path | Tile or reduction ownership | Warps | Initial S | Initial P |
| --- | --- | --- | --- | --- | --- |
| `M=0` | Empty | Empty destination | — | — | — |
| A, B or C strided/noncontiguous or base misaligned to 16 B | Pointer | 32 × 128 × 64 | 4 | 3 | — |
| `M≤2` | Vector | 4 output columns per program, full K | 8 at M=1, 4 at M=2 | — | — |
| `M≤8` | Pointer | 16 × 16 × 128 | 2 | 4 | — |
| `M≤16` | Descriptor raster | 16 × 32 × 256 | 2 | 3 | — |
| `M≤32` | Descriptor raster | 32 × 32 × 256 | 4 | 3 | — |
| `M≤64` | Descriptor raster | 64 × 64 × 128 | 4 | 4 | — |
| `M≤128` | Descriptor raster | 128 × 64 × 128 | 4 | 4 | — |
| `M≤192` | Descriptor raster | 64 × 64 × 128 | 4 | 3 | — |
| `M≤384` or `768<M≤1024` | Persistent | 128 × 128 × 64 | 4 epilogue + 1 supply + 1 issuer logical | 5 | 64 |
| `M≤768` | Persistent | 128 × 256 × 64 | Same partitions | 4 | 128 |
| `M>1024` | Persistent | 128 × 256 × 64 | Same partitions | 4 | 32 |

- [ESTIMATE, seed mapping] Vector grid is `N/4`. Pointer grid is `(N/T_N, ceil(M/T_M))` and the raster grid is the product of those extents. Raster and persistent use M bands of up to 4 tiles with M varying fastest inside each band. Persistent grid is `min(effective_sms, ceil(M/T_M) × (N/T_N))`. With the run's 148-SM cap, wl14, wl18 and wl4 launch 120, 80 and 148 CTAs respectively. All six cases above the largest dispatch threshold launch 148 CTAs. At wl7 the tile count is 2,560, giving the gate a direct test of reuse across output tiles.
- [ESTIMATE, persistent raw resources from D0.5 and D0.6] The three table configurations consume 176, 224 and 200 KiB of operand plus output payload respectively, before padding, compiler allocations and barrier state. Raw handoff storage at 8 bytes per barrier is `(2S+4) × 8` bytes. The narrow TMEM pair costs 256 columns and each wide pair costs 512 columns before checking target allocation granularity. With the starting shared payload alone, at most one such CTA fits per SM. At the widest epilogue each of the 128 logical epilogue threads covers 128 output elements in its store chunk. Account for temporary FP32/FP16 overlap and use compiled register/spill readings. The tight 224 KiB starting case has at most 2,976 bytes left below the opt-in ceiling after raw barriers, before alignment and compiler overhead. If that case exceeds the ceiling, reject the offending allocation and use a legal narrower store chunk within the same path.
- [ESTIMATE, I/O floor] At the largest scored M, the three FP16 tensors cost `2 × (M×K + N×K + M×N)` bytes, about 255 MB before judge, allocator and runtime allocations. Charge all concurrent allocations to §0; this architecture adds no intermediate HBM workspace.
- [MEASURED, job 1795757830] On wl0 the prior's pointer path had 64 threads, 320 CTAs, 24,576 B dynamic shared memory, 5.39–5.67% tensor activity, 24.56–27.58% DRAM throughput and zero local spill sectors on GB300. The full-group correctness and launch evidence for the delivered tree are required at M0-gate.

**D0.7 segment caps** — [MEASURED, job 1795760059 artifacts, SM103a] Peak simultaneous 32-bit general plus uniform register words, with predicate state excluded. Count the compiled role's live intervals, including the associated barrier polling blocks. The launch probe checked output slices and reported zero compiled spills in each specialization. An offline `nvdisasm` pass used a metadata-only copy of each cubin for live-range annotations and verified that the active instructions matched the launched binary.

| Segment | wl4 | wl18 | wl7 |
| --- | ---: | ---: | ---: |
| Supply tile setup | 22 | 22 | 22 |
| Supply beat | 25 | 27 | 27 |
| Issuer tile handoff | 19 | 20 | 20 |
| Issuer beat | 41 | 42 | 42 |

- [MEASURED, offline SM100a compile of job 1795760059's lowered IR] All three specializations had identical disassembled instruction streams to their SM103a counterparts. Their compiled shared-memory and TMEM allocations fit §0 with one resident CTA per SM. Official B200 runtime verification remains required.
- [ESTIMATE, D0.7 wait-target arithmetic] Use wl4 to exercise a tile boundary with a nonzero ring offset. With 32 beats per tile and `S=5`, a CTA issuing its second tile starts that tile at beat 32 in stage 2. The producer's free wait there targets beat 27 of the first tile. The issuer's ready wait targets beat 32 of the second tile.
