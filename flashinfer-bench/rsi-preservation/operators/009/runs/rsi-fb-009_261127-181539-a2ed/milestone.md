# rsi-fb-009 milestone

## 0. Problem statement and target

target_ms: 0.0086476865
target_window: device

- Operator: destination-passing FP16 GEMM with a transposed weight operand. The fixed workload list is in Worked Example.
- Timing reference: the official B200 SOL-ExecBench `T_b`, with full-group geomean `0.020025820182257865 ms` [MEASURED, `arch_baseline.json`]. The configured target is the same-window board `T_SOL` geomean [MEASURED, `eval/leaderboard/problem.json` and `task.toml`]. It is equivalent to a `2.31574308×` throughput ratio to `T_b` [ESTIMATE, division of the two archived time readings]. Use the CUPTI kernel span and the card's unmodified timing protocol. Official SOL is scored per workload and aggregated by the board.
- Correctness reference: the definition's `torch.matmul(A, B.T)`, evaluated by `eval/bench.py`. The board timing reference has no archived NCU signature. `eval/ncu_run.py` and the local profiles in Worked Example supply topology evidence for the current first-green delivery. The complete official B200 seed in `prior/` supplies campaign context.
- Target envelope [ESTIMATE, specification bounds from `prior/HARDWARE.md` and the B200 profile]: B200 SM100/SM100a, 148 SMs, 8 TB/s HBM peak and 180,000,000,000 bytes of capacity including harness, workspaces and runtime headroom. Per CTA, use at most 48 KiB by default or 227 KiB with opt-in, 1,024 threads and 255 registers per thread. Per SM, count rounded allocations against 228 KiB shared, 65,536 registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns. Derive the architecture and real SM count at runtime. Cap persistent scheduling and dependent workspace sizing by the smaller of the real SM count and `FK_TARGET_SMS` when set. B300 is for correctness and mechanism evidence under the card's locked runner.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| A | M × K | FP16 | Row-major on the card, with the existing strided-input path for applicable views |
| B | N × K | FP16 | Row-major on the card, with K on the contiguous axis |
| C | M × N | FP16 | Destination supplied by the caller |

- Interface: `run(A, B, C)` writes `C[m,n] = Σ_k A[m,k] × B[n,k]`. An empty M is a no-op. Preserve logical indexing on the existing stride-aware path and valid output rows on partial tiles.
- Correctness: the card's SOL tolerance and workload overrides govern. The card defaults are `max_atol = max_rtol = 1e-2` and required matched ratio `0.99` [MEASURED, frozen `eval/leaderboard.py` configuration]. Preserve the card's finite-value, zero-reference and multi-input integrity checks.

## 2. Decision DAG + phase order

| Phase | Decision | Dependency | Goal |
| --- | --- | --- | --- |
| M0 | D0.1 | Root | Fix dispatch, FP32 accumulation, shared and tensor-memory ownership, and the paired issue-order and live-set contract. |
| M1 | D1.1 | ⇐ D0.1 and M0 Gate | Price supply lookahead within the proven persistent topology after its launch and resource checks pass. |

- The board `T_b` is the timing baseline. Local NCU from the current tree is the mechanism comparison for corresponding compiled configurations. The reference has no published shared-access, stall or live-range counters in the run archive.
- The M0 branch boundaries, tile ownership, resource paths and issue-to-wait relations enter the topology freeze together. M1 owns only the stated lookahead lever. Mechanism certification uses scoped profiles and probes under the card. Static disassembly is report evidence in Triton mode.

## 3. Decision details

### M0 — Current-run architecture

#### D0.1 Resource topology and first runnable GEMM

- **Action:** Fix one output-owning launch per nonempty call with a row-count and layout dispatch across direct vector reduction, tiled pointer GEMM and persistent tensor-core GEMM.
- **Purpose:** Keep the smallest reductions free of descriptor setup, cover irregular tails and existing strided inputs through the pointer path, and overlap persistent operand delivery and output conversion with tensor work.
- **Trigger condition:** Required before M1. Route by layout eligibility and the regime table in Worked Example. Include the prior official runtime-error workloads in the launch and correctness evidence before tuning.
- **Cost:** The pointer path may reserve shared operand stages and a compiler-owned exchange face. The persistent path reserves paired operand stages, output scratch, synchronization state and rotating accumulator slots. The upper shared and TMEM configurations constrain residency to one CTA per SM [ESTIMATE, Worked Example].
- **Depends on:** Root ⇒ D1.1.
- **Verification:** [VERIFY: ncu-direct] Scoped launch/resource and overlap readings in M0 Gate. [VERIFY: correctness] Full card verdict and completed real-shape launches.

**Algorithm and ownership contract**

- Every active tile owns its full K reduction and writes its final FP16 result into C. Accumulate in FP32, including on the direct vector path, and convert at writeback. Cross-launch workspace and intermediate ABI are absent. Repeated tensor instructions update the same accumulator; it never becomes an A or B operand. This holds for register and TMEM destinations, regardless of the mathematical orientation of B.
- Pointer loads use affine strides and row-tail masking. The compiler may lower the pointer path to register-operand warp MMA or descriptor-fed tensor MMA with a local TMEM destination according to the tile. Keep the compiler-owned conversions within their supported specializations.
- Persistent execution uses an output-tile roster, affine operand addresses, a supply role, an MMA issue role and one epilogue group. [SYNC: mbarrier-pipeline] applies to the persistent stage and slot handoffs. [SYNC: none] applies to paths without distinct producer and consumer roles. [GATHER: none] [PHASE: none] apply throughout. The persistent epilogue can overlap a different output tile's MMA without requiring multiple same-role consumer groups.

**Intermediate consumption-path ledger and shared-memory endorsements**

MMA-output-to-MMA-operand intermediates: **none**. The persistent accumulator has physical M-row/N-column ownership in TMEM and is consumed by the output epilogue in that orientation. Pointer accumulators stay in their compiler-selected RF or TMEM destination until writeback. Direct reduction uses register partials. The rows below endorse the shared faces that have actual consumers, including compiler-owned faces and control storage. Paths and atoms are transcribed from the current first-green lowering [MEASURED, job 1795803802 cache and topology audit, Worked Example].

| Shared face / producer → consumer | Tile orientation and ruling | Write atom | Read atom | Lifetime and falsification |
| --- | --- | --- | --- | --- |
| Direct reduction scratch → warp reduction combine | FP32 partials from the current output row. [SOURCE: smem] for the compiler-owned collective. | Shared scalar or vector `STS`. | Shared `LDS`. | Scratch is scoped to the current row reduction. Reuse follows the collective synchronization. Carrying partials into the next row falsifies the row. |
| Pointer A and B operand stages → warp MMA | A owns M × K, B owns N × K. The B operand view presents K × N to MMA. [SOURCE: smem] for the input feed. | Vector async global-to-shared `LDGSTS` on the measured contiguous lowering. | Matrix `LDSM` into RF operands. | Release after the warp finishes using the loaded stage. A stage that waits for its own copy before any useful independent work calls for an issue-order review. |
| Pointer A and B operand stages → descriptor MMA | Same logical ownership. [SOURCE: smem] with descriptor reads into MMA. | Vector async `LDGSTS` in the audited contiguous tile. | Direct shared descriptors at `UTCHMMA`. | Reuse after MMA consumption completes. A lowered path that overwrites a stage before completion falsifies its ownership. |
| Pointer output exchange → coalesced or masked stores | Final output tile after the compiler's layout conversion. [SOURCE: smem] only where the lowering emits a shared exchange. | Matrix `STSM` on the audited warp-MMA case, vector `STS` on the audited descriptor case. | Matching `LDSM` or vector `LDS` respectively. | Epilogue lifetime only. A second live output tile or a redundant second landing falsifies the budget. |
| Pointer descriptor completion state → compute / drain | Nonpayload synchronization state. [SOURCE: smem]. | Shared barrier initialization and MMA completion arrival. | Shared barrier phase test/wait. | CTA-local. A wait matching the wrong stage or phase falsifies the row. |
| Persistent A ring → MMA and B ring → MMA | Separate FP16 faces for M × K and N × K. B uses the descriptor's transpose view. [SOURCE: smem]. | Separate TMA bulk `UTMALDG` writes. | Direct shared-descriptor `UTCHMMA` reads. | Supply owns the free slot and MMA owns the ready slot through consumption. An early overwrite or RF payload copy falsifies the ruling. |
| Persistent FP16 output slice → global C | One logical M × output-slice face after the TMEM load and conversion. [SOURCE: smem]. | Vector `STS.128` in the audited cases. | TMA bulk `UTMASTG`. | Reuse only after the outstanding store has consumed the face. Full-tile RF materialization or extra scratch falsifies the live-set account. |
| Persistent stage and slot completion state → waiting roles | Shared control for stage ready/free and accumulator done/released. [SOURCE: smem]. | TMA completion, MMA completion arrival or epilogue release, according to owner. | Phase tests/waits on the matching stage or slot. | CTA-local across output tiles. Wrong epoch, stale phase or reuse before arrival falsifies the contract. |

For a strided specialization with different alignment, classify the actual operand copy atom from the compiled image and check the corresponding launch and spill budgets. Its access instructions are [INFERRED] from the stride-aware source until inspected. Limit its total shared wavefronts to `1.5×` a same-layout verified control when available [ESTIMATE, POLICY §3]. The direct reduction reserves only the collective scratch endorsed above.

**Issue order and segmented live set**

| Segment | Issue order, wait target and overlap | Allowed simultaneous live set and release |
| --- | --- | --- |
| Direct reduction | Load the affine weight slice and matched activation slice, reduce in FP32 and complete the result before the next row's reduction. This branch has no async MMA chain. | Weight slice, current activation slice and reduction state. Release activation/product temporaries at reduction completion, and release FP32 result temporaries at conversion. |
| Pointer feed / compute | Warm the compiler's operand pipeline before the first consuming wait. Each consumer waits for the current K stage issued ahead of its consumption. Future-stage movement may overlap current-stage compute; the descriptor form also observes the preceding MMA's completion before reusing its operand stage. | Operand staging ring, current operand fragments where the MMA form uses RF, current RF or TMEM accumulator, and loop/address state. Admit one stage's RF operand fragments at a time unless the observed lowering and spill check justify the compiler's scheduled overlap. |
| Persistent supply / MMA | The prologue publishes the first stage before the consumer proceeds, with additional ready stages allowed up to ring capacity. Supply waits for the previous occupant of its ring position to retire, then fills a future consume beat while the current MMA batch runs. The issuer waits for the current beat's ready phase, then releases that stage on batch completion. | Each in-flight beat owns one A/B pair; fill state is addresses, descriptors and phase scalars. MMA carries descriptor/control state and the current output's FP32 TMEM accumulator. No persistent RF payload fragments are budgeted in either worker. |
| Persistent accumulator handoff | The MMA role waits on release of the slot's previous output tile before adoption. Epilogue waits for completion of its current output tile, issued by the MMA role, and can convert/store it while MMA computes a later tile in another slot. | The live accumulator set is the rotating FP32 TMEM slots. Epilogue admits one TMEM readback slice and its progressively packed FP16 representation, plus address/phase state. End the upstream FP32 slice range at conversion and before reading the next slice. Release the TMEM slot after its last slice read. |
| Persistent store | A prior store may remain in flight during readback/conversion of the next slice. Wait for the preceding store's scratch consumption before overwriting the face. Drain the final store before return. | One output scratch face plus descriptor/address state. The issued store consumes shared storage; it does not keep a second RF output slice live. |

- The persistent order is backed by the source role edges and audited `SYNCS`, `UTMALDG`, `UTCHMMA`, `UTCBAR`, `LDTM`, conversion, `STS` and `UTMASTG` in the compiled paths [MEASURED, topology audit]. Static order plus phase ownership establishes the required overlap relation. Actual exposed wait cost is a profiler reading.
- Budget [ESTIMATE]: for each persistent worker allow up to the control/descriptor allowance in Worked Example and zero RF operand payload words. In epilogue allow at most one slice of FP32 readback words plus its packed FP16 words and the same control allowance. For direct and pointer paths, the measured all-GPR live peaks in Worked Example are upper bounds on the non-accumulator subset for those configurations. For unmeasured configurations derive the per-thread bound from the compiled layout's live operand fragments, exchange slice and scalar state before launch. Check full compiled occupancy independently of this live-payload budget.
- Spill yield order: shorten address/index lifetimes and rematerialize cheap affine scalars, then end FP32 readback ranges at packing and sink stores/releases to the last dependent use. Continued spill falsifies this budget. Report the segment and compiled reading to meta before changing the wait relations or face inventory.

### M0 Gate

- [ ] Whole-machine smoke certificate first. Every dispatched kernel variant in the delivery list lowers and completes a real-shape launch. Cover tails, descriptor eligibility and the prior official failure cases in Worked Example.
- [ ] [VERIFY: correctness] Full unmodified card PASS and integrity PASS on the complete workload group.
- [ ] [VERIFY: ncu-direct] Architecture conformance. Scoped traces identify a single active GEMM launch and the compiled thread count, capped grid, shared bytes and TMEM reservation in Worked Example [MEASURED, topology audit]. Apply the specification ceilings in §0 to the exact delivery's compiled resources, including padding, barriers and concurrent allocations.
- [ ] [VERIFY: ncu-direct] Mechanism-verification line. On each audited persistent scope, tensor-active share is at least `0.80×` that scope's local reference value [ESTIMATE, topology audit in Worked Example]. This lower bound catches a collapsed tensor window. Pair it with zero local load/store spill sectors on the profiled pointer and persistent scopes [MEASURED, topology audit].
- [ ] [VERIFY: ncu-direct] Persistent handoff corroboration. For the audited persistent lowering compare `stall_barrier` to its scoped local reference with upper band `1.25×` [ESTIMATE, POLICY §9 and Worked Example]. Attribute a miss with the producer/consumer wait targets and the overlap reading before making a ruling. When the compiler changes the synchronization encoding, record barrier share for attribution and use the paired phase probe and tensor-activity line to judge overlap.
- [ ] Mechanism-verification line. A GPU probe must confirm stage and slot readiness/release through wrap and epilogue scratch reuse on the delivered tree. Archive compiled atom and issue-order reports with the probe verdict. For a shared atom left inferred, use the matched-control wavefront bound in D0.1 and diagnose both shared-volume and bank-conflict branches in §5.

### M1 — Supply lookahead within the fixed handoff

#### D1.1 Persistent ring depth

- **Action:** A/B one-stage changes in the persistent operand ring at fixed per-handoff consumer granularity and fixed output topology.
- **Purpose:** Test whether extra lookahead hides operand arrival, or a shorter ring reduces fill/drain and shared footprint without starving MMA. The shorter and deeper variants are independent comparisons to the same control.
- **Trigger condition:** M0 Gate PASS and matched supply/consumer granularity in the compiled handoff. One paired A/B uses the same workload, card runner and compiler. Prioritize the eligible depth variant under the B200 footprint in Worked Example. Use local results to certify the mechanism, with official full-coverage B200 timing deciding the winner. Compare against the queued trial and recent variant records when available.
- **Cost:** Each step changes shared footprint by one A/B pair plus synchronization state. Reject candidates exceeding the exact compiled B200 limit. The larger persistent tiles already occupy a full TMEM allocation, so a smaller ring on those tiles cannot create a second resident CTA [ESTIMATE, Worked Example].
- **Depends on:** ⇐ D0.1.

### M1 Gate

- [ ] [VERIFY: correctness] Full-group card PASS and integrity PASS on the accepted source.
- [ ] Performance: full-group geomean device time at most `0.020025820182257865 ms` [MEASURED, B200 `arch_baseline.json`]. This early line catches a group slower than board `T_b` and allows residual distance to `T_SOL`. §0 provides the global stop line.
- [ ] [VERIFY: ncu-direct] Mechanism-verification line. In a paired probe, each candidate's shared allocation changes in the direction of the tested ring depth by the expected A/B payload difference plus compiled barrier/padding difference [ESTIMATE, Worked Example]. Confirm the accepted depth's footprint and zero spill against the M0 control. If no alternative wins on the official B200 reading, record the paired mechanism result and retain the control.

## 4. Known dead ends

- The latest incomplete official trial reported runtime errors on the cases listed in Worked Example [MEASURED, submission 106738]. The grader supplied empty error details. The current pointer path replaces the seed's descriptor route for the affected small/mid bucket. The large failure also requires separate persistent launch coverage. The current GB300 first-green run covers both groups. An official fresh-build reading is required for attribution and B200 closure.

## 5. Global correctness / performance gate

- Full card correctness and integrity at all official workloads, then compare the CUPTI kernel-span geomean to the device target in §0. Track official SOL, complete workload coverage and the best confirmed B200 artifact using `prior/B200_CAMPAIGN.json`.
- The dispatch/resource mechanism and the timing line are both required for the corresponding milestone. A mismatched mechanism with acceptable timing requires attribution before closure.
- High bank conflicts → inspect the compiled access atom, layout and swizzle within its family. Excess shared wavefronts with clean bank conflicts → inspect scalarization, repeated landing or redundant staging. Low tensor-active share → check the wait target and independent work between issue and wait, then use barrier or scoreboard stalls for attribution. Local-memory sectors → inspect the segment's live set and apply its yield order.

## 6. Rules

- Deliver substeps at free granularity. A gate is its own ledger row. Before first green a substep compiles and uses a GPU self-check, with a NEUTRAL ledger row. Mount each high-risk runtime mechanism with its own smoke. After green measure each delivery once, cite its source and preserve the performance watermark outside documented noise. Record shared budgets and combined IDs for a bundled delivery. Revert a failed bundle as a unit and use smaller retries for member-level attribution.
- Freeze the signature and topology after M0. When the same bundle fails whole-machine evaluation twice in a row, unbundle and use the failure-triggered conservative path only as needed. Record each placeholder and its measured restoration in the ledger, and clear the placeholder ledger before the M0 gate can close.
- Mark hardware-derived budgets and unvalidated hypotheses [ESTIMATE]. Cite archived readings and reproducible job identifiers with [MEASURED]. The student may read the card, current source and logs, the supplied prior material and the local hardware KB. Source reuse requires a permitting license. The sealed reference and configured `ref_source_paths` are teacher-only. Use public explanatory material under its license. Copying an implementation from a sealed or online source or altering the judge, timing, workloads or integrity checks invalidates the delivery. `prior/SOURCES.json` records unknown licensing for the prior source.
- Four-state ruling per gate line. PASS takes one evidence line. N/A removes a structurally inapplicable line. DEFERRED requires same-envelope reference reachability, measured nonresponse within the present phase and a named later mechanism with a falsification test. Give each deferred line a final PASS or INFEASIBLE ruling at the final gate. INFEASIBLE requires a metric-by-metric reference comparison and is a stop only through meta diagnosis. Correctness and structural completion must close in their owning gate.

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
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

**Card and B200 campaign**

- K = 2048, N = 5120, with M by card index [MEASURED, `eval/leaderboard/problem.json`].

| Card indexes | M in card order |
| --- | --- |
| wl0–wl8 | 6, 1, 34, 17, 952, 16, 172, 16294, 12251 |
| wl9–wl17 | 64, 63, 2, 93, 4, 289, 5, 25, 8 |
| wl18–wl24 | 492, 14915, 32, 12853, 11006, 8828, 128 |

- Official best seed `106595` has SOL `0.395232` and `25/25` timed, against public leader `1.0` [MEASURED, `prior/B200_CAMPAIGN.json`]. Trial `107417` was queued in the supplied snapshot. Trial `106738` timed `20/25`. Its five runtime errors map to `wl2 M=34`, `wl5 M=16`, `wl6 M=172`, `wl7 M=16294` and `wl12 M=93` [MEASURED, campaign UUID join to the card]. Local job `1795803802` on delivery `4bfd6cf` passed `25/25` with fresh-input, global-state and reference-stability checks passing [MEASURED]. The official failure details do not identify the failing instructions.

**D0.1 dispatch and starting configurations** [MEASURED, source transcription from current delivery `4bfd6cf`, exercised by job `1795803802` on the card and profiled where listed below]. Starting pipeline values are lever inputs. The direct branch owns four output columns per CTA. Use eight warps for M=1 and four for M=2. The empty case returns before dispatch.

| Eligibility / M | Path | Tile M × N × K | Launch warp parameter | Stage start | Output role |
| --- | --- | --- | ---: | ---: | --- |
| Ineligible for contiguous aligned fast path | Stride-aware pointer | 32 × 128 × 64 | 4 | 3 | Masked direct C writes |
| M ≤ 2 | Vector reduction | Four columns per CTA, full K | 8 or 4 | — | FP32 reduction then FP16 store |
| 2 < M ≤ 8 | Pointer | 16 × 16 × 128 | 2 | 4 | Warp MMA on audited scope |
| 8 < M ≤ 16 | Pointer | 16 × 32 × 128 | 4 | 4 | Warp MMA on observed lowering |
| 16 < M ≤ 32 | Pointer | 32 × 32 × 128 | 4 | 4 | Warp MMA on observed lowering |
| 32 < M ≤ 64 | Pointer | 64 × 32 × 128 | 4 | 4 | Descriptor MMA on audited scope |
| 64 < M ≤ 192 | Pointer | 64 × 64 × 128 | 4 | 3 | Descriptor MMA on observed lowering |
| 192 < M ≤ 384 or 768 < M ≤ 1024 | Persistent | 128 × 128 × 64 | 4 | 5 | 64-column slices |
| 384 < M ≤ 768 | Persistent | 128 × 256 × 64 | 4 | 4 | 128-column slices |
| M > 1024 | Persistent | 128 × 256 × 64 | 4 | 4 | 32-column slices |

- Fast-path eligibility is contiguous with 16-byte alignment on A, B and C [MEASURED, current delivery's source]. Persistent roster groups four M tiles. It uses two FP32 TMEM slots, four epilogue warps and one active warp per supply and MMA role. Compiler padding yields a physical 256-thread CTA in the audited cubins [MEASURED, topology audit]. One 64-wide stage feeds one handoff batch, lowered to four K16 tensor instructions before its completion signal [MEASURED, topology audit]. The persistent prologue has one stage of mandatory readiness and may fill up to the ring depth. The pointer compiler's prologue and residue depend on the lowering and are recorded from each compiled image.

**Locked GB300 topology audit** [MEASURED, current delivery `4bfd6cf`, `gpu_entry.sh cmd`, 2026-11-27 18:46:46 UTC, `/tmp/rsi-topology-audit.B72iDD/`]. Each row is a scoped `eval/ncu_run.py` capture with the original card runner, local `FK_TARGET_SMS=148` and an inspected cubin. Shared includes dynamic allocation with zero static bytes on these scopes. All listed spill sectors are zero.

| Scope | Threads / CTAs | Shared bytes | TMEM columns | Tensor active % | Barrier stall ratio | Shared store + load wavefronts |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| wl0 pointer | 64 / 320 | 24,576 | 0 | 5.35 | 1.17 | 1,328 + 492,800 |
| wl2 pointer | 128 / 160 | 98,320 | 32 | 8.81 | 1.39 | 5,953 + 6,880 |
| wl14 persistent | 256 / 120 | 180,356 | 256 | 23.44 | 9.82 | 32,808 + 2,880 |
| wl18 persistent | 256 / 80 | 229,476 | 512 | 23.99 | 12.76 | 42,328 + 1,920 |
| wl23 persistent | 256 / 148 | 204,900 | 512 | 77.57 | 8.37 | 881,680 + 3,552 |

- Persistent shared accounting [ESTIMATE from the measured allocation]: operand stage bytes are `2 × (tile_M + tile_N) × tile_K`, and one store scratch face is `2 × tile_M × output_slice_N`. At start depths the narrow and wide stages cost 32,768 and 49,152 bytes per stage. Compiled bookkeeping accounts for the remainder, 132 bytes for the narrow case and 100 bytes for the wide cases. All three consume more than half of the SM shared budget at their starting values. The widest starting case leaves 2,972 bytes below the opt-in ceiling. Wide accumulator slots reserve all 512 columns even in the shallower-ring variant.
- Direct reduction scratch is 128 bytes at M=1 and 64 bytes at M=2, with live GPR maxima of 28 and 81 respectively [MEASURED, disassembly and compiled metadata from job 1795803802 cache]. Pointer live GPR peaks at the supply, MMA and epilogue sites are respectively 45, 53 and 12 on wl0 and 42, 37 and 22 on wl2 [MEASURED, topology-audit cubin liveness]. Peak across the entire pointer kernel is 53 on wl0 and 42 on wl2.
- Live-set examples: allow 32 control/descriptor words per persistent role [ESTIMATE, conservative allowance against source worker hints and the measured compiler footprint]. For readback slices of 32, 64 or 128 columns, one FP32 word per participating lane per column and one packed FP16 word per two columns give per-lane transient ceilings of 80, 128 and 224 words including control [ESTIMATE, lane layout and packed conversion footprint]. The measured physical launch has 255 allocated registers per thread [MEASURED, topology audit]. That reading is occupancy evidence. Use compiled resource caps and spill readings for acceptance.
- M1 B200-safe starting candidate domain [ESTIMATE, shared formula and audited TMEM]: depths 4–6 for the narrow persistent tile and 3–4 for the wide tile, subject to exact compiled padding and residency. A fifth wide stage alone would use 245,760 bytes, exceeding the CTA cap before scratch. Verify that a stage edit leaves the same K beat per completion signal. Above-target wait or a sustained tensor-active drop at unchanged payload is evidence against the lookahead hypothesis. The official B200 result must verify any improvement.
