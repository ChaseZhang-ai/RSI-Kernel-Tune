# rsi-fb-010 milestone

## 0. Problem statement and target

- **Operator** — Destination-passing dense FP16 GEMM over the full FlashInfer card. Worked Example maps the judged workloads to the delivered dispatch.
- **Reference and timed window** — The B200 SOL-ExecBench board supplies the device-window scoring baseline. The card's eager PyTorch definition supplies the correctness reference. Preserve the single-call boundary in `window.toml`, including allocation of the candidate destination outside the timed call.
- **Hardware** — Grade the portable SM100 export on B200. Use the locked SM103 GB300 runner for local correctness, launch and lowering evidence. Apply `prior/HARDWARE.md` on both devices, including concurrent CTA resource totals, the persistent worker cap and allocator headroom.
- **Target basis** — [MEASURED] The configured stop target is the rounded geomean of the board's `t_sol_ms` values in `eval/leaderboard/problem.json`. It is approximately 0.4202 of the measured device baseline in §2 [ESTIMATE, target divided by baseline].

target_ms: 0.0088362181
target_window: device

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the caller's FP16 destination `C[M,N]` on the common CUDA device. The FP16 inputs have logical shapes `A[M,K]` and `B[N,K]`. Preserve both inputs and the destination's logical layout, including valid strided views covered by the starting entry.
- Each output element is the FP16 result of the full contraction `C[i,j] = sum_k A[i,k] × B[j,k]`. An empty destination requires no writes.

## 2. Decision DAG + phase order

- **M0** — Tracked seed → D0.4 → M0-gate. D0.4 records the architecture of the judged delivery, with the wide-path change and all routes needed for the same entry point. The separate gate certifies the final delivery. This phase has no planned later gate.
- **Scoring anchor** — [MEASURED, `arch_baseline.json`] The board's B200 `T_b` device-window geomean is **0.021029905 ms** over the entire card, with CUPTI kernel-span basis. The record contains timing and no reference NCU counters. Architecture checks use the source-matched dual-target build, the current locked GB300 judge and the card's separate local NCU path where available. Worked Example records their provenance and the comparison limits.

## 3. Decision details

### D0.4 Fix the judged dispatch and its resource topology

- **Action** — Deliver the judged single-dispatch GEMM with an empty case, a descriptor-ineligible stride-aware GEMM, an eligible row reduction, a grouped nonpersistent wide GEMM, and a persistent GEMM for the remaining eligible shapes.
- **Purpose** — Preserve whole-card semantics and document the wide path that replaces the seed's persistent launch on the previously failing wide workload. Fix the actual data paths and overlap windows so later tuning can attribute a loss to the correct exchange or live range.
- **Trigger condition** — Bring up or audit M0 on the judged entry. Use the first matching dispatch predicate and the measured specializations in Worked Example. The wide route must cover the seed's official runtime error workload. Recheck the later trial's distinct official failures through the unchanged routes identified in Worked Example.
- **Cost** — All nonempty routes own the output through the full contraction, accumulate in FP32 and convert to FP16 at the output. The dispatch needs no cross-kernel workspace. The wide path spends shared memory and TMEM on in-CTA overlap and reuses B across nearby CTAs via grouped output order. The persistent path spends shared memory on operand stages and the output face and spends TMEM on independent output slots. Include compiled padding and role scratch in the occupancy bill. If a live-set cap is exceeded or a spill appears, shorten address and phase lifetimes, then inspect FP32-to-FP16 lifetime ends and the packed fragment's last consumer. Report any remaining excess with its slot or exchange before proposing a separately priced topology change.
- **Depends on** — Tracked seed.

**Algorithm and dispatch contract**

- Drive one candidate kernel per nonempty call [ESTIMATE, single-dispatch topology]. Route empty calls before inspecting descriptor eligibility. Route descriptor-ineligible views before contiguous specializations. Mask partial output rows and their A reads in the stride-aware and wide paths. Preserve row-tail behavior of the descriptor route. Keep widened row address arithmetic for the wide path and keep its grouped order valid for a partial final group.
- The wide grid has one CTA per output tile, grouping neighboring row tiles for reuse of the same B tile. It uses the normal logical MMA orientation. The persistent grid is `min(output_tile_count, effective_sms)` and advances tile ordinals by that worker count. Derive `effective_sms` from the runtime device count and clamp it with the positive `FK_TARGET_SMS` override when set. Its compact regimes may exchange the MMA operands as listed in Worked Example and must restore the output orientation at the epilogue.

**Consumption paths and shared access atoms**

- **MMA-to-MMA intermediate ledger** — None. The FP32 running output returns to the accumulator input of the same contraction. It never becomes an MMA multiplicand. Persistent and wide MMA keep it in TMEM until epilogue reload. The representative strided lowering keeps it in register fragments. This ruling is falsified by an MMA result feeding a distinct MMA A or B operand or by a contraction that relays its accumulator through shared memory.
- The ledger below also endorses shared inputs, epilogue and reduction transfers, and compiler metadata. The write and read families are [MEASURED, source-matched SM100 and SM103 assembly and IR, Worked Example]. Match each instruction to the allocation and consumer. An unexpected landing, extra round trip or different reader falsifies the corresponding row.

| Dispatch / allocation | Consumer and ruling | Shared write atom | Shared read atom |
|---|---|---|---|
| Persistent A ring | MMA operand, normal A or swapped B [SOURCE: smem] | `UTMALDG.2D` bulk tensor copy | Direct shared descriptor on `UTCHMMA` |
| Persistent B ring | MMA operand, normal B or swapped A [SOURCE: smem] | `UTMALDG.2D` bulk tensor copy | Direct shared descriptor on `UTCHMMA` |
| Persistent ready/free slots | Operand and accumulator handoff by slot generation [SOURCE: smem] | `SYNCS.EXCH.64` initialization, TMA completion, `UTCBAR` and `SYNCS.ARRIVE.TRANS64` variants | `SYNCS.PHASECHK.TRANS64.TRYWAIT` |
| Persistent output face | FP16 values reload from TMEM through registers, in logical output orientation, for the global store engine [SOURCE: smem] | `STS.128` normal orientation, `STS.U16` swapped orientation | `UTMASTG.2D` bulk tensor copy |
| Wide A and B rings | Normal A and B operands of the same MMA tile [SOURCE: smem] | `LDGSTS.E.BYPASS.128` into both rings, masked on A for row tails | Direct shared descriptors on `UTCHMMA` |
| Wide completion slots | MMA retirement before operand reuse and TMEM drain [SOURCE: smem] | `SYNCS.EXCH.64` initialization and `UTCBAR` completion | `SYNCS.PHASECHK.TRANS64.TRYWAIT` |
| Wide output layout scratch | FP16 layout exchange between TMEM readout and vector global stores [SOURCE: smem] | `STS.128` | `LDSM.16.M88.4`, then `STG.E.128` to global |
| Persistent and wide compiler control scratch | Bootstrap, role-dispatch or TMEM allocation metadata [SOURCE: smem] | `STS` and `STS.U8` | `LDS` and `LDS.U8` |
| Strided A exchange | Current beat's A fragment loaded into registers for warp MMA [SOURCE: smem] | `STS.U16` | `LDSM.16.MT88.4` then register-fed `HMMA` |
| Strided B ring | Current beat's B fragment loaded into registers for warp MMA [SOURCE: smem] | `LDGSTS.E.BYPASS.128` in the representative case | `LDSM.16.M88.4` then register-fed `HMMA` |
| Strided output layout scratch | FP16 exchange before the strided global write [SOURCE: smem] | `STS` | `LDS` before `STG.E.U16` |
| Row reduction partials | FP32 cross-warp reduction after the within-warp reduction [SOURCE: smem] | `STS` | `LDS` |
| Row reduction layout scratch | Final packed FP16 values passed to the output lane layout [SOURCE: smem] | `STS.64` | `LDS.U16` before the global store |

- **Handoff ruling** — Persistent [SYNC: mbarrier-pipeline] with one supply role, one MMA issue role and the epilogue. Wide, strided and row [SYNC: none] for dedicated cross-role supply. Their CTA rendezvous and wide MMA-completion barriers remain part of the observed intra-CTA schedule. Compiler-generated synchronization still applies.
- **Feed and phase rulings** — [GATHER: none] Feed addresses are affine in tile, lane and stride coordinates. [PHASE: none] No dispatch relies on phase staggering between same-role consumer warpgroups.

**Tile-relative issue order and paired live set**

- Let `q` index output tiles assigned to a CTA and `t` index its contraction beats in issue order, continuing across output tiles on the persistent route. Let `S` and `P` denote the starting operand and accumulator ring depths. Each wait applies to the indicated slot generation. Segments may intersect where the table says they can coexist. [MEASURED, compiled order and dataflow, Worked Example] The right column defines what the corresponding numeric budget covers.

| Segment | Issue order and wait target | Live payload and control |
|---|---|---|
| Persistent supply | Fill beat `t` after the MMA release for `t−S`, an earlier beat that may belong to the previous output tile. Free generations allow the first `S` fills in the prologue. Future fills are independent of MMA on the current beat once their slots are free. | A/B payload stays in shared memory. Only current descriptor, address and slot state in supply registers. |
| Persistent MMA | Acquire the accumulator slot released by drain tile `q−P`. For beat `t`, wait on that beat's fill, issued by the independent producer ahead of or during the current MMA round. Retire each operand slot after its MMA reads. Publish tile `q` after its final MMA completes. | Operand descriptors and slot control in registers. FP32 running outputs live in TMEM. Initial free generations admit the first `P` acquisitions. |
| Persistent reload, conversion and publish | Wait on the just-completed MMA tile `q`. Begin reload of `q` before waiting on the store of `q−1`, issued during the previous drain round. Convert and stage `q` only into the freed store face. Conversion and staging can interleave. Release the TMEM slot after staging and publish the shared tile to its TMA store. A different accumulator slot permits later MMA to overlap this drain. | At most the current tile's FP32 reload and packed FP16 fragments with address and handoff state. End each FP32 live range at conversion and each packed live range at shared staging. The preceding store reads its shared face. |
| Persistent final drain | Wait for the last store group issued by the final drain tile before exit. The first drain tile has no predecessor store. | Store face and exit control only. |
| Wide setup and feed | In the prologue, issue A and B for beat `t=0`, wait for that fill and issue its MMA. Issue the second beat's fill while the first MMA is in flight. In the loop, wait on feed for beat `t`, issued in the preceding beat round, then issue MMA for `t`. Wait for MMA of `t−1` from the previous round before filling beat `t+1` into that released slot. Here the lookahead is within one output tile. | One CTA-owned FP32 accumulator in TMEM, alternating shared A/B beats and their completion state. Register bill covers destination indexing, operand addresses, descriptors and phase state. It carries no staged A/B payload. |
| Wide MMA drain and reload | Wait for the last issued MMA of the current output tile and drain the copy groups. End the operand exchanges before using the output layout scratch. Reload that tile from TMEM and start packing its FP32 fragments as their reads finish. | Drain control first, then output addresses and the current tile's unconverted FP32 and packed FP16 values. End each upstream FP32 range at conversion. |
| Wide layout exchange and store | Stage packed output and read it in the global-store layout after the corresponding CTA rendezvous. Conversion, staging and reload of earlier packed subfragments can interleave. Store to global after the layout read and respect the row mask. | FP32 values from the current tile can coexist with its packed payload during the exchange. After final conversion keep only packed/layout output values and address state. No next output tile or operand feed. |
| Strided representative | Prefill the initial B slots. In beat `t`, overlap the current affine A loads with the B feed, then wait for B beat `t` issued before the consumer round, leaving the next B group pending. Consume both through register-fed MMA and refill from the tile ahead after the prior B slot read. Drain copy groups before the final output exchange and store. | FP32 running register accumulator, current A/B fragments and address/phase control during contraction. Consume the accumulator at conversion, then carry only packed output and address state. |
| Row reduction and empty | Row: affine loads, FP32 products and local accumulation, warp reduction, then cross-warp partial exchange and final output layout. Each rendezvous is for the current output tile. Empty: no issue or wait. | Row: input and partial sum fragments through reduction, then only final FP16 values and output addressing. Empty: no live payload. |

- **Falsification** — Distinguish a wait on the current consumer's prefetched beat from same-round fill followed immediately by its own wait. Check previous-generation reuse and the final drain on both ring-wrap and row-tail cases. A same-slot overwrite before its last read, a lost overlap window or a live fragment surviving its declared last consumer invalidates the corresponding contract. Treat the measured stage depths and swizzles as starting settings. Changing stage granularity independently of its consumer is outside this delivery.

### M0 Gate

- [ ] **Prerequisite** [VERIFY: correctness] — Require a passing same-export whole-machine launch smoke before filing `M0-gate`. Exercise every official workload and a representative strided view at real shape. Synchronize individual launches and identify the specialization reached. Include an empty-call check and a persistent case that wraps both rings. Record the launch-only result as `PROBE PASS max_diff=n/a`.
- [ ] **Correctness and scope** [VERIFY: correctness] — File the gate as its own row. Require the unmodified card to pass every official workload on the delivered tree and produce finite positive device timings with full workload coverage. Log the device-window geomean against §2 without an absolute M0 latency requirement.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — Use the same-export GPU launch trace and compiled topology probe when the automatic profiler is unavailable. Confirm one dispatched kernel per nonempty call [ESTIMATE, launch contract], an empty launch count of zero [ESTIMATE, empty contract], the wide one-tile-per-CTA footprint and the clamped persistent worker grid. On the judged wide and ring-wrap paths require a passing probe that checks the shared access families against the consumption ledger, actual producer/wait generations across adjacent beats, and the segment budgets in Worked Example. The probe must exercise the delivered dispatch and use compiled evidence for issue order and allocation provenance. A passing value comparison alone cannot close this line.
- [ ] **Architecture and spill conformance** [VERIFY: ncu-direct] — Confirm that the identical export compiles for SM100 and runs on SM103, with actual shared allocation, TMEM, register allocation and concurrent residency within the B200 ceilings. Verify zero local-memory spill loads and stores [ESTIMATE, anchored to the spill-free compiled topologies and current persistent NCU reading in Worked Example]. Record any discrepancy by branch and specialization.
- [ ] **Persistent handoff mechanism** [VERIFY: ncu-direct] — Use the persistent reference-dispatch reading of job 1795807352 in Worked Example for local diagnosis. On the same workload and local profile path, the tensor activity backstop is 80% of the measured topology signature [ESTIMATE, rounded headroom for the local overlap sanity check]. This catches a collapsed overlap window while allowing compiler scheduling variation. Compare `stall_barrier` with the job's measured signature as advisory attribution. The topology probe is the acceptance substitute when the runtime counter collection path is unavailable. The board record supplies no corresponding B200 counters.

| Ruling | Disposition |
|---|---|
| PASS | Record the line once with its dated or job-keyed measured evidence. |
| DEFERRED | Requires [MEASURED] reference reachability at comparable resources, [MEASURED] nonresponse to this phase's levers with attribution, and an explicit later receiving gate and lever. Correctness and structural items are binary. M0 has no receiving gate in this DAG. |
| INFEASIBLE | Apply §6 and provide the metric-by-metric counter-proof. The last gate gives a final ruling on every deferred item. |
| N/A | Remove only a demonstrated structurally inapplicable line. |

## 4. Known dead ends

- The latest official trial's runtime errors and the seed's wide failure are recorded in Worked Example. Official feedback contains no fault detail. The seed's wide-path local memcheck passed [MEASURED, job 1795806503], so that result cannot explain the official failure. Keep the original artifact and use the exact export digest and failed workload IDs when checking official coverage.

## 5. Global correctness / performance gate

- **Correctness** — Keep the official inputs, integrity checks, eager reference, and matched-element rule `abs(C − ref) ≤ max_atol + max_rtol × abs(ref)` for the required fraction. Use the tolerances in Worked Example. Include output sanity and preserve the destination-passing ABI.
- **Timing** — Record full-card device timings using the locked single-call CUPTI kernel-span protocol. Report latency and coverage for the same source hash. Use official B200 coverage and SOL for score comparisons. Local readings diagnose launch, lowering, correctness and mechanism health.
- **Attribution** — Check the failing dispatch and source digest first for a runtime error, then launch resources and tails. For low tensor activity on the persistent path, check the issue/wait pair and intervening independent work. Elevated barrier stalls suggest checking slot reuse and handoff frequency. For shared-memory traffic, high bank conflicts suggest inspecting access layout and swizzle. Elevated wavefront volume with clean conflicts suggests inspecting scalarization, repeated landing or redundant staging. Check the exchange ledger for the affected buffer before tuning.

## 6. Rules

- Choose delivery granularity within M0. Use compile and local probes for build steps and record pre-green build deliveries as NEUTRAL. File the gate independently. After green, a notes-only gate can reuse the same tree's KEEP reading. A measured delivery marked `[CLOSES: M0-gate]` can supply the reading for a separate gate row. Freeze the signature and topology at M0 closure.
- Record one reading per eligible commit and mark numbers with [MEASURED] evidence or [ESTIMATE] derivation. Identify combined decisions with `+` and state their shared tile, residency and synchronization budgets. Reverts and retry evidence apply to the composite ID. Unbundle the retry unless its original precondition has changed.
- Smoke the whole machine before the gate. Mount high-risk mechanisms individually with one smoke per mount. If the same bundle fails the whole machine twice in a row, unbundle and use a temporary conservative form for the failing mechanism as needed. Log the temporary form as `[PLACEHOLDER: D0.4 → <real form>]` and clear it with `[RESTORED: D0.4]` before gate submission.
- Use the milestone, the current checkout's `kernel.py`, the evaluation/card contracts, supplied `prior/`, allowed DSL sources and the Triton KB. The prior source's provenance is listed as license unknown, so use it for architectural evidence and work from the tracked starting tree. Oracle or equivalent source is outside the student read set. Public material may inform original explanations, with GPU certification per the KB rules. A kernel body in the milestone or copied public code in the milestone, KB or probe invalidates the delivery.
- An INFEASIBLE claim requires a metric-by-metric comparison and a reachability counter-proof under policy. Only meta's accepted INFEASIBLE diagnosis stops the loop.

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

- **Card and judge** — `N=6144`, `K=4096` and 43 official workloads [ESTIMATE, declared card configuration]. The `M` values in card order are 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15. Card settings are `max_atol=0.01`, `max_rtol=0.01`, `required_matched_ratio=0.99`, no separate max-error cap and no allowed negative infinities [ESTIMATE, declared SOL-ExecBench settings in `eval/leaderboard.py`].
- **Official coverage** — [MEASURED, `prior/B200_CAMPAIGN.json`] The public leader is 1.0 SOL. The campaign has no verified full-coverage B200 SOL. Seed 107431 timed 42/43 and reported partial SOL 0.396165, with `wl40` (`M=8192`) returning RUNTIME_ERROR on the persistent wide route. Later trial 107437 timed 39/43 and reported partial SOL 0.363493, with RUNTIME_ERROR on `wl7` (`M=200`, default persistent with a row tail), `wl23` (`M=72`, swapped persistent), `wl29` (`M=24`, swapped persistent) and `wl42` (`M=15`, swapped persistent). The official cause remains unresolved for each. There were no pending trials in that input snapshot.
- **Judged delivery** — [MEASURED, job 1795807157 and `student/status.jsonl`] Tree `40f59638a9ca50816ccc5ea324a25afbec9104c0` passed local correctness with all 43 device times under the GB300 lock. Its geomean is 0.0247 ms and its wide `wl40` time is 0.4562 ms. The board records 0.274128 ms baseline and 0.228 ms SOL for `wl40` [MEASURED, card board data]. The current tree's official B200 result is unknown. The current whole-card job covers every official branch case. The representative strided case has dual-target compile evidence and remains part of gate smoke.
- **Lowering provenance** — [MEASURED, local static compile and disassembly audit of the judged source] Triton 3.6.0, identical export source SHA-256 `9e78421b34949bf24fcdea81b4fc426b79cefdd82ff29731ae05f05ee1d9e16a`, SM100 and SM103. Actual dispatch signatures generated 11 unique builds across the 43 card workloads and the representative strided case. The audit used compiler IR for buffer provenance and adjacent-iteration order, and cubin disassembly for instruction families and register liveness. Each build had zero reported spill-local bytes and zero stack bytes. Job 1795807352 profiled the same tree's default persistent `wl0` specialization [MEASURED]: `grid_size=96`, `block_size=256`, `kernel_count=1`, `smem_dynamic=229476` bytes, `smem_static=0`, zero spill load and store sectors, `tensor_pct=24.69`, `stall_barrier=12.47`. The local tensor sanity floor is 19.75% [ESTIMATE, 0.80 × 24.69%]. The barrier reading is advisory.
- **B200 envelope** — [ESTIMATE, hardware specification in `prior/HARDWARE.md`] 148 SMs, 48 KiB default/static or 227 KiB opt-in shared per CTA, 228 KiB shared per SM, 65,536 32-bit registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, with no more than 1,024 threads per CTA. Limit TMEM to 512 columns per SM with allocation rounding and HBM to 180,000,000,000 bytes including harness and native use. Starting routes use no CTA clusters. Use `FK_TARGET_SMS=148` locally with the runtime clamp.

**Starting dispatch settings** [ESTIMATE, exact source configuration]. Use the first applicable row. SMEM is the conservative compiler/cubin footprint in bytes including the reported static allowance. TMEM is columns per CTA. The compiled columns and residency bounds are [MEASURED, dual-target resource audit] for the official cases and the representative strided input.

| Predicate and example | Route, logical tile and starting configuration | Compiled warps / SMEM / TMEM | CTA residency upper bound |
|---|---|---|---:|
| `M=0` | Empty | — | — |
| Any tensor noncontiguous or base alignment below 16 bytes. Representative `M=256`, A and C column stride 2, A offset by one FP16 element | Strided `(32,64,64)`, 4 warps, 3 compiler stages. Representative lowering has 2 shared B slots. | `4 / 21504 / 0` | 5 |
| `M=1`, `wl34` | Row reduction, 4 output columns per CTA, 8 warps | `8 / 1152 / 0` | 6 |
| `M≥4096`, `wl40` | Wide `(128,256,64)`, 4 warps, 2 stages, groups of 8 M tiles | `4 / 99344 / 256` | 2 |
| `1<M≤64` | Swapped persistent `(max(16,next_power_of_two(M)),64,256)`, `(S,P)=(3,1)` | `8 / 126044–205916 / 32–64` | 1 |
| `64<M≤128` | Swapped persistent `(128,64,128)`, `(S,P)=(4,1)` | `8 / 214108 / 128` | 1 |
| `128<M≤192` | Normal persistent `(64,128,128)`, `(S,P)=(4,2)` | `8 / 214116 / 256` | 1 |
| `2048<M≤2560`, `wl39` and `wl41` | Normal persistent `(128,256,64)`, `(S,P)=(3,2)` | `8 / 214116 / 512` | 1 |
| Other eligible sizes, including `wl0` and `wl37` | Normal persistent `(128,128,128)`, `(S,P)=(3,2)` | `8 / 230500 / 256` | 1 |

- **Grid and payload checks** — [MEASURED, compiled dispatch capture] `wl40` launches 1,536 CTAs, `wl34` launches 1,536 CTAs, `wl0` launches 96 CTAs, and the strided example launches `(8,96)`. With the local cap, `wl37` has 384 output tiles and 148 persistent CTAs [ESTIMATE, tile count and dispatch formula], so some CTAs execute a third output tile and wrap both rings. The starting persistent role widths are 4 epilogue warps plus 1 supply and 1 MMA warp [ESTIMATE, source], with 8 warps total in the compiled CTA due to compiler role padding [MEASURED, resource audit]. Two wide CTAs charge at most 198,688 shared bytes and 512 TMEM columns per SM, with 65,536 register words after allocation rounding [ESTIMATE, compiled footprint and B200 granularity]. If the compiled resources grow, recompute residency before launch.
- **Wait transcription** — [MEASURED, dual-target IR and disassembly] The wide prologue readies the first beat before MMA and issues one future beat before entering the steady schedule. The wide copy group wait is `DEPBAR.LE SB0, 0x0` for the current prefetched A/B pair. The strided steady B wait is `DEPBAR.LE SB0, 0x1`, with two B beats admitted in the prologue and an all-groups drain on exit. These assembly values record the observed starting lowering.

**Segment budgets** — Count per-thread 32-bit vector-register words. TMEM and the separate uniform and predicate files are outside this count. Static peaks are [MEASURED, judged SM100/SM103 cubins], while caps are [ESTIMATE, rounded above those peaks or conservatively bounded by the inclusive count]. Inclusive means any FP32 accumulator fragment in registers counts toward the peak. For the wide reload and exchange, the non-accumulator count excludes the still-live FP32 words defined by the TMEM reloads. The caps describe live values. Check allocated registers separately against the B200 ceilings.

| Route and measured segment | Observed peak | Starting cap |
|---|---:|---:|
| Persistent supply and MMA, control only | No register payload in either role | 8 supply, 12 MMA |
| Persistent reload and convert, non-accumulator / inclusive | 76 / 208 | 96 / 224 |
| Persistent staging through TMA issue, non-accumulator, overlapping conversion included | 76 | 96 |
| Persistent after last conversion through TMA issue, non-accumulator | 38 | 48 |
| Persistent final store wait, exit control only | No register payload | 4 |
| Wide setup / operand feed and MMA / final feed and MMA drain, non-accumulator | 128 / 107 / 41 | 136 / 112 / 48 |
| Wide TMEM reload to first shared store, non-accumulator / inclusive | 117 / 244 | 128 / 248 |
| Wide first shared store through last FP32 conversion, non-accumulator / inclusive | 186 / 241 | 196 / 248 |
| Wide after FP32 conversion through last shared staging, packed and address state | 192 | 200 |
| Wide remaining layout reads and global stores / cleanup, packed and address state | 171 / 129 | 180 / 136 |
| Strided prefill / contraction / drain / output exchange, inclusive | 78 / 94 / 81 / 40 | 80 / 96 / 88 / 48 |
| Row input/product / reduction / output layout, inclusive | 31 / 13 / 8 | 36 / 16 / 12 |
