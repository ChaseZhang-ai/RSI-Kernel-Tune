# rsi-fb-007 milestone

## 0. Problem statement and target

- The SOL-ExecBench card covers FP16 GEMM from the attention output projection. The frozen workload table is in `eval/leaderboard/problem.json` and summarized in the Worked Example.
- The definition's eager matrix product supplies the correctness reference. Use `gpu_entry.sh`, `eval/bench.py` and `eval/ncu_run.py` for the card's evaluation and scoped profiling.
- [MEASURED, official B200 board archive] The device-window `T_b` geometric mean is 0.016594995338012168 ms, recorded in `arch_baseline.json` on the `cupti_kernel_span` basis. The configured target is the rounded geometric mean of the card's official `T_SOL` readings in that same window.
- Target NVIDIA B200 SM100/SM100a. [ESTIMATE, repository B200 profile and roofline peak table] Use 2.5 PFLOP/s dense FP16 tensor throughput and 8.0 TB/s HBM bandwidth as modeled ceilings. Use locked GB300 SM103 jobs for launch, correctness and mechanism evidence. Official B200 results determine SOL progress. See §5 for the target resource limits.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

- The destination-passing interface is `run(A, B, C)`. The caller supplies FP16 `A[M,K]`, `B[N,K]` and destination `C[M,N]`. Each logical element of the destination must receive the result in the caller's layout.
- The mathematical result is `C[m,n] = sum_k A[m,k] × B[n,k]`, represented in the destination's FP16 dtype and judged by the frozen card.

## 2. Decision DAG + phase order

- **M0** establishes the launch, data-flow and shared-resource topology through `D0.1 → D0.2 → M0-gate`. D0.2 is the terminal certification step on the delivered D0.1 tree.
- The exact run seed in `prior/submission.py` is the architectural reference for the persistent dispatch. The preflight profile and archived binary audit in the Worked Example supply its launch signature, access atoms and segment live sets. The delivered D0.1 binary and scoped profiling supply the reference signature for its additional direct dispatch. The official B200 board archive supplies the scoring and timing anchor.
- **M1** follows `M0-gate` and tests eligibility for the existing stride-aware direct route. Prioritize the dedicated direct case in `D1.1`, then test the single-tile and multi-tile partial-row predicates independently in `D1.2` and `D1.3` before `M1-gate`. Each candidate changes one dispatch rule relative to the closed M0 control and has its own native decision commit. Continue with the next candidate while official evaluations are pending.

## 3. Decision details

### D0.1 Establish the seed topology contract

- **Action** — Certify the seed-derived single-launch dispatch, CTA-local FP32 reduction, and persistent operand-to-MMA-to-output resource topology on the delivered tree.
- **Purpose** — Establish tile ownership, supply and writeback handoffs, and the resource bill before freezing the first runnable architecture.
- **Trigger condition** — M0 needs a topology record. Start with the exact shipped seed for reference attribution and verify the landed tree's dispatch, beginning with the earlier B200 failures and controls in the Worked Example. Keep source hashes and runner evidence attached to their respective trees.
- **Cost** — A scoped launch and resource audit followed by whole-card smoke and correctness. The persistent route pays for operand stages and their barriers in shared memory, accumulator slots in TMEM, and shared writeback scratch on the segmented path. Charge compiler overhead and all simultaneously resident CTAs to the §5 envelope.
- **Depends on** — None.
- **Build self-check** — [VERIFY: correctness] Capture the native launch and synchronized completion at each real workload shape. On the priority cases check the final row tile for complete, in-bounds destination writes. [VERIFY: ncu-direct] Compare the scoped launch and resource signature to the Worked Example. Use binary access-atom and liveness evidence in the report.
- **Algorithm and ownership** — One native launch owns the destination on each positive-size call. Check layout and alignment before the dense dispatch. The strided route indexes the caller's actual strides. The single-row route uses a local FP32 reduction. The thin route assigns a CTA its output tile and reduces interleaved FP32 K partials inside that CTA before the masked FP16 store. The persistent route assigns disjoint output tiles to capped resident workers, keeps each FP32 accumulator slot in TMEM, and streams both operands in matching K stages. The weight-first route maps the accumulator back to the logical destination for masked direct stores. The unswapped large route uses segmented stores. The public interface and logical output orientation are common to all paths.
- **Rulings** — [SYNC: mbarrier-pipeline] for persistent operand and accumulator handoffs. [SYNC: none] for cross-role supply on the direct nonpersistent paths. [GATHER: none] because operand addressing is affine. [PHASE: none] because the persistent CTA has one MMA consumer role.
- **Intermediate consumption ledger** — MMA-result-to-MMA-operand reuse and cross-kernel intermediates are both absent. The following persistent shared-memory paths endorse each buffer by its consumer. Atoms are report evidence from the binary audit in the Worked Example.

| Shared resource | Producer and write atom | Consumer and read atom | Lifetime |
|---|---|---|---|
| A and B operand rings, one face for each operand | Supply role, bulk two-dimensional TMA fill | MMA role, shared descriptor operand [SOURCE: smem] | One matched K-stage generation per face, through retirement of its MMA beats |
| Segmented output scratch | Epilogue, vector shared-memory FP16 store | Store engine, bulk two-dimensional TMA read [SOURCE: smem] | Prior source read completes before the next segment overwrites the scratch |
| Operand ready and free barriers | Supply transaction arrival and TMA completion publish ready. MMA retirement publishes free. | MMA waits on ready. Supply waits on free. Both consume the matching shared barrier phase [SOURCE: smem] | One phase pair per operand-stage generation |
| Accumulator ready and free barriers | End-of-tile MMA completion publishes ready. Epilogue arrival after final TMEM read publishes free. | Epilogue waits on ready. MMA waits on free. Both consume the matching shared barrier phase [SOURCE: smem] | One phase pair per accumulator-slot generation |
| Compiler control scratch | Scalar shared stores of role state and the TMEM allocation handle | Scalar shared loads for role dispatch and allocation control [SOURCE: smem] | Setup, role dispatch and teardown |

**Wait targets and live ranges** [MEASURED, shared persistent-device binary audit in the Worked Example]. The budget column names which compiled cap to use. Each payload fragment's FP32 live range ends at conversion.

| Segment | Wait target and overlap window | Coexisting fragments and budget column |
|---|---|---|
| Supply | Initial free stages allow the producer to fill one ring ahead, with the head stage sufficient to start MMA. Each reused stage waits for the retiring beat one ring turn earlier, possibly from the preceding tile. Future fills can overlap the current MMA. | Tensor-map and shared addresses, coordinates, transaction and phase state. Use Supply. Payload stays in the shared rings. |
| MMA | At tile entry, the slot-free wait targets the prior occupant one slot-ring turn earlier. Initial slots start free. Each K-stage wait targets its own tile and slice. Release that operand generation on retirement and publish the accumulator on the final beat. Issue on the next ready stage while the preceding beat is in flight. | Operand and instruction descriptors, loop and phase state, TMEM handle. Use MMA. Accumulation stays in TMEM. |
| Writer entry | Wait for the matching slot publication of the current output tile. With multiple slots, MMA can start another tile while the writer consumes the current slot. | Slot address, coordinates, predicates and destination setup. Use Writer entry. |
| Direct writeback | The current tile's TMEM read completes before slot release. The next tile on that slot can begin while the epilogue issues the current tile's direct stores. | FP32 readback and progressively packed FP16 output for the tile, lane mapping, predicates and addresses. Use Writeback. |
| Segmented writeback | The current segment's TMEM read and conversion can advance before the scratch-reuse wait. That wait protects the previous segment's TMA source read, including the prior tile's final segment across a tile boundary. The first segment has an empty prior-store window. The last TMEM read releases the tile's slot. At exit, drain the final store. | At most one segment's register payload, address and phase state, plus the previous staged payload in shared memory. Use Writeback and Drain. |

- **Falsification** — A wrong generation, a missing claimed overlap window, a missing tail write, or a live set above its cap keeps the affected gate item open. For pressure, first end stale conversion temporaries at their last use, then shorten address and predicate lifetimes. Persistent spill or over-budget liveness after those steps goes to meta with the segment and compiled evidence. Any proposed structural change is an [ESTIMATE] candidate pending a priced reopen.
- **Lever starting values** — Use the seed stage counts and layout settings in the Worked Example. The M0 contract owns the exchange paths and ready/free relations. Later stage or layout tuning must be delivered through a planned decision that preserves that topology and accounts for the common supply and consumption granularity.

### D0.2 Certify the delivered D0.1 resource topology

- **Action** — Record and verify the launch, allocation and handoff contract per dispatch on the landed D0.1 tree. Carry forward the shared-resource ledger and live sets for the unchanged persistent paths and add the dedicated full-K direct route below.
- **Purpose** — Establish structural conformance independently of the board baseline's timings and the local output comparison. In particular, distinguish a CTA-owned, register-accumulated output tile from the seed's persistent TMEM-backed tile at the priority replay.
- **Trigger condition** — D0.1 has a runnable tree and M0 lacks measured topology certification for this run. Scope the card's profiler separately to the priority direct case, the swapped persistent control and the segmented persistent control in the Worked Example.
- **Cost** — Scoped profiler replays, compiled allocation and binary evidence, and the frozen card's correctness verdict on one tree. Charge both local operand buffers through their final consumers, include all concurrent CTA allocations against §5 and check SM100 compiled metadata. If the evidence falsifies a topology predicate after replay, report that predicate and the first failing specialization. Any change to D0.1's topology is an [ESTIMATE] candidate for a separately priced reopen.
- **Depends on** — ⇐ D0.1
- **Direct-route consumption ledger** [MEASURED, compiled direct binary in Worked Example]. The CTA owns its output tile through the complete K reduction. The two operand streams each have a CTA-private shared buffer. The FP32 accumulator stays in registers across K slices and its lifetime ends at conversion for the direct destination store. The compiled footprint has no TMEM allocation or inter-CTA workspace.

| Shared resource | Producer and write atom | Consumer and read atom | Lifetime |
|---|---|---|---|
| Direct route A stage buffer | CTA threads issue vector async global-to-shared copies | The same CTA uses matrix loads into MMA fragments [SOURCE: smem] | Each stage from async fill through its last matrix load |
| Direct route B stage buffer | CTA threads issue vector async global-to-shared copies | The same CTA uses matrix loads into MMA fragments [SOURCE: smem] | Each stage from async fill through its last matrix load |

- **Direct-route order and live set** [MEASURED, compiled direct binary in Worked Example]. The prologue fills operand stages. The CTA waits for the current A and B copy groups before matrix loads, with the future slice allowed to remain in flight during current-slice MMA. The live set pairs copy addresses and phase state with the current operand fragments and the FP32 accumulator in the K loop. Drain outstanding copies before deallocating the stage buffers. During writeback only the final accumulator fragments, progressively packed values and destination state coexist. Conversion ends the FP32 fragment's live range. Use the segment bounds in the Worked Example for the audit. A mismatched buffer, access atom or accumulator space, a wrong wait target, or spilling falsifies the affected item.

### M0-gate

- [ ] **Whole-machine smoke certificate** — Before the gate row, cite a locked-runner `PROBE PASS` on the gate tree with synchronized launches covering every official workload and dispatch. The existing full-card eval supports launch coverage. The scoped memcheck covers its named case.
- [ ] **Correctness** [VERIFY: correctness] — All official workloads pass the frozen judge and integrity checks on that tree. Check complete, finite destination writes on the priority cases and controls, including the last partial tile.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the scoped `kernel_count`, `grid_size_dims`, `block_size`, `smem_static` and `smem_dynamic` in the Worked Example at the starting configuration. Require zero local load/store spill sectors on all scoped launches. Check effective grids and compiled allocations for each specialization against §5. For the segmented control, require synchronized completion after slot rollover and record the final store drain in the wait-target report. Include the compiled allocation and static access transcription in the evidence report.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the locked GB300 persistent control, require the Worked Example's `tensor_pct` floor and `stall_barrier` band for feed and handoff attribution. A miss calls for checking the stage and slot wait targets and their overlap before closure. On the priority direct case require the measured direct launch and shared-memory footprint in the Worked Example. Those predicates distinguish the direct route from the larger persistent footprint even when both return correct output.
- [ ] **Gate row** — Submit `M0-gate` separately on the certified tree. Record the whole-card device-window reading and its ratio to the board `T_b` in §0. M0 closes on correctness, the topology predicates and mechanism evidence. Use a full-coverage official B200 result to judge progress toward `target_ms`.

| Ruling | Record |
|---|---|
| PASS | One line with the achieved reading and its [MEASURED, job …] provenance. |
| DEFERRED | For an eligible metric, cite measured reference reachability in the same envelope and measured local nonresponse with mechanism attribution. Name the planned receiving gate and the change that will falsify the predicate. Close or rule INFEASIBLE at the last structural gate. Resolve M0's applicable topology lines here. |
| INFEASIBLE | Give the §6 metric-by-metric comparison and reachability counter-proof to meta for the final ruling. |
| N/A | Remove the line when runtime evidence establishes structural inapplicability. |

### D1.1 Test the existing stride-aware configuration on the dedicated direct case

- **Action** — Route the dense inputs eligible for the dedicated direct specialization through the existing stride-aware full-K configuration in the Worked Example.
- **Purpose** — Test a distinct launch and tile configuration on the priority coverage gap in the strongest incomplete official seed.
- **Trigger condition** — M0 is closed and the priority workload in the Worked Example still has a coverage gap in the official seed. Compare against the landed dedicated configuration already in official evaluation.
- **Cost** — [ESTIMATE] Changing the tile trades output CTA count against operand reuse and per-CTA register and shared-memory pressure. Budget the direct configuration as in the Worked Example and check the compiled allocation against §5.
- **Depends on** — ⇐ D0.2

### D1.2 Test eligibility for a partial single persistent row tile

- **Action** — Test the same stride-aware configuration for dense inputs in the seed's small swapped persistent route whose only persistent row tile is partial.
- **Purpose** — Determine whether the existing direct row masking gives the partial first-tile geometry complete official coverage.
- **Trigger condition** — M0 is closed and an official failure maps to a row count smaller than the selected persistent row tile in this route, as in the Worked Example.
- **Cost** — [ESTIMATE] Eligible cases exchange persistent operand reuse for direct CTAs with masked tail loads and stores. Record all workloads selected by the predicate and account for compiled residency under §5.
- **Depends on** — ⇐ D0.2

### D1.3 Test eligibility for a partial final persistent row tile

- **Action** — Test the same stride-aware configuration for dense inputs in the seed's small swapped persistent route that span multiple persistent row tiles and leave a partial final tile.
- **Purpose** — Determine whether direct CTA ownership covers the later row tile and its tail on the official grader.
- **Trigger condition** — M0 is closed and an official failure maps to a row count larger than the selected persistent row tile with a nonzero row remainder, as in the Worked Example.
- **Cost** — [ESTIMATE] More row tiles increase the direct grid and may repeat weight reads across CTAs. Record all workloads selected by the predicate and account for compiled residency under §5.
- **Depends on** — ⇐ D0.2

**M1 candidate self-checks** — Compile the exact exported dense specialization for SM100 and check the compiled allocation and residency against §5. On locked GB300, replay the affected UUID with the card's FP16 shapes, strides, alignment and pointer rotation. Synchronize the launches and check complete, finite, in-bounds destination writes with the frozen judge, including the last partial direct tile. Run synchronized whole-card correctness and integrity on each candidate before official submission. Keep the compiled footprint, workload membership, source hash and runner verdict with that candidate.

### M1-gate

- [ ] **Correctness** [VERIFY: correctness] — Cite the synchronized whole-card GB300 PASS and SM100 compile and resource evidence for the accepted source.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the candidate's priority replay, confirm `kernel_count` and `grid_size_dims` match the direct launch in the Worked Example. Check that the complete destination write passes the scoped replay. Identify the first dispatch, launch or write mismatch if the replay fails.
- [ ] **Official B200 coverage** [VERIFY: correctness] — Require every card workload to pass and time on the same submitted source. A missed workload rejects that candidate for coverage acceptance. Record its UUID, status and grader detail.
- [ ] **Gate row** — Submit `M1-gate` separately. Record the full official SOL, the device-window geomean and its ratio to the board `T_b` in §0. Compare the score with the official leader and the best full result if available. Use official full-coverage SOL to rank passing candidates and retain the fastest verified full artifact. Pending official results leave coverage open while the other candidates proceed.

Apply the four-state ruling above. Give a final ruling on any deferred metric here. Coverage and mechanism conformance are required for PASS.

## 4. Known dead ends

- The official failure observations in the Worked Example are source-specific triage evidence. Their empty runtime details leave the device cause open.

## 5. Global correctness / performance gate

- Preserve the card inputs, destination contract, tolerance and integrity checks and full workload coverage. The official window is the full-group geometric mean of per-call device spans. Compare official B200 scores on full coverage. Use local GB300 evidence for mechanism and correctness.
- [ESTIMATE, resource bounds from `prior/HARDWARE.md`] B200 allows 48 KiB default/static and up to 227 KiB opt-in shared memory per CTA, 228 KiB per SM, 255 registers per thread, and 65,536 registers per SM. Apply the strictest resident limit across allocations and the ceilings of 1,024 threads per CTA, 2,048 threads, 64 warps and 32 CTAs per SM. The portable cluster ceiling is 8 CTAs, with explicit SM100 support and opt-in required to consider up to 16. Count rounded TMEM allocations against 512 columns per SM, and all native, allocator and harness memory against 180,000,000,000 HBM bytes with runtime headroom.
- [ESTIMATE, B200 scheduling bound from `prior/HARDWARE.md`] Cap persistent workers by available output tiles and the queried SM count. When `FK_TARGET_SMS` is set, clamp it to the queried count. Apply that effective scheduling limit to any split counts and per-SM workspaces. The local B200 proxy cap is 148 SMs. Verify the selected local bounds and cross-check the exported SM100 path.

## 6. Rules

- Substeps have compile and probe self-checks. Close with a separate gate row. Record one measurement per evaluated commit with its source, and record unevaluated build commits as NEUTRAL. Revert clear regressions outside declared companion groups and treat differences within the template's noise band as parity. A bundled commit joins decision IDs with `+`, lists shared budgets and knobs, and receives one verdict. Attribute a revert to the full bundle, then unbundle to attribute an individual mechanism.
- Smoke each newly mounted high-risk mechanism separately. If the same multi-decision bundle FAILs twice in a row, unbundle before retrying. Any temporary conservative form is conditional on that trigger and uses the placeholder and restoration markers defined in `agent/student.md`. Clear placeholders before gate closure.
- Tag observations with [MEASURED] and provenance. Tag derived bounds and proposed settings with [ESTIMATE] and their basis. Freeze the signature and resource topology upon M0 closure.
- Read the workspace seed, frozen card, declared `prior/` inputs, Triton KB and permitted public technical material. Keep sealed references and teacher-only source trees out of student work. Reuse prior code only with a permitting license. Describe public mechanisms in original words, certify them on the GPU under the KB rules, and reject copying online kernel code into milestones, KB entries or probes. Apply the card's source and integrity guards.
- For INFEASIBLE, give a measured metric-by-metric reference comparison and a reachability counter-proof. Stop through meta diagnosis `cause_class: INFEASIBLE` only when reachability is BLOCKED and the policy's optimistic floor exceeds `target_ms × 1.20`.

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

- [MEASURED, frozen card] The 43 official workloads use `N = K = 4096`. Their `M` values in card order are listed below. The judge uses `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99`.

| Workloads | M in card order |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl29 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24 |
| wl30–wl42 | 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

**Dispatch and resource bill** [ESTIMATE, from the shipped seed and the landed D0.1 source]. The dense routes require contiguous tensors and 16-byte pointer alignment. Persistent block size is taken from compiled metadata, including specialization overhead. The worker grid is the lesser of the output tile count and the effective SM count.

| Regime | Output/reduction tile and starting supply depth | Accumulator and output |
|---|---|---|
| Strided or unaligned | 32 × 64 × 64, 4 warps, 3 stages | CTA-local FP32, masked strided store |
| M = 1 | 4 output columns per CTA, 4 warps | FP32 local reduction |
| 2 ≤ M ≤ 16, aligned dense | 16 × 16 × 128, 4 local K parts, 4 warps, 3 stages | Local FP32 K partials and masked direct store |
| M = 32, dedicated direct route | 32 × 16 × 128, 4 warps, 3 requested stages. This route takes precedence over the default strided route. | One full-K FP32 register accumulator per CTA tile and masked direct store |
| 16 < M ≤ 128, aligned dense, excluding M = 32 on landed D0.1 | Row tile `min(64, next_pow2(M))`, 64 columns, K stage 256, 3 stages. The shipped seed also uses this route at M = 32. | 1 FP32 TMEM slot, swapped direct store |
| 128 < M ≤ 256 | 64 × 128 × 128, 4 stages | 1 FP32 TMEM slot, swapped direct store |
| M > 256 | 128 × 256 × 64, 4 stages, row grouping 4 above M = 1024 and 1 otherwise | 2 FP32 TMEM slots, 32-column segmented output |

- [ESTIMATE, source arithmetic] The persistent epilogue has 4 base warps and requests one supply warp and one MMA warp. Seed operand stages use the default MMA shared layout. Ring payload is `stages × (tile_M + tile_N) × tile_K × 2` bytes. The segmented scratch adds 8,192 bytes. Charge compiler overhead from metadata plus the rounded allocation for each concurrently live TMEM slot. At the representative footprint below, shared memory alone limits residency to one CTA per B200 SM.
- [MEASURED, inherited SM100a/SM103a binary audit, archived run `261127-181539-e04b`, D0.4 Worked Example] The audited source and this run's seed have the same persistent device functions. The current seed adds a host worker cap, which the archived audit applied at 148. The recorded exchange families are TMA fill, descriptor-fed MMA, vector shared store and TMA drain. A K stage with depth 256, 128 or 64 has respectively 4, 2 or 1 load atoms per operand and 16, 8 or 4 MMA atoms before release. The depth pairing is per shared stage.
- [MEASURED, same audit] Use these observed segment peaks as the starting topology caps. Each pair is non-accumulator 32-bit GPR words per lane / uniform words per warp. The separate writeback figure includes FP32 TMEM readback.

| Persistent specialization | Supply | MMA | Writer entry | Writeback | Drain | Peak FP32 / total writeback GPR words per lane |
|---|---:|---:|---:|---:|---:|---:|
| Swapped, row tile 32, K stage 256 | 5 / 43 | 8 / 55 | 39 / 13 | 48 / 13 | — | 16 / 55 |
| Swapped, row tile 64, K stage 256 | 5 / 43 | 7 / 53 | 72 / 10 | 86 / 10 | — | 32 / 103 |
| Swapped, K stage 128 | 4 / 30 | 5 / 53 | 5 / 30 | 40 / 30 | — | 64 / 80 |
| Unswapped, segmented | 13 / 21 | 4 / 41 | 19 / 14 | 29 / 19 | 9 / 10 | 32 / 47 |

**Run-specific D0.2 evidence**

- [MEASURED, current run job 1795817255] The exact seed `prior/submission.py`, SHA-256 `da0ac8c54d05b693fe86d37cf2f4ef2e09d1e08b76aadc5b81f5c4589fce8eda`, ran the representative `wl0` on locked GB300 with the persistent footprint below. Across eight launches the minimum `tensor_pct` was 21.58% and median `stall_barrier` was 7.64 stalled warps per issued instruction. The seed and landed tree's persistent device functions match the archived audit's at the source level.
- [MEASURED, job 1795818816 and scoped NCU replays `/tmp/rsi-current-m0-audit.q3McX7/{wl28,wl40}.log`] The landed tree is `49c6f1cb7573d6b08380833f7f45e55f480d37bc`, source SHA-256 `e0548402e09bf1a8e8cee4940a0c4db86239ce6962918adb061583e495803312`. Each scope had eight calls on locked GB300 with one native launch per call. All listed scopes had zero static shared bytes and zero local load and store sectors. Reproduce a scope using the card's NCU entry with `FK_LB_WORKLOAD_SCOPE` set to its workload and `FK_TARGET_SMS=148`.

| Workload and route | Grid | Threads per CTA | Dynamic shared bytes per CTA |
|---|---:|---:|---:|
| wl0, swapped persistent, seed and landed | 128 × 1 × 1 | 256 | 196,844 |
| wl28, dedicated direct, landed | 1 × 256 × 1 | 128 | 24,576 |
| wl40, segmented persistent, landed | 148 × 1 × 1 | 256 | 204,900 |

- [MEASURED, direct compile and scoped GB300 `wl28` profile] The lowered direct route has two physical stages per operand. A occupies 16,384 bytes and B occupies 8,192 bytes. The copies lower to `LDGSTS`, the shared reads to `LDSM` and the dense FP16-to-FP32 MMA to `HMMA`. The SM103 binary uses 40 registers per thread and zero TMEM. The D0.1 ledger reports the same dynamic shared memory, register count and zero TMEM on its SM100 cross-compile. Treat register allocations and static instruction details as report evidence.
- [MEASURED, `nvdisasm -plr` of the scoped SM103 direct binary] Peak live GPR words per lane / uniform words per warp were 38 / 16 through prologue and first copy wait, 36 / 14 through the MMA/refill loop, and 12 / 9 through drain and writeback. [ESTIMATE, conservative bounds from these readings] Use each total as an upper bound on its segment's non-accumulator live set. The totals include the accumulator wherever live.
- [ESTIMATE, local wl0 bounds from seed job 1795817255] Require `tensor_pct ≥ 19.4%` (90% of the seed minimum, rounded down) and `stall_barrier ≤ 9.55` (1.25 times the seed median). These admit modest launch-to-launch variation while detecting lost overlap or excessive waits. [MEASURED, job 1795818816] The landed `wl0` minimum and median for the respective metrics were 19.71% and 7.60.
- [MEASURED, jobs 1795817394 and 1795818414] The seed passed scoped `wl28` memcheck. The landed tree passed all 43 local workloads at 0.0189 ms device geomean. Use `wl40` for segmented slot reuse and `wl0` for the persistent direct-store control. Local correctness and timings are diagnostic evidence.
- [MEASURED, official B200 campaign archive and frozen card] The public leader is 1.0 SOL. The strongest recorded seed trial, 107418, timed 42/43 with partial SOL 0.410859 and returned `RUNTIME_ERROR` on `wl28` (UUID `5230e6ed-48b8-4765-bc9f-a7cdaabed615`). Trial 107609 also failed `wl28`, `wl36` and `wl38`. Replay `wl28` first. Submission 107714 covers the exact landed source and is pending in the feedback snapshot. The recorded campaign has no full official B200 score.

**M1 coverage replays**

- [ESTIMATE, existing default configuration in the landed source] Use the stride-aware `32 × 64 × 64` tile, 4 warps and 3 requested stages. One CTA owns an output tile over full K with FP32 accumulation and a masked FP16 store. The candidate uses no TMEM or inter-CTA workspace. The operand payload at the requested depth is `3 × (32 + 64) × 64 × 2 = 36,864` bytes per CTA before compiler overhead. Use compiled metadata and the target's allocation granularity to bound residency under §5.
- [MEASURED, frozen card and official B200 campaign archive] All three replays use dense FP16 tensors with element strides `(4096, 1)` for A, B and C. Preserve the card's rotating buffers and the seed's 16-byte dense alignment check. Official acceptance requires 43/43 workloads on the candidate's exact source.

| Decision | Priority replay [MEASURED, frozen card] | Seed row geometry [ESTIMATE, seed dispatch rule] | Expected direct grid [ESTIMATE, tile arithmetic, one launch per call] |
|---|---|---|---|
| D1.1 | wl28, M = 32, `5230e6ed-48b8-4765-bc9f-a7cdaabed615` | One full 32-row tile | `1 × 64 × 1` |
| D1.2 | wl36, M = 35, `4c6bdefd-dd94-48b6-be3e-7eb25658eefd` | First 64-row tile is partial | `2 × 64 × 1` |
| D1.3 | wl38, M = 70, `897b6544-56c2-4d96-98fd-453ae3418e4b` | Second 64-row tile is partial | `3 × 64 × 1` |
