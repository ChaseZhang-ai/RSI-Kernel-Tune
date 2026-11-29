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

- **M0** establishes the launch, data-flow and shared-resource topology through `D0.1 → M0-gate`. Certify the delivered tree against the contract at the closing gate.
- The exact run seed in `prior/submission.py` is the architecture reference for D0.1. The preflight profile in the Worked Example measures its representative persistent dispatch. The archived binary audit cited there supplies access atoms and per-segment live sets for the persistent device functions shared with this seed. The board archive supplies the scoring and timing anchor.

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

### M0-gate

- [ ] **Whole-machine smoke certificate** — Before the gate row, cite a locked-runner `PROBE PASS` on the gate tree with synchronized launches covering every official workload and dispatch. The existing full-card eval supports launch coverage. The scoped memcheck covers its named case.
- [ ] **Correctness** [VERIFY: correctness] — All official workloads pass the frozen judge and integrity checks on that tree. Check complete, finite destination writes on the priority cases and controls, including the last partial tile.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — Match the representative launch footprint and spill checks in the Worked Example. Verify resource metadata and effective grids for each specialization against §5. For the scoped segmented control, verify slot rollover and the final store drain through the synchronized replay and the wait-target report.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the locked GB300 representative, require the Worked Example's `tensor_pct` floor for the persistent feed and check `stall_barrier` against its seed band for handoff attribution. A floor miss catches material lost overlap. A barrier-band miss calls for checking the stage and slot wait targets and the intervening issue window before closure. Use a scoped profile for these lines and the complete card for the gate's correctness and timing.
- [ ] **Gate row** — Submit `M0-gate` separately on the certified tree. Record the full-card device-window reading and its ratio to the board `T_b` as context. M0 closes on correctness, the topology predicates and mechanism evidence.

| Ruling | Record |
|---|---|
| PASS | One line with the achieved reading and its [MEASURED, job …] provenance. |
| DEFERRED | For an eligible metric, cite measured reference reachability in the same envelope and measured local nonresponse with mechanism attribution. Name the planned receiving gate and the change that will falsify the predicate. Close or rule INFEASIBLE at the last structural gate. M0 is the only gate in this DAG, so resolve its applicable lines here. |
| INFEASIBLE | Give the §6 metric-by-metric comparison and reachability counter-proof to meta for the final ruling. |
| N/A | Remove the line when runtime evidence establishes structural inapplicability. |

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
| 2 ≤ M ≤ 32 on landed D0.1 | Row tile 16 or 32, 16 columns, K slice 128, 4 parts, 4 warps, 3 stages. The shipped seed switches to persistent above M = 16. | Local FP32 K partials and masked direct store |
| 32 < M ≤ 128 | Row tile `min(64, next_pow2(M))`, 64 columns, K stage 256, 3 stages | 1 FP32 TMEM slot, swapped direct store |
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

- [MEASURED, job 1795810162] The current run's shipped seed at `wl0` on locked GB300 had one native kernel per call, grid 128, block 256, static shared memory 0 bytes, dynamic shared memory 196,844 bytes and zero local load/store sectors. Across its eight launches the minimum `tensor_pct` was 21.75% and median `stall_barrier` was 7.60 stalled warps per issued instruction.
- [ESTIMATE, wl0 gate bounds derived from job 1795810162] At the seed starting configuration expect the same single kernel, grid, block and shared-memory footprint and zero spill sectors. Require `tensor_pct ≥ 19.5%` (90% of the seed minimum, rounded down) and use `stall_barrier ≤ 9.50` for the scoped handoff check (1.25 times the seed median). These lines catch an extra launch, displaced work, spilling or material loss of overlap at the representative. The overlap floor admits the measured launch-to-launch variation.
- [MEASURED, jobs 1795810267, 1795810980 and 1795813726] The seed's scoped M = 32 memcheck completed with zero errors. The landed D0.1 tree `7b801f93d94c781fa292e986a78f135041877266` passed 43/43 card workloads locally at 0.0188 ms device geomean. Its representative profile matches the launch footprint and meets the scoped mechanism bounds. Use `wl40` (M = 8192) to exercise segmented slot reuse and `wl0` for the direct control.
- [MEASURED, official B200 campaign archive] The public leader is 1.0 SOL. The seed submission 107418 timed 42/43 with reported partial SOL 0.410859 and failed `wl28`. The latest source, 107485, timed 37/43 with reported partial SOL 0.367896. It returned `RUNTIME_ERROR` on `wl1` (248), `wl2` (240), `wl19` (104), `wl28` (32), `wl38` (70) and `wl41` (2379). Replay those workload IDs first for launch and tail attribution, with `wl0`, `wl24` (64), `wl30` (16) and `wl40` as controls. A B200 verdict on the exact landed source is required to resolve official coverage.
