# rsi-fb-009 milestone

## 0. Problem statement and target

target_ms: 0.0086476865
target_window: device

- Operator family is destination-passing FP16 GEMM with a transposed weight operand. The frozen workload group is in Worked Example.
- The timing reference is the official B200 SOL-ExecBench `T_b` geomean, `0.020025820182257865 ms` [MEASURED, `arch_baseline.json`]. The device-time target is the rounded geomean of the same group's board `T_SOL` readings [MEASURED, `eval/leaderboard/problem.json`]. Use the card's CUPTI kernel span and full-group aggregation. The official SOL target is the public leader's `1.000000` [MEASURED, `prior/B200_CAMPAIGN.json`].
- Hardware envelope [ESTIMATE, specification bounds in `prior/HARDWARE.md`]. B200 is SM100/SM100a with 148 SMs. Shared memory is limited to 48 KiB default or 227 KiB opt-in per CTA and 228 KiB per SM. Count rounded allocations and simultaneous CTAs against 65,536 32-bit registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns per SM. Limit each CTA to 1,024 threads and each thread to 255 registers. Cap clusters at 8 CTAs unless explicit SM100 support and opt-in allow up to 16. Account for all allocations, including native library workspace, within 180,000,000,000 HBM bytes with runtime headroom.
- Apply the B200 envelope under the locked GB300 runner. Derive device architecture and real SM count at runtime. In persistent grids and any dependent split or workspace sizing, use the queried count capped by `FK_TARGET_SMS` when present. Verify SM100 compilation separately from local SM103 launch and correctness evidence.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
| --- | --- | --- |
| A | M × K | FP16, row-major on the card |
| B | N × K | FP16, row-major on the card |
| C | M × N | FP16 destination supplied by the caller |

- `run(A, B, C)` writes each element of C as the dot product over K of the corresponding A and B rows. Use FP32 accumulation and FP16 output. The card's reference is `torch.matmul(A, B.T)`. Preserve the seed's empty-M no-op and supported strided and misaligned views.
- Use the card's workload-specific overrides and default `max_atol = max_rtol = 1e-2` with required matched ratio `0.99` [MEASURED, frozen `eval/leaderboard.py`]. Preserve its finite-value, zero-reference, and fresh-input integrity checks.

## 2. Decision DAG + phase order

| Phase | Decision | Dependencies | Deliverable |
| --- | --- | --- | --- |
| M0 | D0.1 | Root | Qualify the exact seed and isolate the latest untimed workload with independently tested launch alternatives. |
| M0 | D0.2 | D0.1 | Certify the persistent control's wait targets, overlap windows and segmented register live sets. |

M0-gate accepts launch coverage, architecture conformance and correctness. The official receipt governs B200 coverage and promotion.

## 3. Decision details

### M0 — Seed architecture and coverage

#### D0.1 Exact-source qualification and isolated launch candidates

- **Action** — Use the confirmed seed as the control and qualify each proposed replacement launch for the latest untimed workload in its own candidate commit and source export.
- **Purpose** — Restore a runnable M0 and determine whether a lower-footprint Triton launch or a library GEMM can complete the affected workload on B200 while preserving full coverage and improving official SOL.
- **Trigger condition** — The latest official receipt missed the affected workload with an empty runtime error detail. Use the workload identity and ranked candidates in Worked Example. Build the lower-resource pointer launch first, then the independent library GEMM from the same seed. Advance the second candidate while the first awaits official evaluation. Check the campaign's pending trials and source hashes before handing off each distinct qualifying candidate.
- **Cost** — The pointer launch reduces staged payload and may add K-loop iterations or expose operand wait time [ESTIMATE, Worked Example]. Reject its resource hypothesis if compiled shared allocation fails to decrease against the archived same-workload pointer specialization, and reject the configuration if it spills or exceeds the B200 envelope. The library launch delegates scheduling to the installed backend and may add workspace or launch overhead [ESTIMATE]. Check backend availability, FP32 accumulation, destination writes, resource bounds and any workspace on the selected plan. An unavailable, over-budget or incorrect path fails local qualification. An official miss on any workload fails candidate coverage. Official SOL tests the speed hypothesis after coverage passes.
- **Depends on** — Root.
- **Verification** — [VERIFY: correctness] Exact-export SM100 build record, synchronized GB300 launch and route probe, full frozen-card correctness and integrity, and source-matched official coverage receipt.

**Topology contract**

- The seed uses affine operand addresses [GATHER: none]. A direct reduction, a tiled stride-aware pointer GEMM, a weight-first descriptor raster GEMM or a persistent tensor-core GEMM owns each final output on its route. Select with the seed's layout precedence and dispatch in Worked Example. Only the affected workload's eligible dispatch is under test. Preserve the seed's other routes and apply the hardware-policy grid cap on GB300.
- Intermediate consumption-path ledger: none. No MMA output feeds a subsequent MMA as an operand. Keep reduction partials or the active pointer accumulator local to the producing CTA, and keep the persistent accumulator in its TMEM slot through epilogue readback. The isolated launches write into C without a cross-kernel partial-sum ABI.
- Seed shared-memory inventory [MEASURED, seed source and prior topology audit cited in Worked Example]. The direct reduction uses compiler collective scratch. The pointer and raster routes use compiler-selected operand staging and output exchange where emitted. The persistent A/B rings feed MMA via TMA writes and shared-descriptor reads. The epilogue uses a reusable shared output strip with vector shared writes and TMA store reads. Barrier words carry handoff state. Count every face, barrier and compiler pad in compiled occupancy. Record the actual lowering for the new pointer launch and the observed launch and workspace of the library plan.
- Persistent pipeline [SYNC: mbarrier-pipeline] [PHASE: none]. Supply primes the ring and waits for the previous occupant's release before filling a future stage. The single MMA role waits for readiness of the K stage being consumed and releases that stage on batch completion. MMA reuses an accumulator slot after the prior tile's epilogue release. The epilogue waits for its own tile's completion, converts one readback strip at a time while MMA can use the other slot, and waits for the previous TMA store to consume the strip before overwriting it. Drain the final store before return. Supply and MMA keep descriptors and control in registers and operands in the shared stages. The epilogue live set is one readback strip, its progressing packed output and control, with the FP32 range ending at conversion. Paths without an explicit cross-role handoff use [SYNC: none].
- Falsification. A wrong route, a missing or duplicate output owner, a stale ready or release phase, a second live epilogue strip, spill on the changed pointer path or a compiled resource overrun invalidates the corresponding contract.

#### D0.2 Persistent pipeline wait targets and live-set budget

- **Action** — Deliver a source-matched persistent phase probe and apply the paired schedule and live-set contract below to the persistent path of each D0.1 export that reaches M0-gate. Record the architecture readings on the approved seed and the exact export with the same scopes. Keep the probe outside the submission source.
- **Purpose** — Preserve overlap between operand supply, asynchronous MMA and output drain across ring and tile wraps. Bound the register lifetimes needed for that overlap.
- **Trigger condition** — Run for each locally qualifying D0.1 export on its persistent workloads. Probe each seed persistent specialization and include a CTA that revisits its output slots. Use the seed readings in Worked Example.
- **Cost** — Overlap retains one output strip's worth of FP32 readback and its progressing packed values, with a bounded packed tail from the previous strip where scheduled. Charge all those values and controls to the segment cap. On a cap miss or spill, discard retained copies that cross the conversion or shared-store boundary, then shorten or rematerialize address and phase temporaries. If the same issue order still exceeds the cap, report the failing segment and spill counts. [ESTIMATE] A narrower strip is a candidate for a separately priced reopen.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] Synchronized scoped phase probe with exact-export and SM100 compile evidence. Check the wait targets, in-flight bounds and live sets directly. Report the final disassembly as evidence and use the tensor-active floor from a dedicated workload-scoped NCU run as the overlap backstop.
- **Expressibility** — [EXPR: A=`mbarrier.wait(mbarrier, phase, pred=True, deps=(), _semantic=None)`, `tma.async_copy_global_to_shared(tensor_desc, coord, barrier, result, pred=True, _semantic=None)`, `tcgen05_commit(barrier, _semantic=None)`, `tma.store_wait(pendings, _semantic=None)`; B=`mbarrier.try_wait.parity.shared.b64`, `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes`, `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64`, `cp.async.bulk.wait_group.read 0`; C=-]. The source-matched compiler probe confirms phase-keyed waits, a completion commit per consumed beat and a separate output-ready commit, and `pendings=0` at output-strip reuse and final drain [MEASURED, seed export in Worked Example].

[SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]. A beat is one operand-stage use in the CTA's continuous K stream. Let `S` be its ring capacity and `R` its output-slot count. Tile indices are CTA-local ordinals. The ready/done waits use the current generation parity. The reuse waits use the opposite parity to target the previous generation of that buffer. The issue order and coexistence below are transcribed from the source-matched seed's compiled schedule [MEASURED, Worked Example].

| Segment | Issue order, wait target and permitted overlap | Coexisting fragments and non-accumulator cap |
| --- | --- | --- |
| Operand prime / refill | Supply waits for release of the previous use of the same stage, beat `q−S`, then arms readiness and issues the A transfer followed by B for beat `q`. The first `S` beats use the initialized empty phases. Supply may prime the full ring without an MMA release. MMA can start after its first pair is ready. Refill can run alongside MMA on older beats, with at most `S` unreleased beats overall, including the beat being consumed. The sequence continues across output tiles. | Current A/B transfer descriptors, destination stage offsets, tile coordinates and phase/loop control. The operand payload occupies the shared ring. Use the supply cap. |
| MMA acquire / issue | Before starting tile `t`, acquire the slot released by epilogue tile `t−R`, using the initialized empty generation on the first slot turn. For beat `q`, wait for the A/B pair issued for that same beat, then issue its MMA batch and post the asynchronous stage-release commit for `q`. No full MMA drain separates beats. The next ready wait can coexist with the previous batch still in flight. Publish tile `t` ready by a separate completion commit after its final batch. | Current operand shared descriptors, TMEM destination handle and phase/loop state. The accumulator remains in TMEM. Use the MMA cap. |
| Epilogue acquire | Wait for the completion commit for tile `t` itself before its first readback. The MMA worker may use another slot for a later tile while this tile drains, up to `R` output slots in use. | TMEM slot handle, strip addresses and phase/loop control. Use the epilogue acquire cap. |
| Readback / pack / publish | Start readback and packing for strip `j` without draining the output-store queue first. The readback completes before the values are consumed. Before writing the shared strip, wait for the preceding store to consume it, including the previous tile's last strip at a tile boundary. Fence and issue the store for `j`. The seed lowering allows a following readback to issue before the preceding store launch and allows its conversion work to proceed across that launch and before the next reuse wait. At most one output-store group remains pending. | One FP32 readback strip, its progressing packed values, a bounded previous packed tail where it still feeds the shared write, and address/control. Conversion kills the corresponding FP32 values. A packed value dies at its last shared write. Use the strip cap. |
| Release / drain | Signal tile `t`'s slot release after completing its TMEM reads and issuing its final strip store. That store may still read shared memory while the MMA worker reuses the slot for tile `t+R`. Wait for the final store's shared read before exit. | Slot and phase control and outstanding-store state. The output payload still in flight is in shared memory. Use the release/drain cap. |

### M0 Gate — M0-gate

- [ ] Whole-machine smoke certificate first. On the exact candidate export, cover each real-shape dispatch with a synchronized launch on GB300, including the affected case and the earlier short-row miss. Record source hash and SM100 build results for the custom specializations. For the library arm, record the installed backend's SM100 support and the exact plan launched locally.
- [ ] [VERIFY: correctness] Mechanism-verification line. A workload-scoped launch probe must show the selected candidate route on the affected case and seed routes on the other cases. Verify launch count, grid, changed launch resources and the B200 scheduling cap. For the pointer candidate, compare compiled shared bytes to the archived pointer specialization at that shape and confirm spill-free codegen. For the library candidate, verify a library GEMM writes C and account for launch resources and workspace. Probe persistent ring and accumulator-slot wrap and output scratch reuse. Where a scoped `stall_barrier` reading is available, record it against the matched seed scope as report evidence for the unchanged persistent handoff. The synchronized phase probe provides the handoff verdict.
- [ ] [VERIFY: correctness] D0.2 mechanism-verification line. Require a synchronized persistent probe PASS for correct destination values through the operand-ring wrap, output-slot wrap and cross-tile strip reuse. Inspect the exact-export compile artifacts for each wait's producer generation, the fill without a full-ring rendezvous, the asynchronous beat release, the independent output-slot handoff and the strip overlap. Record per-segment live words within the Worked Example caps and zero local load/store spill sectors. A wrong wait target, an added full drain, an extra retained FP32 strip, a cap miss or spill fails this line. Use `stall_barrier` for attribution.
- [ ] [VERIFY: ncu-direct] D0.2 overlap backstop. Require scoped persistent `tensor_pct` at or above the seed-derived floors in Worked Example under the same capped grid and locked GB300 runner. A fall below a floor calls for checking the matching wait and issue segments before closing M0-gate.
- [ ] [VERIFY: correctness] Full frozen-card correctness and integrity PASS on the exact export with the locked GB300 runner. Complete local qualification and hand off each eligible export independently.
- [ ] [VERIFY: correctness] Official coverage admission. Match the receipt to the exact export hash and require the seed's complete timing coverage in Worked Example [MEASURED, official B200 seed receipt]. The local M0-gate row can record its own evaluation while the coordinator obtains the official receipt. A candidate enters the official SOL comparison after the receipt confirms complete coverage. Retain the higher-scoring full-coverage artifact.

## 4. Known dead ends

- The broad pointer dispatch and subsequent persistent-ring edit were rolled back in the prior RSI round [MEASURED, prior `meta_status.jsonl` and `student/status.jsonl`]. The hash-matched official exports missed different workloads, with empty error details. The ring edit left the affected pointer dispatch unchanged. The current diagnosis supplies no reproduced launch failure or established root cause. Retry with the isolated alternatives in D0.1.

## 5. Global correctness / performance gate

- Preserve the card's inputs, tolerance, destinations, timing and integrity checks. Attribute launch failures to the exact source, workload, compilation or synchronized launch stage and route. Treat incomplete official timing as a coverage failure.
- Track full-group CUPTI kernel-span geomean against the measured board `T_b` and the same-window target in §0. Compare the official SOL of full-coverage exports with the seed and the public leader. Use local device readings for mechanism diagnosis and official B200 results for candidate ranking and promotion.

## 6. Rules

- Deliver each D0.1 candidate on its own commit from the common seed, with its source hash and local evidence. File the gate as a separate acceptance row. Record build checkpoints as NEUTRAL before first green and measure each changed tree once after green. For any combined decision delivery, record the joined IDs and shared resource knobs. Settle the verdict on the delivered commit. Keep above-noise regressions out of the foundation.
- Mount launch-sensitive mechanisms individually and smoke-test each mount. If the same bundle fails whole-machine evaluation twice in a row, unbundle it. A temporary conservative form after that trigger carries `[PLACEHOLDER: D<x>.<y> → <real form>]`. Record `[RESTORED: D<x>.<y>]` after restoring and smoke-testing it, before accepting the gate.
- A clean line records PASS with the job or receipt and reading. Record and remove a line as N/A only when runtime evidence establishes structural inapplicability. DEFERRED requires measured reference reachability with equivalent resources, measured local nonresponse with its mechanism explanation, and a named later gate with the responsible lever. Resolve every deferral at the final gate. INFEASIBLE requires a metric-by-metric reference comparison and a same-window reachability counter-proof through meta diagnosis. The stop requires a floor above `1.20×` target [ESTIMATE, policy threshold].
- Use [MEASURED] with the source or job for observed values and [ESTIMATE] with the basis for expected values. Use the active seed, licensed material in `prior/`, the frozen card and the SM100 Triton KB. The archived seed's license is unknown, so edit the provisioned `kernel.py` directly. Reject online code copying, restricted oracle access and implementation bodies in milestones. Keep evaluator and integrity files intact.

**Template section B — tightness rules**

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

- The card fixes `N=5120` and `K=2048`, with the following M values [MEASURED, `eval/leaderboard/problem.json`].

| Workload IDs | M values in card order |
| --- | --- |
| wl0–wl8 | 6, 1, 34, 17, 952, 16, 172, 16294, 12251 |
| wl9–wl17 | 64, 63, 2, 93, 4, 289, 5, 25, 8 |
| wl18–wl24 | 492, 14915, 32, 12853, 11006, 8828, 128 |

- `kernel.py` matches seed `106595`, source SHA-256 `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe`. The seed timed **25/25** at SOL **0.395232** [MEASURED, file hash and `prior/B200_CAMPAIGN.json`]. The latest trial `107494` timed **24/25**, with an empty-detail `RUNTIME_ERROR` at `wl20` (`M=32`, UUID `2f13c3b2-f64b-4c09-bb2d-39efd1fb809b`). Trial `107455` timed `wl20` and missed `wl11` (`M=2`). Both used the same pointer launch at `wl20` [MEASURED, official receipts and hash-matched prior commits `76a3a77` and `4bfd6cf`]. Prior GB300 iterations 0 and 2 both passed 25/25 and timed `wl20` at `0.0122 ms` [MEASURED, prior `student/status.jsonl`]. At this workload the board's `T_b` is `0.009664 ms` and `T_SOL` is `0.0032 ms` [MEASURED, frozen card].

**Seed launch parameters** [MEASURED, active seed source]. Tile order is M × N × K. The empty case precedes dispatch. The stride-aware route precedes the row buckets and handles tensors that are noncontiguous or fail the 16-byte alignment guard.

| Dispatch predicate | Route and geometry | Warp parameter / stage start |
| --- | --- | --- |
| Stride-aware route | Pointer, 32 × 128 × 64 | 4 / 3 |
| M ≤ 2 | Direct, four output columns per CTA | 8 at M=1, 4 at M=2 / — |
| 2 < M ≤ 8 | Pointer, 16 × 16 × 128 | 2 / 4 |
| 8 < M ≤ 16 | Descriptor raster, 16 × 32 × 256 | 2 / 3 |
| 16 < M ≤ 32 | Descriptor raster, 32 × 32 × 256 | 4 / 3 |
| 32 < M ≤ 64 | Descriptor raster, 64 × 64 × 128 | 4 / 4 |
| 64 < M ≤ 128 | Descriptor raster, 128 × 64 × 128 | 4 / 4 |
| 128 < M ≤ 192 | Descriptor raster, 64 × 64 × 128 | 4 / 3 |
| 192 < M ≤ 384 or 768 < M ≤ 1024 | Persistent, 128 × 128 × 64, 64-column output strips | 4 / 5 |
| 384 < M ≤ 768 | Persistent, 128 × 256 × 64, 128-column output strips | 4 / 4 |
| M > 1024 | Persistent, 128 × 256 × 64, 32-column output strips | 4 / 4 |

- The persistent roster groups 4 M tiles and uses 2 accumulator slots [MEASURED, seed source]. The prior unchanged persistent configurations at `wl14`, `wl18` and `wl23` used respectively 180,356, 229,476 and 204,900 shared bytes with 256, 512 and 512 TMEM columns [MEASURED, prior GB300 topology audit, job 1795803802]. Each bound permits at most one resident CTA in those configurations [ESTIMATE, §0 shared ceiling]. Use the audit as historical context and check the delivered export's resource metadata.

**D0.2 persistent seed evidence.** The source hash above was checked at import. The seed's original device code ran under the locked GB300 card runner with only the host launch grid clamped by `FK_TARGET_SMS`. The same Gluon specializations compiled for SM100. Wait generations were aligned using the seed source and compiled barrier addresses. The paired TMA load issue, four consecutive hardware MMA issues per beat followed by the asynchronous release commit, and the strip readback/store interleave were checked in the terminal disassembly of both targets [MEASURED, GB300 seed pipeline capture `rsi-pipeline-fb009.XuHdzeLD`, 2026-11-27 21:15 UTC]. Ring fill and slot depths are schedule bounds. The tensor counters measure activity at kernel scope. Separate PM sampling passes on `wl23` recorded 103 active TMA-interface intervals and 101 active tensor-pipe intervals at a nominal 1 µs interval [MEASURED, same capture, `joint.ncu-rep`]. Those passes cannot resolve simultaneous issue or per-CTA overlap duration.

| Seed scope | Ring / later-beat lookahead / slots [MEASURED, compiled schedule] | Supply / MMA / epilogue acquire / strip / release-drain peak live words [MEASURED, disassembly] | Segment caps in the same order [ESTIMATE, rounded up from observed peaks] | GB300 tensor-active range [MEASURED, three NCU launches] / floor [ESTIMATE, below the observed minimum] |
| --- | --- | --- | --- | --- |
| wl14 | 5 / 4 / 2 | 25 / 41 / 29 / 95 / 21 | 32 / 48 / 32 / 96 / 24 | 22.19–23.40% / 20% |
| wl18 | 4 / 3 / 2 | 27 / 42 / 26 / 158 / 21 | 32 / 48 / 32 / 160 / 24 | 23.49–24.49% / 21% |
| wl23 | 4 / 3 / 2 | 27 / 42 / 28 / 58 / 17 | 32 / 48 / 32 / 64 / 24 | 78.82–79.32% / 75% |

- Live words count simultaneously live 32-bit data and control registers in the role segment, charging uniform registers once to the per-thread bound. Count transient FP32 readback and packed output. Account for shared/TMEM payload and predicates separately. The offline liveness reader required a scratch register-count metadata adjustment. The instruction streams were verified identical and the unmodified binaries provided the GPU readings. All nine scoped NCU launches recorded zero local load and store sectors [MEASURED, same capture].
- The seed's strip-reuse and final wait use `pendings=0` [MEASURED, same capture]. The multi-tile scope `wl23` crosses both the operand ring and the two-slot wrap. It assigns at least nine output tiles to each CTA [ESTIMATE, card tile count and the 148-CTA cap]. The two other scopes exercise the different strip widths and have one output tile per CTA [MEASURED, launch geometry].

**Ranked D0.1 candidates.** Both apply only at `M=32` on the existing contiguous aligned route, which selects only `wl20` in this manifest [MEASURED, card axes and seed dispatch]. Compare each to the exact seed independently.

| Priority | Proposed launch and resource bounds | Evidence that decides |
| --- | --- | --- |
| 1 | [ESTIMATE] Triton pointer GEMM, 32 × 32 × 64, 4 warps, 2 stages, one output-owning launch, no split or global scratch. This starts at 160 CTAs, 128 threads per CTA and 16 KiB of staged A/B payload versus 64 KiB of nominal payload in the archived 32 × 32 × 128, 4-stage pointer variant. Account for actual staging, padding and exchange separately. Keep compiled shared use within 48 KiB per CTA and apply §0 to registers and any TMEM. Reducing the K tile doubles the loop trip count. | Compile the candidate and archived specialization for SM100 with matched toolchain settings. Check the shared decrease, spill and launch metadata. Run the exact candidate's synchronized GB300 route probe and full correctness, then use official coverage and SOL. |
| 2 | [ESTIMATE] Use the installed CUDA-backed library GEMM with FP16 A and B, B as a transposed view, FP32 accumulation and direct write into C. Select a plan without a user scratch allocation or split reduction. Account for the selected plan's internal workspace, compiled launch footprint and residency under §0. | Confirm the direct-output route, backend availability and SM100 support, and validate exact-source GB300 correctness. Official coverage and SOL determine whether the library launch is viable on B200. |
