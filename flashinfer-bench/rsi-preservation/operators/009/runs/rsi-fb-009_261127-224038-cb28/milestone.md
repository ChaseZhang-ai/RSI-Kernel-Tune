# rsi-fb-009 milestone

## 0. Problem statement and target

target_ms: 0.0086476865
target_window: device

- Scope is the frozen destination-passing FP16 GEMM workload group in Worked Example. The equivalence judge is the card's SOL-ExecBench evaluator.
- The architectural timing reference is the official B200 board `T_b` device geomean of `0.020025820182257865 ms` [MEASURED, `arch_baseline.json`]. The §0 device target is the rounded board `T_SOL` geomean [MEASURED, `eval/leaderboard/problem.json`]. The official SOL objective is the public leader's `1.0` [MEASURED, `prior/B200_CAMPAIGN.json`].
- Use the B200 SM100/SM100a envelope for both the grader and GB300 development [ESTIMATE, specification ceilings in `prior/HARDWARE.md`]. Use 148 SMs locally for persistent grids and dependent split or workspace sizing through `FK_TARGET_SMS`, clamped to the queried device count. Use the queried count when the override is absent. Derive architecture from the device at runtime.
- Budget 48 KiB shared memory per CTA by default, 227 KiB with opt-in and 228 KiB total per SM. Charge rounded static and dynamic allocations, padding, barriers and pipeline buffers. Per SM, stay within 65,536 32-bit registers, 64 warps, 2,048 threads, 32 CTAs and 512 TMEM columns (256 KiB), with at most 255 registers per thread and 1,024 threads per CTA. Apply the strictest residency constraint and count all simultaneous TMEM allocations at the target allocation granularity. Cluster size is capped at 8 CTAs unless explicit SM100 support and opt-in permit up to 16. Keep device allocations and workspaces, including native and harness allocations, within 180,000,000,000 HBM bytes with runtime headroom. [ESTIMATE, B200 ceilings in `prior/HARDWARE.md`]

## 1. Problem contract (Math Spec)

| Tensor | Shape | Contract |
| --- | --- | --- |
| A | M × K | FP16 input |
| B | N × K | FP16 input, weight rows |
| C | M × N | Caller-provided FP16 destination |

- `run(A, B, C)` writes the dot product of the corresponding A and B rows to each element of C. The card's reference computes `torch.matmul(A, B.T)`. Preserve the provisioned seed's empty-M no-op and support for valid strided or misaligned views of the card dimensions.

## 2. Decision DAG + phase order

| Phase | Decision | Depends on | Delivery |
| --- | --- | --- | --- |
| M0 | D0.1 | Root | Qualify seed-derived dispatch and its compatible fallback, then close M0-gate. |
| M0 | D0.2 | ⇐ D0.1 | Qualify the persistent path's issue order and segmented live-set contract. |

The architecture reference provides a device timing baseline. Its NCU signature is empty [MEASURED, `arch_baseline.json`]. Dispatch verification uses synchronized launch probes and compiled resources, with the official seed as the coverage control.

## 3. Decision details

### M0 — Seed architecture and workload coverage

#### D0.1 Prerequisite-based dispatch and full-workload qualification

- **Action** — Deliver a prerequisite-checked dispatch from the provisioned full-coverage seed and route admissible inputs that fail the specialized launch requirements to the stride-aware pointer GEMM.
- **Purpose** — Establish a runnable M0 that writes the supplied destination on every card workload and isolates compile, launch and numeric failures by route before a candidate enters official B200 ranking.
- **Trigger condition** — Qualify every dispatch at its real workload shape in a fresh process on GB300, starting in the reproduction order in Worked Example. Use the hash-matched incomplete export alongside the seed for scoped diagnostics when the export is available. Replay original dtype, strides, current stream and fresh shifted addresses. Select the pointer route before launch when valid operands fail layout, stride or alignment requirements, or the specialized route lacks verified device, toolchain or B200 launch-resource support. Select by predicates on the actual inputs and launch environment. A runtime failure with unspecified cause triggers isolated reproduction and synchronized attribution.
- **Cost** — Checking route prerequisites adds host work, and pointer loads and stores can increase operand issue cost or reduce overlap [ESTIMATE]. Preserve the seed's specialized routes when the prerequisites hold. Check fallback destination addressing, compiled resources, and full-card correctness. A route mismatch, compile or synchronized launch error, destination mismatch, or B200 resource overrun falsifies qualification. Official B200 coverage and score test admission and promotion.
- **Depends on** — Root.
- **Verification** — [VERIFY: correctness] Require a launch probe for both sides of the prerequisite check and card correctness on the delivered source. The host dispatch adds no in-kernel role handoff [SYNC: none], no data-dependent address stream [GATHER: none] and no same-role consumer staggering [PHASE: none].

| M0 contract | Seed-derived decision |
| --- | --- |
| Algorithm and data flow | Use direct reduction for the narrowest row regime, stride-aware pointer GEMM for short rows and compatibility, descriptor raster GEMM for the middle regime and tiled persistent GEMM for the wide row regime. Each nonempty call uses a single GEMM or reduction launch and writes C directly with unique output ownership, FP32 accumulation and FP16 conversion. Inter-kernel intermediate tensors are absent. |
| Launch topology and storage | Keep the provisioned per-route tile, warp-role and output ownership structure. The direct path keeps its reduction state local. Pointer and raster paths retain one accumulator tile per output tile. The existing persistent path keeps a separate operand supply, MMA consumer and output drain, with shared operand stages, TMEM accumulator slots and a reusable shared output strip. Record the effective thread count, compiled shared footprint and TMEM allocation where applicable. The seed configurations and stage starting values are in Worked Example [MEASURED, provisioned `kernel.py` source]. |

#### D0.2 Persistent issue order and segmented live-set budget

- **Action** — Qualify the persistent route against the seed's data-wait boundaries, independent work issued between those waits, and per-segment register live-set caps.
- **Purpose** — Preserve operand lookahead and overlap between MMA and the output drain while bounding the register cost of packing output for the shared strip.
- **Trigger condition** — Run the schedule probe on the exact exported persistent specializations after dispatch qualification. Official B200 seed `106595` timed the full card at SOL `0.395232` against leader `1.0` [MEASURED, `prior/B200_CAMPAIGN.json`]. Its schedule is the control for a persistent-path diagnostic distinct from the dispatch qualification in pending submission `107737` [MEASURED, live campaign receipt]. If an export loses a measured overlap window, restoring the seed's issue order within the same topology is an [ESTIMATE] candidate for a scoped A/B, with full-card official B200 coverage and SOL determining promotion.
- **Cost** — Operand lookahead holds multiple shared stages, and overlapping MMA with output holds the seed's TMEM slots simultaneously. Converting while the prior output store is pending keeps a packed strip and address temporaries live. Charge them to the matching segment in Worked Example and check combined CTA residency under §0. On an over-cap or spill reading, end each FP32 input's lifetime at its pack, then shorten or rematerialize addressing and phase temporaries within the measured ordering. A persistent over-cap or spill reading fails the probe.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] Mechanism-verification line for M0 architecture conformance. Require a scoped probe PASS on the exact export that checks the symbolic wait targets and relative issue order against emitted PTX and SASS, verifies each segment cap and zero local spills, and synchronizes an exact-value check across a stage wrap and a TMEM slot reuse where the grid gives a CTA enough tiles. A missing cover window, wrong wait target, overlapping RF payloads from separate strips, wrong result, or violated cap fails the probe. Record the disassembly and liveness as probe evidence.

Let `t` be a CTA-local output tile ordinal, `k` its reduction iteration, `q` the reduction iteration ordinal across that CTA's tiles, and `j` an output strip ordinal within `t`. The waits below are data dependencies. Retried parity polls belong to the same logical wait. The resource and issue-order readings are in Worked Example.

| Segment | Wait target and issue order | Coexisting fragments and temporaries |
| --- | --- | --- |
| Operand refill | Before supplying `(t,k)`, wait for the ring slot last used by `q − stage count`. The initial empty phase covers the first use. Arm one ready phase and issue A then B against it. Advance the stage and prepare the next addresses while the transfers and earlier MMA can be outstanding. The stage ordinal continues across tile boundaries. | Resident FP16 operands in shared stages, current pair's copy coordinates and descriptors, ring address, phase and tile counters. |
| MMA slot acquire | Before the first reduction iteration of `t`, wait for the output drain to release the prior tile in that TMEM slot. The initial released phase covers the first use. The drain may still be processing the immediately preceding tile in the other slot. | Both TMEM roles' accumulator tiles when occupied, current TMEM slot, tile and release-phase state. |
| MMA issue and handoff | Wait for both arrivals for `(t,k)` before issuing its MMA chain. The last issue for `k` precedes the stage-free completion signal. The consumer advances toward the next ready stage while MMA is outstanding. After the last reduction iteration, signal tile completion separately from stage release. Supply can refill eligible stages and the drain can work on an earlier tile during this chain. | FP16 operands in the current shared stage, descriptors for its MMA beats, ready/free phase and destination TMEM slot. |
| Drain tile acquire | Wait for tile `t`'s final MMA completion before reading its first strip. Issue tile-coordinate and TMEM-address arithmetic around the phase check. | Completed TMEM tile, other slot's in-flight tile when present, tile coordinates, output and slot addresses. |
| Drain strip read | Wait for the TMEM load of `(t,j)` before the first pack consuming it. The load can cover address and predicate work. On an interior transition the seed issues the next strip's TMEM load before issuing the preceding strip's TMA store from shared. | One strip's FP32 read fragment, load and output addresses, prior strip in shared or being stored. |
| Drain pack and publish | Pack `(t,j)` while the preceding output-store chain can be outstanding. Wait for prior TMA reads of the reusable shared strip before overwriting it. The prior strip is `(t,j−1)` inside the tile and the previous tile's last strip at a tile boundary. Fence the published strip before its TMA store. Release tile `t`'s TMEM slot after the last strip has been read and handed off to the store. | Current strip's unconverted FP32 remainder and packed FP16 portion, shared/output addresses and store predicates. Packing ends each consumed FP32 value's live range. The preceding strip's packed payload resides in shared while the next strip is read. |
| Final store drain | After the CTA's final tile and strip store have been issued, wait for outstanding TMA reads before exit. | Store completion and exit state. |

[EXPR: A=`mbarrier.wait`, `tma.async_copy_global_to_shared`, `bw.tcgen05_commit`, `tma.store_wait` | B=`mbarrier.try_wait.parity.shared.b64`, `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes`, `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64`, `cp.async.bulk.wait_group.read` | C=->] The two readings and their values are in Worked Example. Use the probe verdict for acceptance.

### M0 Gate — M0-gate

- [ ] Whole-machine smoke certificate first. Have the lineage's exact export complete a synchronized launch on GB300 for every real-shape workload, each in a fresh process. Exercise the shipped routes, including the compatible pointer arm with valid stride or alignment cases. Record the export hash, workload UUID, selected route, compile result and synchronized launch result.
- [ ] [VERIFY: correctness] Mechanism-verification line. The scoped launch probe must confirm the expected specialized route and single output-producing kernel when its prerequisites hold, and the single stride-aware route with correct destination values for valid inputs that fail a prerequisite. Require zero route mismatches and full launch coverage, matching the full-coverage seed count in Worked Example. A global timing or correctness PASS with an unexpected route leaves the gate open.
- [ ] [VERIFY: correctness] Architecture conformance. Check the exact exported specializations for SM100 compilation and actual dense FP16 lowering on tensor paths, with FP32 reduction on the direct path. Check launch and compiled resource metadata against §0, including the effective persistent grid cap and combined CTA allocations. Record the lowering as report evidence. Attribute and repair failures before closing M0-gate.
- [ ] [VERIFY: correctness] Run the frozen evaluator across the entire group on the exact export. Require full correctness and integrity PASS and a valid full-group CUPTI reading. Report the device geomean against §0's measured `T_b` for diagnosis. M0 closes on coverage, conformance and correctness.
- [ ] [VERIFY: correctness] Official promotion requires a receipt matched to the source hash, with the seed's full timed coverage in Worked Example. The local M0-gate records local qualification. The coordinator uses complete official B200 receipts for SOL ranking and retains the strongest confirmed full-coverage artifact.

## 4. Known dead ends

- Iteration zero stopped with a missing milestone [MEASURED, `run.log`]. The official coverage misses in Worked Example have empty runtime details [MEASURED, `prior/B200_CAMPAIGN.json`]. There is no attributed kernel dead end from this segment.

## 5. Global correctness / performance gate

- Use the frozen per-workload evaluator and its overrides. The default finite-value comparison uses `abs(C − ref) ≤ 0.01 + 0.01 × abs(ref)` with matched ratio at least `0.99` [MEASURED, `eval/leaderboard.py`]. Preserve the evaluator's sanity, fresh-input and integrity checks.
- Use the full-group geomean of one-call CUPTI kernel spans and the matching §0 reference and target. A missing workload or invalid timed span invalidates the group reading. Use GB300 readings for compatibility and diagnosis. Official B200 SOL on fully timed exports determines comparative performance and promotion.

## 6. Rules

- Deliver decisions at the chosen commit granularity. File the gate as a separate acceptance row on the evaluated tree. Record pre-green build checkpoints as NEUTRAL with compile and scoped probe evidence. Measure each post-green changed tree once, record the source of the result, and resolve above-noise regressions before freezing. Record combined decision IDs and shared resource knobs for any bundle and settle its verdict as a unit.
- Smoke-test each newly mounted launch-sensitive mechanism individually. If the same whole-machine bundle fails twice in a row, unbundle it. If that failure trigger requires a temporary conservative form, record `[PLACEHOLDER: decision ID → real form]` and restore and smoke-test each piece separately after green. Record `[RESTORED: decision ID]` and clear the placeholder ledger before gate acceptance.
- Record clean PASS in one line with the job or receipt and reading. Use N/A only when runtime evidence exposes structural inapplicability, then remove the line. DEFERRED requires a measured reference pass in the same resource envelope, measured local lever nonresponse with a mechanism explanation, and a named later gate and lever with a falsifiable prediction. Close every deferred line by the final gate or rule INFEASIBLE. INFEASIBLE requires a metric-by-metric reference comparison and a meta diagnosis with a BLOCKED same-window floor above `1.20 × target` [ESTIMATE, policy threshold].
- Mark observed numbers [MEASURED] with a source and projections [ESTIMATE] with a basis. Use the active `kernel.py`, frozen card, licensed `prior/` materials and the SM100 Triton KB. The archived seed's reuse license is unknown [MEASURED, `prior/SOURCES.json`]. Work from the provisioned starting file. Access to restricted oracle paths and copying online code are forbidden. Reject deliveries that include copied online code, a milestone implementation body or changes to evaluator and integrity files.

**Tightness rules for performance metric lines**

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

- The card has 25 workloads, `N=5120` and `K=2048`. The FP16 A, B and C contiguous element strides are `(2048, 1)`, `(2048, 1)` and `(5120, 1)`, respectively. The timed harness shifts the argument addresses in 256-byte increments. [MEASURED, card `eval/leaderboard/problem.json` and `eval/leaderboard.py`]
- The provisioned `kernel.py` matches official seed `106595`, SHA-256 `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe`, with **25/25 timed** and **SOL 0.395232** [MEASURED, local source hash and `prior/B200_CAMPAIGN.json`].

**Reproduction order** [MEASURED, `prior/B200_CAMPAIGN.json` and frozen card]. Use each trial's exact source hash from the campaign. All listed failures have the recorded status `RUNTIME_ERROR`.

| Order | Official trial and timed coverage | Workload | M | UUID |
| --- | --- | --- | ---: | --- |
| 1 | Latest, 107614, 23/25 | wl6 | 172 | `f1f0557b-06ca-4d5d-ad0d-c8bb33cd708b` |
| 2 | Latest, 107614, 23/25 | wl13 | 4 | `a31da9a2-850c-4c98-a13a-a7fab92bc21b` |
| 3 | Best incomplete, 107417, 24/25 | wl9 | 64 | `1d7f3a89-3639-413c-b8e6-4007c90b320c` |
| 4 | 107494, 24/25 | wl20 | 32 | `2f13c3b2-f64b-4c09-bb2d-39efd1fb809b` |
| 5 | 107455, 24/25 | wl11 | 2 | `02922cc8-6ba6-4653-b56b-b82c6fac3859` |

Then qualify the remaining card workloads in card order. Trial `107614` changed the aligned `M=32` route [MEASURED, campaign `recent_rsi_variants`]. Establish the selected route and exact failing stage on `wl6` and `wl13` before attributing either miss to that change.

**Seed launch contract** [MEASURED, provisioned `kernel.py` source]. Tile dimensions are M × N × K. Warps are launch parameters and stage counts are starting values. The seed handles an empty row extent first. The compatibility predicate takes priority over row buckets. The seed's layout guard requires contiguous tensors with 16-byte-aligned pointers. D0.1 also checks the specialized launch prerequisites in §3.

| Input regime | Route and tile | Warps / starting stages |
| --- | --- | --- |
| Compatibility | Stride-aware pointer GEMM, 32 × 128 × 64 | 4 / 3 |
| 0 < M ≤ 2 | Direct reduction, 4 output columns per CTA | 8 at M=1, 4 at M=2 / — |
| 2 < M ≤ 8 | Pointer GEMM, 16 × 16 × 128 | 2 / 4 |
| 8 < M ≤ 16 | Descriptor raster, 16 × 32 × 256 | 2 / 3 |
| 16 < M ≤ 32 | Descriptor raster, 32 × 32 × 256 | 4 / 3 |
| 32 < M ≤ 64 | Descriptor raster, 64 × 64 × 128 | 4 / 4 |
| 64 < M ≤ 128 | Descriptor raster, 128 × 64 × 128 | 4 / 4 |
| 128 < M ≤ 192 | Descriptor raster, 64 × 64 × 128 | 4 / 3 |
| 192 < M ≤ 384 or 768 < M ≤ 1024 | Persistent, 128 × 128 × 64, 64-column output strip | 4 / 5 |
| 384 < M ≤ 768 | Persistent, 128 × 256 × 64, 128-column output strip | 4 / 4 |
| M > 1024 | Persistent, 128 × 256 × 64, 32-column output strip | 4 / 4 |

- The descriptor raster and persistent routes group 4 row tiles. The persistent route has 2 TMEM accumulator slots [MEASURED, provisioned `kernel.py` source]. Qualify effective occupancy and compiled resources on the exact delivered launch parameters under §0.

**D0.2 seed issue order and liveness** [MEASURED, local seed probe, Triton 3.6.0, SM100a cross-compile, CUDA 13.1 `nvdisasm`]. The hash-matched provisioned seed passed synchronized exact-value launches on GB300 for `wl4`, `wl18` and `wl23`, representing all persistent specializations. The probe capped the local persistent grid at 148 SMs. The seed has 32 reduction iterations per output tile and alternates 2 TMEM slots. The refill waits on the opposite phase of the current ring wrap and MMA waits on the current ready phase. The MMA slot wait protects reuse from tile `t−2` and the drain waits on tile `t`'s completion phase. `wl4` and `wl23` exercise slot reuse across three or more tiles per CTA. The selected `wl18` grid gives each CTA one tile.

- Rung A [MEASURED, installed signatures and compiled seed probe]. The probe printed `mbarrier.wait(mbarrier, phase, pred=True, deps=(), _semantic=None)`, `async_copy_global_to_shared(tensor_desc, coord, barrier, result, pred=True, _semantic=None)`, `tcgen05_commit(barrier, _semantic=None)` and `store_wait(pendings, _semantic=None)`. The compiled roles use four parity-wait sites, an A/B copy pair on one ready phase, one stage release per K iteration, one completion commit per tile, and `pendings=0` before each strip overwrite and at the final drain.
- Rung B [MEASURED, SM100a PTX and SASS, local seed PROBE PASS]. PTX shows `cp.async.bulk.wait_group.read 0` before each shared strip overwrite and after the CTA loop. SASS shows the phase polls, A/B `UTMALDG` before their consumer's `UTCHMMA` chain, stage/tile completion sites, and `LDTM` for strip `j+1` before `UTMASTG` for strip `j` at each interior transition. The TMEM load wait is before the first pack of that strip. All three compiled specializations have zero local spills.

| Seed specialization | Output strip width and count | SM100a first-poll offsets in bytes for refill / slot acquire / ready / tile complete | First two TMEM load offsets and first output store offset in bytes |
| --- | --- | --- | --- |
| `wl4`, M=952 | 64 columns × 2 strips | `0x0610 / 0x09a0 / 0x0a60 / 0x1ad0` | `0x1b70 / 0x2090 / 0x20d0` |
| `wl18`, M=492 | 128 columns × 2 strips | `0x0630 / 0x09e0 / 0x0ab0 / 0x1a50` | `0x1ab0 / 0x2170 / 0x2570` |
| `wl23`, M=8828 | 32 columns × 8 strips | `0x0630 / 0x09e0 / 0x0ab0 / 0x1a50` | `0x1b80 / 0x1f00 / 0x1f30` |

The caps below are peak simultaneous live 32-bit general and uniform register words for each named segment, excluding predicates and FP32 accumulator payloads. They include packed FP16 words and address, descriptor, counter and phase state [MEASURED, SM100a `nvdisasm` liveness with the `LDTM` payload tracked through its last pack uses]. The liveness tool required an analysis-only register-count metadata adjustment. The analysis copy was never launched, and its decoded instruction stream was checked against the original cubin. These are segment live-set caps.

| D0.2 segment | `wl4` cap | `wl18` cap | `wl23` cap |
| --- | ---: | ---: | ---: |
| Operand refill | 25 | 27 | 27 |
| MMA slot acquire | 20 | 20 | 20 |
| MMA ready wait, issue and handoff | 41 | 42 | 42 |
| Drain tile acquire | 29 | 26 | 28 |
| First strip load, before packing | 31 | 29 | 24 |
| Subsequent strip load, before packing | 27 | 30 | 26 |
| First strip pack and publish | 41 | 50 | 36 |
| Subsequent strip pack and publish, including final slot release | 53 | 84 | 42 |
| Final store drain | 2 | 2 | 2 |
