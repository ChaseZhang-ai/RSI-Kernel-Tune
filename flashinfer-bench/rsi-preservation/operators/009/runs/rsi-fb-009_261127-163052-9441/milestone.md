# rsi-fb-009 milestone

## 0. Problem statement and target

Build the first runnable Triton milestone for the card's FP16 projection GEMM over the workload group in the Worked Example.

target_ms: 0.0086476865
target_window: device

- **Reference and stop threshold** — [MEASURED, archived SOL-ExecBench board, kernel 218] `arch_baseline.json` records the scoring baseline `T_b` at 0.020025820182257865 ms, the geometric mean of the per-workload CUPTI kernel spans. [ESTIMATE, device-window aggregation] The configured threshold above is the rounded geometric mean of the same workload group's board `t_sol_ms` values in `eval/leaderboard/problem.json`. Use the card's `gpu_entry.sh` and `eval/leaderboard.py` for the in-loop judge. The golden output is the definition's eager `torch.matmul(A, B.T)`. The board supplies reference timings; the run has no separate timed library or reference NCU reading.
- **Architecture seed** — [MEASURED, official B200 submission 106595] The active `kernel.py` matches `prior/submission.py` and grader source SHA-256 `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe`. It timed all workloads at SOL 0.395232. Keep that artifact available as the confirmed baseline for candidate admission. [MEASURED, `prior/B200_CAMPAIGN.json`] The public leader and official score target are 1.0. Official SOL and the in-loop device-time threshold are separate checks.
- **Hardware** — B200 SM100/SM100a (CC 10.0, 148 SMs), with 8 TB/s specified HBM bandwidth from the B200 profile. [ESTIMATE, diagnosis] The optimistic dense FP16 peak used in the reachability calculation is 2.25 PFLOP/s. Local GB300 development uses SM103a (CC 10.3) for compilation, launch, and correctness checks under the card's locked clocks. Derive the submission architecture from the actual device.
- **Candidate ceilings** (`prior/HARDWARE.md`, hardware specifications) — 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB per SM including all resident allocations. Account for registers at 65,536 per SM and 255 per thread, up to 64 resident warps, 2,048 resident threads and 32 resident CTAs per SM, and 1,024 threads per CTA. Portable clusters cap at 8 CTAs unless explicit SM100 support and opt-in permit up to 16. TMEM caps at 512 columns (256 KiB) per SM including allocation rounding and concurrent CTAs. Use the strictest compiled-resource residency limit. Keep total HBM under 180,000,000,000 bytes with runtime headroom, including harness/reference tensors and any native allocations. Enforce these B200 ceilings on local launches as well.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type and layout |
| --- | --- | --- |
| A | M × K | FP16, row-major input in the benchmark |
| B | N × K | FP16, row-major input in the benchmark, one row per output column |
| C | M × N | FP16, preallocated row-major output in the benchmark |

For each output entry, take the dot product of row m of A and row n of B over K elements, then round to FP16. The card's reference and tolerance determine acceptable floating-point error. The interface is `run(A, B, C)` with the result written into C. Preserve supported strided and misaligned views and the empty-M behavior of the seed.

## 2. Decision DAG + phase order

**M0 — qualify the seed architecture.** The dispatch and numerical contract define which launch routes must be shown to work. The raster and persistent topology determine which launch and resource checks are required before M0 closes.

- Contract and routing — D0.2 derives from D0.1.
- Topology — D0.3 and D0.4 each derive from D0.2.
- Exact-source launch qualification — D0.5 derives from D0.2, D0.3, and D0.4.
- Persistent schedule qualification — D0.6 derives from D0.4 and adds its evidence to M0-gate.
- Submit M0-gate independently after the decisions and smoke certificate. [MEASURED, current `run.log`] No current-run correctness or performance reading exists.

## 3. Decision details

### M0 — Seed architecture and launch coverage

#### D0.1 Destination-passing data flow [VERIFY: correctness]

- **Action** — Keep each nonempty call on a single launch with one owner per output element, FP32 reduction or accumulation, and one final FP16 write to C.
- **Purpose** — Preserve the confirmed seed's output and timing boundary across dispatch routes.
- **Trigger condition** — Every card call.
- **Cost** — Keep the reduction or accumulator live within its CTA until the output is written. The seed uses no cross-kernel intermediate tensor or scratch ABI.
- **Depends on** — None.

**Intermediate consumption-path ledger** — None. An MMA accumulator feeds the output epilogue. The shared allocations described below serve input transport, output transport, and synchronization.

#### D0.2 Dispatch and pointer routes [VERIFY: correctness]

- **Action** — Retain seed dispatch precedence, from the empty case and stride/alignment guard through short-row GEMV, short pointer GEMM, descriptor raster GEMM, and persistent GEMM.
- **Purpose** — Preserve valid launches for all supported views and enough parallel work across the workload group.
- **Trigger condition** — Use the ordered predicates and starter configuration in the Worked Example. [GATHER: none] Input addresses are affine in the tensor strides and tile coordinates.
- **Cost** — GEMV keeps a weight slice live across the program's row reductions. Pointer GEMM carries stride and row-mask arithmetic and a compiler-managed operand live set. The empty case has no launch.
- **Depends on** — ⇐ D0.1.

#### D0.3 Descriptor raster geometry [VERIFY: correctness]

- **Action** — Keep weight-first tiled MMA with affine descriptor-fed operands, a grouped-M raster that accounts for the final group's height, and masked row stores in output orientation.
- **Purpose** — Preserve short-M tile coverage and the seed's MMA orientation.
- **Trigger condition** — A descriptor-eligible call in the raster regime. [SYNC: none] A single Triton program owns each raster tile, with compiler-managed operand staging. [PHASE: none] There are no alternating consumer warpgroups.
- **Cost** — Partial M tiles consume padded operand work. Keep the logical accumulator within the program's live set and account for compiler-selected shared memory and register use from the compiled specialization. Stage counts in the Worked Example are starting values.
- **Depends on** — ⇐ D0.2.

#### D0.4 Persistent pipeline geometry [VERIFY: correctness]

- **Action** — Keep grouped-M persistent traversal, an FP16 operand ring feeding a single MMA role, and separate output draining from alternating FP32 TMEM slots.
- **Purpose** — Cover every output tile under the B200 grid cap while overlapping operand supply, MMA, and output stores.
- **Trigger condition** — A descriptor-eligible call in the persistent regime. Clamp the launch grid to the tile count and the effective device SM count. The effective count uses the lower of a set `FK_TARGET_SMS` override and the queried count, or the queried count when the override is absent. [SYNC: mbarrier-pipeline] [PHASE: none] One MMA role consumes the staged input stream.
- **Cost** — The live shared-memory inventory comprises the FP16 A and B rings, reusable FP16 output staging, and ready/release barrier state. Each supply stage matches one consumer K slice. The producer owns a stage through operand arrival and may recycle it after MMA release. The MMA role owns each TMEM slot through its completion signal and may recycle it after the epilogue releases it. Drain the prior store before reusing shared output staging. Keep full accumulators in TMEM, transient output fragments in epilogue registers, and no retained FP32 copy after conversion. Charge simultaneous stage and epilogue storage, rounded TMEM, and compiled register use to residency. See the Worked Example for the seed budgets.
- **Depends on** — ⇐ D0.2.

#### D0.5 Exact-source launch qualification [VERIFY: correctness]

- **Action** — Qualify the seed first on the historically failing workloads, then run the full card on the exact candidate source.
- **Purpose** — Establish launch coverage before assigning any official SOL comparison and isolate regressions to an identified export and launch route.
- **Trigger condition** — Before any M0 delivery is admitted for official score comparison. Match the emitted source SHA-256 to the submission receipt. Use the full-coverage seed and the failed export as source-specific evidence in the Worked Example.
- **Cost** — Cold import and compile from the exact export on the locked local runner with the B200 grid cap. Check every candidate specialization's SM100 lowering and compiled resource metadata where available, then launch and synchronize every real workload locally. Record route, grid, descriptor shape/strides/alignment, tail handling, and resource metadata for the five targeted cases before the full run. For a repeated failure, isolate one workload and collect the first failing compile or synchronized-launch diagnostic. Use the card's sanitizer probe for illegal access, or isolate the relevant handoff for a hang. A clean local result establishes local coverage and leaves B200 runtime and score to the official grader.
- **Depends on** — ⇐ D0.2, D0.3, D0.4.

#### D0.6 Persistent issue order and live-set contract [VERIFY: correctness]

- **Action** — Qualify D0.4's existing schedule against the issue, wait and coexistence ledger below and the measured seed bounds in the Worked Example.
- **Purpose** — Preserve the overlap of operand supply, MMA and output drain while bounding the live fragments at each handoff.
- **Trigger condition** — For the persistent route at the M0 starting configurations, including the initial fill, operand-ring wraparound, accumulator-slot reuse, the final partial tile and kernel exit.
- **Cost** — Charge the operand ring, output stage and barrier state together to shared residency, and both complete accumulator slots to TMEM. Apply each row's non-accumulator bound to its own warp role. In the epilogue, count packed output and address/control words against that bound and track the transient unconverted FP32 strip separately. Conversion ends each upstream FP32 value's lifetime and staging ends the packed value's lifetime. If spills appear, first shorten those fragment lifetimes, then sink address derivation toward its uses and eliminate redundant descriptor and phase temporaries. If spills persist, report the over-budget segment for diagnosis and preserve the wait targets.
- **Depends on** — ⇐ D0.4.

**Persistent schedule and live-set ledger** [MEASURED, job 1795798875, compiled seed disassembly and matched SM100 live ranges in Worked Example]. Here `q` is a CTA-local output tile ordinal, `s` is the K-slice ordinal across all its tiles, `S` is the operand-ring depth, and `p` is a store-strip ordinal within a tile. Handoff generations advance on each wrap of their respective ring.

| Segment | Issue order, wait target and overlap | Coexisting fragments and non-accumulator cap |
| --- | --- | --- |
| Supply | Start with the `S` stages empty so the producer can prime up to one ring of K slices. For slice `s`, wait for MMA release of slice `s − S` from the previous generation of that stage or use its initial empty generation, then arm readiness and issue A followed by B for `s`. The consumer can start as soon as the first pair is ready. Later pairs can fill while MMA uses an earlier pair. | At most a ring of shared A/B pairs, including both in-flight fills and consumer-owned pairs. Only address, descriptor, phase and loop control in registers. Use the Supply bounds. |
| MMA | Before the first slice of tile `q`, wait for the epilogue's release of the same TMEM slot from tile `q − 2`, or use the initial empty slot. For each slice `s`, wait on producer readiness for the same slice ordinal, issue its MMA chain and queue the matching stage release behind the chain. Queue completion of tile `q` behind its final chain. The MMA work for tile `q + 1` can use the alternate slot while tile `q` drains. | Current shared A/B pair plus other ring stages, and at most the named TMEM slots for the active and draining tiles. Only shared operand descriptors, TMEM handles, phase and control in registers. Use the MMA bounds. |
| Epilogue slot wait | Wait for the MMA completion signal from the same tile ordinal `q` before reading its slot. A final store from tile `q − 1` can still be in flight in the shared output stage. | TMEM tile slots, one possibly pending shared output strip, and epilogue tile and phase control. No register output strip yet. Use the Epilogue slot wait bounds. |
| Epilogue read and convert | Start the read of strip `p` before waiting for the preceding strip's TMA store to drain. The preceding strip is `p − 1` of tile `q`, or the last strip of tile `q − 1` at a tile boundary. The first strip of the first tile has an initially empty store queue. Its successors can overlap read and conversion with the prior store. The drain of tile `q` can overlap MMA on tile `q + 1` when another tile exists. | One transient FP32 strip with a growing packed FP16 fragment from that strip, address/control words, and the previous strip held in shared staging. Use the Epilogue read and convert bounds. |
| Epilogue stage and issue | Wait for zero pending stores before overwriting the output stage. Stage the converted data, order those writes before the TMA read, then issue the store for strip `p`. Release the TMEM slot for tile `q` after its last strip has been read and the final store issued. | The remaining words of the current strip during conversion and staging, one shared output strip and address/control words. Use the Epilogue stage and issue bounds. |
| Epilogue final wait | At exit drain the final issued store to zero pending before the CTA tears down. | A pending shared output strip and drain control, with the epilogue's register fragments dead. Use the Epilogue final wait bounds. |

#### M0-gate

- [ ] **Whole-machine smoke certificate** [VERIFY: correctness] — Record a passing GPU smoke job for the exact candidate covering every delivered kernel at real card shapes, including all five targeted workloads. Every route must lower, launch, and synchronize. Attach the source hash and check the SM100 export's compile record.
- [ ] **Architecture conformance and mechanism-verification line** [VERIFY: correctness] — Use runner probe evidence for the selected dispatch and grid, partial raster row stores, and persistent operand-stage and accumulator-slot reuse across wraparound and the last partial M tile. Require a pass at every targeted case and zero route, tail or handoff failures [ESTIMATE, seed dispatch and resource contract; coverage anchor: official submission 106595]. Verify the slot and stage handoff with known inputs and a synchronized completion check. Use this probe for handoff acceptance and keep `stall_barrier` advisory. Check compiled launch resources against the §0 ceilings and the Worked Example accounting.
- [ ] **Persistent schedule conformance** [VERIFY: correctness] — Record a passing D0.6 probe on the exact candidate for each persistent configuration in the Worked Example. Check wait targets at initial fill, stage wraparound, slot reuse and final drain where exercised. Attach compiled order and segment live-range readings as report evidence and check the D0.6 bounds. A missing overlap edge, unexpected live fragment or over-budget segment keeps M0 open.
- [ ] **Persistent overlap mechanism-verification line** [VERIFY: ncu-direct] — Use workload-scoped NCU on the persistent kernel on the same locked GB300 runner and capped grid. Match the sampling in the Worked Example. For each listed workload, require the minimum sampled `tensor_pct` to meet its listed lower bound and require `spill_ld_sectors` and `spill_st_sectors` to be zero [MEASURED, job 1795798875]. Check schedule and spill attribution if the line misses. Use the full card separately for correctness and the device-time gate.
- [ ] **Whole-machine correctness** [VERIFY: correctness] — Pass the untouched grader on the full card with the same candidate. Failed launch, output, or topology checks keep M0 open and route back to the owning decision. M0 closes on correctness and conformance.
- [ ] **Official score admission** [VERIFY: correctness] — Attach the official B200 result for the exact candidate SHA-256. The expected full timing coverage is anchored to seed submission 106595 [MEASURED, official B200]. Admission requires every card workload to time successfully on that result. Missing timing or runtime error keeps the export in coverage triage and leaves 106595 as the confirmed baseline. The coordinator supplies official results, and the local M0 check can be recorded while that result is pending.

## 4. Known dead ends

The current run has an empty trajectory and no dead-end entries. [MEASURED, `prior/B200_CAMPAIGN.json`, submission 106738] The previous export timed 20/25 workloads and returned `RUNTIME_ERROR` with empty detail for the five cases listed below. Its source hash matches archived commit `145087e049`. The failed export had the same launch settings as the seed for those workloads and refactored dispatch and the persistent SM-count override. The official result establishes a coverage regression for the export as a whole. Individual failure causes are unresolved. Retry only with new diagnostic evidence or a revised exact export.

## 5. Global correctness / performance gate

- **Correctness** — Run the unmodified SOL-ExecBench card across the entire manifest. The card applies its own workload overrides and, by default, the bound `|C − ref| ≤ 0.01 + 0.01 × |ref|` with matched ratio at least 0.99, finite-output and nonzero checks as applicable (card specification, `eval/leaderboard.py`). Check orientation, strided pointer selection, and row-tail writes when a workload fails.
- **Launch health** — Verify grids, descriptor requirements, synchronized completion, compiled resource bounds and final output writes. For a persistent launch failure, check the SM cap, final tile group, ring and slot handoffs, and final store completion. For a raster launch failure, check descriptor construction, the selected specialization, and the partial M tile. Give observed diagnostics precedence over suspected causes.
- **Performance** — Use the unchanged card's device span and aggregate over the full group against §0's measured `T_b` anchor and configured threshold. Preserve the fresh compilation, cache flush, cloned inputs, preallocated outputs, and timing protocol. Require official full-coverage admission before comparing candidate SOL with the confirmed seed or the B200 leader. Use the B300 runner for diagnosis. Choose B200 submissions using the B200 envelope and official evidence.

## 6. Rules

- Delivery may combine compatible implementation decisions. Keep each gate as a separate acceptance row. Record the shared resource budgets and joined decision IDs for a bundle. Attribute its verdict to the bundle; use an isolated change for member-level attribution.
- Before first green, record build substeps as NEUTRAL and use runner probes to verify local contracts. Mount any newly introduced launch-sensitive mechanism individually and smoke-test each mount. Attach the whole-machine smoke certificate to M0-gate. After green, attach one full reading per changed tree and reuse the existing reading on an unchanged-tree gate as the driver permits.
- If the same bundle fails whole-machine evaluation twice in a row, unbundle it. A temporary conservative form is permitted only after that trigger. Record `[PLACEHOLDER: D<x>.<y> → <real form>]`, then restore and smoke each changed member individually and record `[RESTORED: D<x>.<y>]` before accepting the gate. Repeating an unchanged failed bundle requires a changed precondition.
- Record clean gates as `PASS: <mechanism> [MEASURED, job N] <reading>`. Use `N/A (workload-structural)` only for inapplicability discovered at runtime and remove that line. A `DEFERRED` ruling needs measured reference reachability within the same resources, measured local nonresponse with a mechanism explanation, and a named later gate whose planned lever can falsify the claim. Resolve all deferred lines at the final gate. If a line is proven `INFEASIBLE`, provide a metric-by-metric reference comparison and a same-window reachability counter-proof through meta diagnosis. [ESTIMATE, policy threshold] A stop requires a floor exceeding the target by the policy factor of 1.20.
- Label job readings `[MEASURED]` with their job or official receipt. Label analytic expectations `[ESTIMATE]` and give their basis. Hardware and card constants cite their specifications. Prefer the confirmed seed's pre-existing routes when they already pass the contract.
- Read the active seed, the provided `prior/` evidence, the card and reference contract, and the applicable SM100 Triton KB. Respect source licenses before copying from a prior. The prior inventory records the seed archive's license as unknown, so work from the already provisioned `kernel.py`. External material may inform mechanisms in original wording. Reject any delivery that copies online code, accesses a restricted oracle or leaks a kernel body into the milestone. Keep evaluator and integrity files intact.

**Template section B — tightness rules**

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

**Card scope** (`eval/leaderboard/problem.json`) — N=5120, K=2048, 25 workloads. Values in each row follow the workload order in the card.

| Workload IDs | M values |
| --- | --- |
| wl0–wl8 | 6, 1, 34, 17, 952, 16, 172, 16294, 12251 |
| wl9–wl16 | 64, 63, 2, 93, 4, 289, 5, 25 |
| wl17–wl24 | 8, 492, 14915, 32, 12853, 11006, 8828, 128 |

**Seed launch parameters** (source transcription from `kernel.py`, confirmed for coverage by official submission 106595). Evaluate rows in dispatch order. Stages are starting values for the existing topology.

| Predicate | Route | Tile M × N × K or output width | Launch warps | Stages | Persistent store width |
| --- | --- | --- | ---: | ---: | ---: |
| M = 0 | Empty | — | — | — | — |
| Any tensor noncontiguous or base unaligned to 16 bytes | Strided pointer | 32 × 128 × 64 | 4 | 3 | — |
| M ≤ 2 | GEMV | 4 output columns per program | 8 at M=1, 4 at M=2 | — | — |
| M ≤ 8 | Short pointer | 16 × 16 × 128 | 2 | 4 | — |
| M ≤ 16 | Descriptor raster | 16 × 32 × 256 | 2 | 3 | — |
| M ≤ 32 | Descriptor raster | 32 × 32 × 256 | 4 | 3 | — |
| M ≤ 64 | Descriptor raster | 64 × 64 × 128 | 4 | 4 | — |
| M ≤ 128 | Descriptor raster | 128 × 64 × 128 | 4 | 4 | — |
| M ≤ 192 | Descriptor raster | 64 × 64 × 128 | 4 | 3 | — |
| M ≤ 384 or 768 < M ≤ 1024 | Persistent | 128 × 128 × 64 | 4 + workers | 5 | 64 |
| M ≤ 768 | Persistent | 128 × 256 × 64 | 4 + workers | 4 | 128 |
| M > 1024 | Persistent | 128 × 256 × 64 | 4 + workers | 4 | 32 |

- Group-M size is 4 for both descriptor routes. Persistent roles are 4 epilogue warps and one worker warp each for the producer and MMA roles, with two accumulator slots. The shared layouts for the operand and output tiles follow their descriptors. Use the target profile's SM-count override of 148 locally. The confirmed seed queries the real device count; apply the override contract for local qualification.
- [ESTIMATE, seed live-set accounting] Persistent shared payload starts at 176, 224, and 200 KiB per CTA for the three rows in order. Each is FP16 bytes for both operand rings plus one output staging tile. Barrier payload adds approximately 112, 96, and 96 bytes respectively from the stage-ready, stage-release, accumulator-done and accumulator-release state, before padding and compiler allocations. Two accumulator slots account for 256, 512, and 512 TMEM columns. Shared-memory residency allows at most one such CTA per SM at these start points. The 224 KiB case has approximately 3 KiB left under the per-CTA opt-in limit before barriers and padding. Reject a starting configuration locally if any SM100 compiled-resource ceiling is exceeded or required opt-in is missing.

**D0.6 persistent seed signature** — [MEASURED, job 1795798875] The runner profiled the exact seed source identified by submission 106595 on locked GB300. The probe applied the 148-SM cap through the host property lookup and left the GPU source intact. Use this signature for persistent mechanism checks. The SOL-ExecBench board supplies the device-time baseline in §0. All three configurations launched 256 threads per CTA, used zero static shared bytes in NCU, and recorded zero local load and store sectors in all three samples per workload. The overlap floor is [ESTIMATE] 90% of the smallest seed tensor-active reading per workload, rounded down to two decimal places. It allows a 10% relative margin for the local check.

| Workload | Grid CTAs | Dynamic shared bytes / CTA | TMEM columns / CTA | `tensor_pct` measured range | `tensor_pct` floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| wl14 | 120 | 180,356 | 256 | 22.33–22.51% | 20.09% |
| wl18 | 80 | 229,476 | 512 | 23.30–23.82% | 20.97% |
| wl7 | 148 | 204,900 | 512 | 82.55–82.86% | 74.29% |

**D0.6 segment bounds** — [MEASURED, job 1795798875, `seed-sass-check.txt`; SM100 compile and `sm100-liveness-summary.txt` in job 1795798564] All three seed specializations cross-compiled for SM100 within the B200 ceilings and their decoded instructions matched the profiled SM103 specializations. The initial supply can prime up to 5, 4 and 4 K slices in the table's workload order. The epilogue reads up to 64, 128 and 32 FP32 words per lane in one strip, yielding up to 32, 64 and 16 packed FP16 words per lane. The bounds below are peak live non-accumulator 32-bit words per lane and peak uniform 32-bit words per warp, shown as lane / warp. The liveness reading charges conversion inputs at the conversion boundary conservatively. The disassembler's liveness mode required an analysis copy with a register-count metadata adjustment. The instruction stream was checked against the unmodified binary.

| Segment | wl14 | wl18 | wl7 |
| --- | ---: | ---: | ---: |
| Supply | 5 / 23 | 5 / 23 | 5 / 23 |
| MMA | 4 / 39 | 4 / 40 | 4 / 40 |
| Epilogue slot wait | 21 / 9 | 11 / 15 | 20 / 10 |
| Epilogue read and convert | 42 / 13 | 72 / 19 | 30 / 16 |
| Epilogue stage and issue | 41 / 13 | 70 / 19 | 28 / 16 |
| Epilogue final wait | 1 / 1 | 1 / 1 | 1 / 1 |

**Targeted launch probes** — [MEASURED, official 106738] these UUIDs had runtime errors. The shapes are from the card and the expected geometry is [ESTIMATE] from the seed tile grid. Counts describe logical tiles and the capped grid where applicable.

| Workload / M | UUID | Expected seed launch and check |
| --- | --- | --- |
| wl2 / 34 | `22298d10-a6b5-4f90-9130-11335cb6b6ec` | Raster 64 × 64 × 128, 80 CTAs. Check descriptor bounds and 34 valid rows in the M tile. |
| wl5 / 16 | `d27ef156-426c-4866-b670-55a7ae9d1d64` | Raster 16 × 32 × 256, 160 CTAs. Check the first descriptor specialization at its full-tile boundary. |
| wl6 / 172 | `f1f0557b-06ca-4d5d-ad0d-c8bb33cd708b` | Raster 64 × 64 × 128, 240 CTAs. Check the 3-stage specialization and the 44-row tail. |
| wl12 / 93 | `c7d685c6-bd5a-4198-9df4-b282fd976e02` | Raster 128 × 64 × 128, 80 CTAs. Check descriptor bounds and 93 valid rows in the M tile. |
| wl7 / 16294 | `a9e6fb35-fd26-4eb6-a963-42f5b0021d06` | Persistent 128 × 256 × 64, 2,560 logical tiles over 148 CTAs on B200 or with the local cap. Check operand and accumulator reuse through wraparound, the 38-row tail and final epilogue completion. |

For official score admission, compare the submitted file's SHA-256 with the B200 result and require 25/25 timed workloads. [MEASURED, official B200, `prior/B200_CAMPAIGN.json`] The seed recorded 25/25 at SOL 0.395232. The later export recorded 20/25 and has no full-coverage SOL.
