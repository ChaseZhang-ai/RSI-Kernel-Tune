# rsi-fb-005 milestone

## 0. Problem statement and target

target_ms: 0.0014135234
target_window: device

- **Operator** — FP16 destination-passing dense GEMM over the full card group in the Worked Example.
- **Timing reference** — SOL-ExecBench board baseline `T_b`, [MEASURED, arch_baseline.json] 0.014949060133160351 ms geometric mean in the device window (CUPTI kernel span). [ESTIMATE, card] The configured device-window target is the geometric mean of the card's `T_SOL` values, about 0.09456× the board baseline. Use `window.toml` and the frozen card entry points.
- **Equivalence judge** — The SOL-ExecBench card verdict against the definition's eager matrix multiplication, using the card's inputs, tolerances and integrity checks.
- **Hardware** — Official B200 uses SM100/SM100a. Local GB300 runs the production path on SM103. Apply the B200 hardware limits in `prior/HARDWARE.md` to both environments, accounting for concurrent CTAs and allocations outside PyTorch.
- **Official comparison** — Use official B200 SOL and full workload coverage to compare candidates against the best and the public leader in `prior/B200_CAMPAIGN.json`. The official SOL and the device-window threshold are separate measurements.

## 1. Problem contract (Math Spec)

- FP16 inputs `A[M,K]` and `B[N,K]` have the reduction dimension last. The caller allocates FP16 `C[M,N]` and passes it to `run(A, B, C)` for in-place output.
- For each valid output coordinate `(i,j)`, `C[i,j]` is the FP16 result of `sum_k A[i,k] * B[j,k]`. Preserve input contents, the current CUDA stream, tensor strides and all valid rows including a partial final tile. Preserve the control's handling of strided or misaligned buffers and empty rows.

## 2. Decision DAG + phase order

- **M0** — `D0.1` establishes the seed-backed dispatch and full workload coverage. `D0.2` certifies the pipelines of that seed, then `M0-gate` closes in a separate ledger row.

## 3. Decision details

### D0.1 Seed dispatch and coverage [VERIFY: correctness]

- **Action:** Deliver the shipped, byte-identical B200 seed as the M0 control, with its shape- and layout-aware dispatch through the public entry point.
- **Purpose:** Establish full-card runnable coverage and distinguish export/build failures from launch or completion failures in the clustered routes flagged by the official grader.
- **Trigger condition:** The lineage lacks an accepted seed dispatch and coverage decision. Use the latest official coverage misses in the Worked Example to prioritize per-workload checks before the full-card gate.
- **Cost:** Carry the seed's native and Triton routes and record a full smoke, explicit cross-target builds and synchronized launch evidence. Check actual CTA, cluster, shared-memory, register, TMEM and workspace use against the B200 envelope before timing. Check the control's realized persistent worker counts against the effective scheduling cap. For any changed source, apply the positive `FK_TARGET_SMS` override clamped to the queried SM count when sizing persistent or per-SM resources, and use the queried count when the override is absent.
- **Depends on:** none (root).

- **Algorithm and topology contract** — [ESTIMATE, seed source] Preserve a single device launch per nonempty call, FP32 accumulation and final FP16 storage. The single-row route reduces directly. Compact routes split K within a CTA cluster and reduce on chip with no cross-kernel intermediate. The wider routes use descriptor-fed GEMM, with persistent workers and masked stores in the largest regime. Incompatible layouts use the strided route. The Worked Example records route, tile and launch values, with pipeline stage counts as tunable starting values.
- **On-chip handoff** — [ESTIMATE, seed source] The native cluster route publishes warp-private partials through CTA shared memory and exchanges FP32 partials through cluster shared memory. The valid-tail route receives only valid groups and retains the owner's local partial through reduction. Descriptor routes stage operands in shared memory and hold FP32 accumulators in TMEM through K reduction. No MMA accumulator is reused as a later MMA's A or B operand.
- **Topology rulings** — [SYNC: none] for explicit cross-role streaming supply. Native cluster exchanges are peer reductions and the descriptor pipeline is compiler-managed. [GATHER: none] for affine operand addresses. [PHASE: none] for explicit staggering of same-role consumer warpgroups.
- **Delivery evidence** — Record the exported source hash and selected production route per workload. Build the affected native variants from the exact exported source for SM100a and record the target and named-symbol results. Keep this compile-only check external to the exported source and use the runtime-selected SM103 build for local execution. For each clustered regression in the Worked Example, run the production entry point at its card shape in the locked runner, synchronize the current stream after the call, and record the route, grid, block, cluster dimensions, shared-memory request, and launch and completion status. Run the full-card smoke as well. On failure record the workload UUID, route, build target and first compiler or CUDA error before changing the path.

### D0.2 Seed pipeline issue order and live-set budget [VERIFY: correctness]

- **Action:** Certify the seed's paired issue-order and segmented non-accumulator live-set contract for the pipelined dispatch routes at their starting configurations.
- **Purpose:** Preserve the work that runs while a copy or MMA chain is in flight and bound the register pressure created by that overlap.
- **Trigger condition:** D0.1 has delivered the seed and the applicable pipeline has no paired schedule and live-set certificate. Match the compiled specialization to the route actually launched.
- **Cost:** Audit both target builds and collect a route-specific GPU probe. Descriptors, addresses, phase state and packed outputs coexist with accumulators. [ESTIMATE] If the probe detects spills, first rematerialize addresses and masks closer to use, then consume packed outputs closer to their stores while preserving the measured overlap. Price a source change before reopening D0.1. Persistent spills or loss of the overlap window falsify the candidate repair.
- **Depends on:** ⇐ D0.1.

- **Wait and residency contract** — [MEASURED, seed SM100/SM103 disassembly and live ranges] The descriptor pipeline pre-warms its input ring. Its readiness wait targets a previously issued operand pair. Refill and phase/index work run while the newly committed MMA chain is in flight. Retirement waits on the older chain before reusing its slot. The terminal wait targets the final commit of the current output tile before reading the TMEM accumulator. The Worked Example records tile offsets and live sets together. Pipeline depth remains a starting value.
- **Other pipelined specializations** — [MEASURED, seed SM100/SM103 disassembly and live ranges] In the staged strided specialization, prepare masked A while the previously issued B copy is outstanding and refill B near the tail of the current HMMA chain. In the wide native cluster specialization, issue the second unrolled K beat's loads during the first beat's HMMA chain. Operand consumption follows the loaded-register dependencies. The cluster wait targets peer partials of the same output tile.
- **Lifetime endpoint** — [MEASURED, seed SM100/SM103 disassembly and live ranges] Packing ends each consumed FP32 fragment's live range. Unconverted fragments and packed results may coexist during conversion. The descriptor-store route drains reads of its shared store buffer before reuse and drains the current store before returning.
- **Delivery evidence** — Record the actual route and cubin hash for both targets. Audit the prologue, tile and phase mapping, instruction dependencies and per-segment register liveness against the Worked Example. Attach the disassembly analysis as report evidence. On the locked runner, verify synchronized completion and output correctness through the production entry point for those same specializations. Issue a probe PASS only when both halves of the contract and the output have been checked.

### M0 Gate

- [ ] **Whole-machine smoke certificate.** Obtain a GPU smoke probe that all card workloads lower at their real shapes and complete execution through the production entry point. Record the non-numerical certificate as `PROBE PASS max_diff=n/a`.
- [ ] **Architecture conformance.** [VERIFY: correctness] Record the seed hash match, SM100a compilation of each affected native variant, synchronized local SM103 execution and B200 resource conformance. Any build, route, resource or completion failure keeps the gate open.
- [ ] **Mechanism-verification line.** [VERIFY: correctness] Use the per-workload build and launch probe to verify that each priority workload actually exercises its expected clustered route in the Worked Example and completes with zero launch failures, matching the control's coverage [MEASURED, submission 106581]. This run has no reference NCU signature, so use the realized route and launch parameters plus synchronized completion as the observable dispatch evidence.
- [ ] **Pipeline mechanism verification.** [VERIFY: correctness] Require the D0.2 route-specific GPU probe verdict for the paired contract. The probe must check the seed's wait targets and overlap for the actual specialization and run that specialization to a correct synchronized result. A missing overlap window, a wait on the wrong tile, or a segment over budget keeps the gate open. Cite the compiled evidence in the probe report.
- [ ] **Pipeline activity backstop.** [VERIFY: ncu-direct] Use a route-targeted NCU probe on the locked GB300 runner and require `tensor_pct` at or above the per-specialization floors in the Worked Example. The floors allow ordinary sampling variation and flag gross loss of tensor-pipe activity. Use the paired probe to resolve the wait order and live sets.
- [ ] **Correctness and timing.** Require the full card's correctness and integrity PASS and record valid device-window timing across the whole group against the measured §0 reference. The timing records a baseline for subsequent comparisons. M0 acceptance is governed by correctness, architecture and mechanism coverage.

**Official promotion prerequisite** — Keep the confirmed B200 control available. Before replacing it, require a correct timed result on every official B200 workload for the exact exported candidate hash, then compare its full-card SOL with the confirmed best. The archived official verdict applies to the matching seed hash. The coordinator handles official evaluation.

**Four-state ruling**

- **PASS** records one line with the observation and its [MEASURED, job or submission] source.
- **DEFERRED** requires a measured reference within the same resource envelope, measured local nonresponse and a mechanism explanation, and a named receiving milestone with a falsification check. Settle applicable lines at M0 while it is the last gate.
- **INFEASIBLE** requires the metric-by-metric comparison and stop rule in §6.
- **N/A** removes a line only when the workload proves structurally inapplicable at runtime.

## 4. Known dead ends

- [MEASURED, official campaign] The previous D0.1 source in submission 107447 lost coverage on the clustered routes listed in the Worked Example. Submission 107156 also failed on the valid-tail pair. The grader supplied empty error details. Use the first failing build or synchronized launch observation to localize the defect.

## 5. Global correctness / performance gate

- Require a full `eval/bench.py` card PASS with integrity enabled. [ESTIMATE, configured SOL judge bounds] The element match uses `abs(C - C_ref) ≤ atol + rtol * abs(C_ref)`, with absolute and relative tolerances of `1e-2` and a required matched ratio of `0.99`. Preserve the card's sanity checks.
- Use the device window and the geometric mean over every workload for the comparison with the §0 reference. Missing workloads, invalid timing and integrity failures block acceptance.
- Use full-card official B200 results to rank candidates. Use local GB300 for correctness, compilation and launch diagnosis.

## 6. Rules

- Choose delivery granularity freely. Record pre-green build deliveries as NEUTRAL and file `M0-gate` on its own. Measure each post-green delivery once and label its source. A notes-only row can reuse the current tree's existing KEEP reading.
- Record bundle decision IDs and shared budgets or knobs. Attribute a bundle revert to the bundle. Mount new high-risk runtime mechanisms individually and smoke after each mount. If the same multi-decision bundle FAILs twice, unbundle before retrying.
- Label observations [MEASURED, job or submission] and expectations [ESTIMATE] with their basis. Freeze the M0 signature and resource topology at acceptance. Treat pipeline stage counts as tunable starting values.
- Read the shipped card, `prior/` seed and provenance, `hw_kb/triton/sm100/` and public documentation subject to license. The initialized `kernel.py` is the control and carries an Apache-2.0 SPDX notice. Preserve attribution and verify rights before incorporating other code. Oracle/private implementations and sealed reference payloads are outside the read set. Reject copied implementation bodies, public code copied into milestones, KB entries or probes, and harness or input tampering.
- Establish a blocked reachability counter-proof and compare each missed metric against the reference before declaring INFEASIBLE. A reference that meets the condition in the same envelope rules out INFEASIBLE for that line. The stop signal is `cause_class: INFEASIBLE` in the meta diagnosis once the optimized floor exceeds the target by the policy margin.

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

- **Card group** — [MEASURED, card metadata] FP16, `N=256`, `K=7168`. In card order `wl0` through `wl16` have `M` equal to 1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53.
- **Official control** — [MEASURED, submission 106581] 17/17 timed at 0.669531 SOL. SHA-256 `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51` matches both `kernel.py` and `prior/submission.py`. [MEASURED, campaign record] The current public leader and official SOL target is 0.915728.
- **Clustered regression cases** — [MEASURED, submission 107447] 12/17 timed. Every case below returned `RUNTIME_ERROR` with empty detail. [MEASURED, submission 107156] 14/17 timed, including the same failures on `wl13` and `wl16`. The routes and requested launch values below are [ESTIMATE, seed source]. All five use 256 threads per CTA and a 7-CTA cluster along grid X.

| Card workload | UUID | M | Expected native route | CTA grid | Dynamic shared memory per CTA |
|---|---|---:|---|---|---:|
| wl7 | `836551f9-5866-4fca-b5f7-881bc393ea80` | 4 | 8×16 swapped split-K | (112, 1, 1) | 6,144 B |
| wl6 | `3c3312fb-b5c2-41f0-b455-9d03ef097fdc` | 14 | 16×8 split-K | (224, 1, 1) | 8,192 B |
| wl5 | `8c643a08-3789-4433-b00c-89485a14e9fa` | 15 | 16×8 split-K | (224, 1, 1) | 8,192 B |
| wl16 | `4ea43e93-2ac1-4c57-a3f1-699a4764808f` | 53 | 32×16 valid-tail peer reduction | (112, 2, 1) | 24,576 B |
| wl13 | `4582d127-a98f-47f9-9003-b6dfdc82bd99` | 56 | 32×16 valid-tail peer reduction | (112, 2, 1) | 24,576 B |

- **Dispatch configuration** — [ESTIMATE, seed source] Apply predicates in order. These are requested launch values. Read compiled resource allocations separately.

| Predicate | Seed route | Requested launch values |
|---|---|---|
| `M=0` | Empty output | No launch |
| Any input or output is noncontiguous or fails 32-byte alignment | Strided Triton GEMM | 32×32×64 tile, 4 warps, 3 starting stages |
| `M=1` | Native direct reduction | 128 CTAs, 448 threads per CTA |
| `M≤8` | Cluster split-K, swapped operands | 8×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤16` | Cluster split-K | 16×8 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤32` | Cluster split-K | 16×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤64` | Cluster split-K, valid-tail peer reduction | 32×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤128` | Cluster split-K | 32×32 output tile, 8 CTAs per cluster, 7 warps per CTA |
| `M≤1024` | Nonpersistent TMA GEMM, swapped operands and descriptor store | 32×64×128 tile, 4 warps, 4 starting stages |
| Larger `M` | Persistent TMA GEMM, masked store | 128×256×64 tile, 4 warps, 4 starting stages |

- **Local scheduling bound** — [ESTIMATE, seed tile count and B200 cap] The two persistent card workloads, `wl8` and `wl9`, request 111 and 94 workers respectively, within the local B200 limit of 148 with the supplied override. Verify the effective cap and realized grid before running the control. The persistent-worker policy applies to this route and does not alter the clustered launches.

- **D0.2 paired pipeline evidence** — [MEASURED, seed SM100 offline builds and SM103 launch cubins from the locked GB300 seed probe, 2026-11-27] Caps are peaks in live 32-bit lane GPR words per thread. Deduct only live FP32 accumulators identified by dataflow, including unconverted readback. Charge packed outputs and overwritten words that carry a non-accumulator value at the boundary. Uniform descriptors and predicates use separate register files. TMA cap pairs are in descriptor-store / persistent order. Index K tiles within the current output tile.

| Route and segment | Issue order, overlap and wait target | Fragments that coexist | Non-accumulator GPR cap |
|---|---|---|---:|
| TMA prefill and first issue | Issue copies for K tiles 0, 1 and 2 before the first readiness wait. Wait on the prologue copy of tile 0, then commit MMA 0. | Shared A/B stages, coordinates, descriptors, phase state and the TMEM accumulator. | 16 / 15 |
| TMA first refill | Issue tile 3 into the remaining slot while MMA 0 is in flight. | Ready and pending shared A/B stages, slot/address state, the MMA 0 completion token and the TMEM accumulator. | 18 / 17 |
| TMA steady consume | Round i waits for the TMA arrival of tile i. Tiles 1 and 2 come from the prologue, tile 3 from the first refill, and later tiles from round i−3. Commit MMA i before waiting for MMA i−1. | Shared operands, current descriptors, old and new completion tokens, coordinates, phase state and the TMEM accumulator. | 18 / 17 |
| TMA steady retire and refill | Wait for MMA i−1 from the preceding round, then refill the retired slot with tile i+3 while MMA i is in flight. Predicate refill by the K bound. | Current and future shared A/B stages, refill address and phase state, the current completion token and the TMEM accumulator. | 18 / 17 |
| TMA final drain | Wait for the final MMA committed in the last round before TMEM readback. | Last completion token, output coordinates and the TMEM accumulator. | 16 / 15 |
| TMA readback and conversion | Descriptor store consumes a 16-word FP32 readback per lane. Persistent readback issues four 64-word loads, interleaved with packing. | Unconverted FP32, packed FP16 and output addressing state. | 23 / 138 |
| TMA output | Descriptor store waits for any prior output tile's bulk-store buffer read before reusing the buffer and drains the current tile's bulk store before exit. Persistent output exchanges the packed layout through shared memory before masked global stores. | Packed FP16, layout/address state and store bookkeeping. | 23 / 150 |
| Strided fallback prefill | Commit the B copy groups for tiles 0 and 1 before loop entry. | B stages, pointer increments, addresses and initialized accumulator fragments. | 35 |
| Strided fallback consume | Prepare masked A for tile i while B is outstanding. Wait on B tile i from the prologue or round i−2 before reading its shared stage. The newer B group may remain outstanding. | FP32 accumulator, current A/B fragments, ring state and loop addresses. | 36 |
| Strided fallback refill | After the final shared B read for tile i, issue the in-range B tile i+2 near the tail of HMMA i and commit the refill. | Remaining current HMMA operands, accumulator fragments, refill address and slot state. | 35 |
| Strided fallback drain, pack and store | Drain remaining B copies after the last K tile. Pack the final accumulators and store the result. | Drain holds accumulator and addresses. Pack holds remaining FP32 and packed FP16. Store holds packed FP16, layout and indices. | 10 / 12 / 19 |
| Wide native cluster prefill | Issue the first of two unrolled K beats before its first HMMA. | First-beat packed operands, addresses and row predicates. | 86 |
| Wide native cluster overlap | Issue second-beat loads during the first beat's HMMA chain. Each consumer waits through the scoreboard dependency on its own beat's loaded registers. | Remaining first-beat operands, incoming second-beat operands, FP32 warp accumulators and addresses. | 93 |
| Wide native cluster drain | Publish FP32 warp partials after the second beat. The CTA barrier hands them to the reduction for this output tile. | Final warp accumulators, shared-store addresses and cluster bookkeeping. | 6 |

- **Pipeline applicability** — [MEASURED, seed disassembly and job 1795807862] Descriptor store is `wl3`, persistent is `wl8` and `wl9`, and the wide cluster is `wl2`. Both descriptor routes use four A/B slots and two MMA completion slots. The staged fallback reading uses `M=15`, offset A and transposed C, with two B slots. Match fallback evidence to the realized layout specialization. The other native cluster specializations load both unrolled beats before their first HMMA.
- **Pipeline activity** — [MEASURED, locked GB300 seed probe, 2026-11-27] `tensor_pct` was 8.41% for `wl2`, 14.42% for `wl3`, 49.30% for `wl8`, 40.50% for `wl9` and 0.32% for the staged fallback. All five launches recorded zero local load and store sectors. [ESTIMATE, 85% of each paired seed reading rounded down] The respective floors are 7.14%, 12.25%, 41.90%, 34.42% and 0.27%.
