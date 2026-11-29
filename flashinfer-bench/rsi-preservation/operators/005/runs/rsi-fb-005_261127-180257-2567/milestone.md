# rsi-fb-005 milestone

## 0. Problem statement and target

target_ms: 0.0014135234
target_window: device

- **Operator:** FP16 destination-passing dense GEMM, `C = A @ B.T`, on the full card group in the Worked Example.
- **Timing reference:** SOL-ExecBench board baseline `T_b`, [MEASURED] 0.014949060133160351 ms geometric mean in the device window (`arch_baseline.json`, CUPTI kernel span). [ESTIMATE] The configured RSI stop threshold in the same window is about 0.09456× that reference. Use `window.toml` and the intact `eval/bench.py` and `eval/ncu_run.py` entry points.
- **Equivalence judge:** the SOL-ExecBench card verdict against the definition's eager matrix multiplication, with the card's inputs, tolerance and integrity checks.
- **Hardware:** official NVIDIA B200, SM100/SM100a. Local GB300 uses SM103 for execution. Apply `prior/HARDWARE.md` B200 CTA, SM, cluster, shared-memory, register, TMEM and HBM bounds in both environments. Reserve room for co-resident CTAs and account for native allocations alongside PyTorch. Use the device capability at runtime.
- **Official comparison:** use the confirmed B200 seed and the public leader in `prior/B200_CAMPAIGN.json`. Official SOL and device-window milliseconds are separate readings.

## 1. Problem contract (Math Spec)

- `A[M,K]` and `B[N,K]` are FP16 inputs. `B` is supplied with the reduction dimension last. The caller allocates FP16 `C[M,N]` and passes it to `run(A, B, C)` for in-place output.
- For every valid `(i,j)`, `C[i,j]` is the FP16 result of the dot product `sum_k A[i,k] * B[j,k]`. Preserve tensor layout and strides, the current stream, all valid rows including a partial final tile, and input contents. The card uses dense row-major tensors. Preserve the seed's handling of strided or misaligned buffers and empty rows.

## 2. Decision DAG + phase order

- **M0 → M0-gate:** `D0.1` is the root. Establish the seed-backed dispatch and full-workload coverage as the runnable foundation, then close the gate in a separate ledger row.
- **M0 schedule and residency check.** `D0.2 ⇐ D0.1` certifies the issue-order and live-set pair for the delivered routes at M0-gate.

## 3. Decision details

### D0.1 Seed dispatch and coverage [VERIFY: correctness]

- **Action:** Use the shipped seed as the control and deliver its shape- and layout-aware dispatch within the B200 launch envelope.
- **Purpose:** Preserve a complete, reproducible launch path for the full card and expose the previously failing workloads individually before any speed candidate is promoted.
- **Trigger condition:** Start when the lineage has no accepted dispatch and coverage decision. Smoke every workload through the public entry point and give the prior runtime-error cases in the Worked Example explicit SM100 build and synchronized launch checks.
- **Cost:** Carry the seed's existing native and Triton entry paths and pay for a compile and smoke record. The seed sizes persistent workers from the queried SM count. In the M0 delivery, cap that count with `FK_TARGET_SMS` when supplied and use the queried count otherwise. Check actual launch and compiled resource metadata against the B200 envelope before timing.
- **Depends on:** none (root).

- **Resource topology:** [ESTIMATE, seed source] Preserve one launch per nonempty call and FP32 accumulation with final FP16 output. Use a direct reduction for the single-row regime, intra-cluster split-K with in-kernel partial reduction for the compact regimes, descriptor-fed GEMM for the wider regimes, and the strided route for incompatible layouts. Only the largest regime uses persistent workers. Partial sums stay on chip and have no cross-kernel ABI. The intermediate consumption-path ledger has no MMA output consumed as a subsequent MMA operand.
- **Launch contract:** [ESTIMATE, seed source] The cluster route merges warp-private accumulators through CTA shared memory and exchanges FP32 partials through cluster shared memory before storing the output. Keep the receive obligation within the valid output tail. On the TMA routes, verify descriptor alignment and extents, store mode, and completion on the current stream. Check realized grid, block size, cluster dimensions, and static plus dynamic shared bytes where reported. A build failure, unsupported launch configuration, wrong route, or asynchronous launch error falsifies conformance. The route and launch parameters are in the Worked Example. Pipeline stage counts there are starting values.
- **Topology rulings:** [SYNC: none] for explicit cross-role streaming supply. The native cluster reduction exchanges partials among peers, and the Triton descriptor pipeline is compiler-managed. [GATHER: none] addresses are affine. [PHASE: none] there is no explicitly staggered pair of same-role consumer warpgroups.
- **Delivery:** Record the seed/source hash, target architecture and selected route by workload. For each priority case, check the actual exported specialization or native variant in an SM100-targeted build, keep the compile verdict and launch metadata, and run the production route with stream synchronization on local SM103. Use the exact-source official result for B200 execution. If a case fails, record workload ID, route, architecture and first compiler or CUDA error before changing the path.

### D0.2 Seed issue order and segmented live set [VERIFY: correctness]

- **Action:** Verify the issue order, wait targets and coexisting fragments of the D0.1 routes against the shipped seed as one contract.
- **Purpose:** Preserve the window for useful work between issue and wait, and bound the live state required to use that window.
- **Trigger condition:** Once the D0.1 dispatch can execute, capture the realized specialization of each route, including both strided load classes and the valid-tail cluster reduction. Compare the fill, steady state and drain against the measured Worked Example. [ESTIMATE] If a route misses the pair within the B200 envelope, a different wait-target and live-set pairing is a candidate for a later priced D0.1 review.
- **Cost:** A locked GB300 launch probe, an SM100 build check and explicit issue-order and liveness reports. Account for the shared operand slots and TMEM accumulator where present. For a live-set overrun, first shorten address and predicate lifetimes, then retire each source fragment at its final load, pack or store. A residual spill or overrun falsifies the pair. Keep the observed wait targets during these checks.
- **Depends on:** ⇐ D0.1.

- **Descriptor GEMM.** A ready wait acquires the current K tile from an earlier supply beat or the prologue. Issue the current MMA chain, retire the previous K tile's chain before reusing its operand slot, and perform the refill handshake, descriptor arithmetic and later A/B transfers while the current chain can still be in flight. The final MMA wait targets the last K tile of this output tile before TMEM readback. TMEM initialization and readback waits target the current output tile. The descriptor-store route waits for the prior output store before reusing the store staging buffer, with the first such wait vacuous. The current store's issue-to-drain window covers store commit and exit bookkeeping. The masked-store route has N/A for descriptor-store waits. Cross-output MMA overlap and WGMMA wait depth are N/A. Fill holds the preloaded A/B pairs in shared memory. In steady state the previous and current operand pairs coexist with younger supply pairs until the retired slot is refilled. Drain retains the remaining operand pairs through their completion. Across these segments the FP32 accumulator lives in TMEM, and GPRs hold descriptor, indexing and barrier state. In the epilogue, only the unconverted portion of the current FP32 readback may coexist with the packed output and store bookkeeping. Retire each FP32 fragment as it is converted.
- **Cluster split-K.** Synchronous warp MMA finishes for the current output tile before the captured cluster arrival. Warp-private accumulator stores and CTA rendezvous can run between that arrival and its cluster wait, which targets the same output tile. The CTA rendezvous publishes that tile's warp partials. The peer wait acquires the current tile's owner group after the asynchronous partial sends. In the valid-tail route, keep the owner's local FP32 contribution live across the peer wait and count only valid incoming groups. During compute, packed inputs and index state coexist with the warp accumulators. During exchange, retire those inputs and keep only the reduction fragments, ownership/address state and any local owner contribution. Convert after reduction and retire each FP32 group as it is packed. Async MMA waits and cross-tile pre-warm are N/A.
- **Direct reduction and strided GEMM.** The direct route can have multiple current-output weight loads outstanding alongside the shared input fragment, address state and FP32 dot partials. Its CTA wait targets the current outputs' warp sums from the same launch. The strided route uses synchronous warp MMA and shared layout handoffs for the current K tile. The profiled vectorizable specialization carries later weight fragments across rounds while computing the current tile. The profiled unaligned specialization loads the current operands each round. Shared barriers protect the prior scratch users before overwrite, publish current operands before warp MMA, and protect the current output's epilogue exchange. Live fragments are the staged operands for the realized load class, the current MMA operand fragments and accumulator, and the address and mask state. End the FP32 lifetime fragment by fragment at final conversion. Async MMA completion waits are N/A on both routes. The empty route has N/A for all issue, wait and live-set entries.
- **Expressibility.** [EXPR: A=num_stages; B=ttng.wait_barrier + ttng.tc_gen5_mma {is_async}; C=-] The launch keyword exposes stage count. The lowered barrier operands and loop-carried phases identify the ready and retirement targets. The Worked Example records both readings. Verify the supply axis itself with a probe that reports the fill, waits and refill on consecutive K beats, and reports the peak live set for the same segments. Include compiler allocation reports and spill evidence. Use the tensor-active floor as a separate overlap backstop.

### M0 Gate

- [ ] **Whole-machine smoke certificate.** Before filing `M0-gate`, obtain a GPU probe verdict that all workloads lower and launch to completion at their real shapes, including the priority cases. Use `PROBE PASS max_diff=n/a` for this non-numerical contract.
- [ ] **Architecture conformance.** [VERIFY: correctness] Require a passing compile and launch probe covering the seed dispatch and B200 envelope, with recorded SM100-targeted builds for the priority cases and recorded SM103 launches in the local runner. Any dispatch, resource or completion failure keeps the gate open.
- [ ] **Mechanism-verification line.** [VERIFY: correctness] The per-workload route/build/launch probe must affirm every expected priority route and complete every corresponding launch, with zero launch failures as in the official seed [MEASURED, submission 106581]. Use probe and compiler metadata for dispatch conformance since this run has no NCU baseline. A successful aggregate timing alone cannot close this line.
- [ ] **Mechanism-verification line for D0.2.** [VERIFY: correctness] Require a probe PASS for the paired wait-target and live-set checks on the exercised routes, with runtime N/A rulings as specified in D0.2. [VERIFY: ncu-derived] In the locked local seed comparison, require the TMA routes to meet the Worked Example's lower bounds on `tensor_pct` and both local spill-sector counts to match the seed's zero. A wrong wait target, over-budget segment or nonzero spill falsifies the pair. Barrier stall share is advisory.
- [ ] **Correctness and coverage.** [VERIFY: correctness] Obtain the card's full-group correctness and integrity PASS on the delivery tree. Record the same group's valid device-window timing against the §0 reference. M0 uses these timings as a baseline reading, with acceptance based on correctness, architecture and mechanism coverage.

**Official promotion prerequisite.** Before replacing the control, require a correct timed result on every official B200 workload for the exact candidate source hash and compare its SOL with the confirmed best. The archived seed verdict applies to the matching source hash. The coordinator handles official evaluation, while `M0-gate` records the local full-card verdict.

**Four-state ruling**

- **PASS** records one line with the observation and its [MEASURED, job or submission] source.
- **DEFERRED** requires a measured reference in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving gate with its falsification check. Correctness and structural completion stay with M0. With no receiving gate in this graph, settle applicable lines at M0.
- **INFEASIBLE** requires the metric-by-metric comparison and stop rule in §6.
- **N/A** removes a line only when the workload proves structurally inapplicable at runtime.

## 4. Known dead ends

- No student delivery has been measured. The prior grader runtime errors in the Worked Example are launch checks to run, with their cause unresolved.

## 5. Global correctness / performance gate

- Require a full `eval/bench.py` card PASS with integrity enabled. The configured SOL judge bounds are [ESTIMATE, card thresholds] absolute tolerance `1e-2`, relative tolerance `1e-2`, and matched ratio `≥ 0.99`, using `abs(C - C_ref) ≤ atol + rtol * abs(C_ref)` for the element match. Keep the card's sanity checks.
- Use the configured device window and the geometric mean across every workload. Missing timing, missing workload, invalid device reading, or a failed integrity check blocks acceptance. Compare the whole-group reading with the archived reference on the same workload set and window.
- Use official B200 SOL and the workload verdicts to rank and promote candidates. Keep the strongest fully timed B200 artifact available. Use GB300 measurements for local correctness, compilation and launch diagnosis.

## 6. Rules

- Choose commit granularity freely. Substeps get build self-checks in the pre-green phase and may be recorded NEUTRAL. File `M0-gate` separately. Measure each post-green delivery once and label readings with their source. An unchanged tree can reuse its own prior KEEP reading.
- Keep the measured performance watermark. Bundle records name their composite decision IDs and shared budgets or knobs. Attribute an aggregate revert to the bundle and unbundle to isolate failures. Mount new high-risk mechanisms individually and smoke after each mount. If the same bundle FAILs twice, unbundle before retrying.
- Record measured readings as [MEASURED, job or submission] and unverified expectations as [ESTIMATE] with the basis. Freeze the M0 signature and resource topology at acceptance.
- Allowed sources are the shipped card, its `prior/` seed and provenance, `hw_kb/triton/sm100/`, and public documentation subject to license. The existing `kernel.py` is the control. The seed source carries an Apache-2.0 SPDX notice. Preserve attribution and verify rights before incorporating other code. Oracle/private reference implementation sources and sealed reference payloads are forbidden. Keep public code out of the milestone, KB and probes. Reject copied implementation bodies and harness or input tampering.
- Before declaring INFEASIBLE, compare every missed metric against the reference and establish a blocked reachability counter-proof. A reference that meets the condition in the same envelope rules out INFEASIBLE for that line. The meta diagnosis `cause_class: INFEASIBLE` is the stop signal once the floor exceeds the configured target by the policy margin.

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

- **Card group** (`eval/leaderboard/problem.json`): FP16, `N=256`, `K=7168`. `wl0` through `wl16` in card order have `M` equal to 1, 32, 80, 901, 16, 15, 14, 4, 14104, 11948, 63, 58, 57, 56, 55, 54, 53.
- **Official control:** [MEASURED, submission 106581] 17/17 timed at 0.669531 SOL. Source SHA-256 `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51` matches the shipped `kernel.py` and `prior/submission.py`. [MEASURED, campaign record] Public leader 0.915728 SOL is the official campaign target.
- **Priority cases:** [MEASURED, submission 107156] 14/17 timed, with `RUNTIME_ERROR` on `wl16` (`M=53`), `wl13` (`M=56`), and `wl3` (`M=901`). [MEASURED, submission 106678] 13/17 timed, including a failure on `wl3`. The campaign record lacks the failed revision's source and detailed error.
- **Priority launch expectations** [ESTIMATE, derived from seed source]. For `wl16` and `wl13`, check the clustered split-K route, partial row tile and peer reduction with a CTA grid of `(112, 2, 1)`, 256 threads per CTA, a 7-CTA cluster, and 24,576 bytes of requested dynamic shared memory per CTA. For `wl3`, check the nonpersistent TMA route, descriptor load and store, and partial row tile with a grid of 116 CTAs and 128 threads per CTA. Check static and total shared memory from available resource reports.
- **Dispatch configuration** [ESTIMATE, transcribed from seed source for probe verification]. Evaluate rows in order. The numbers are requested launch values, with compiler resource allocation read back separately.

| Predicate | Seed route | Launch configuration |
|---|---|---|
| `M=0` | Empty result | No launch |
| Any input or output is noncontiguous or fails 32-byte alignment | Strided Triton GEMM | 32×32×64 tile, 4 warps, 3 starting stages |
| `M=1` | Native direct GEMV | 128 CTAs, 448 threads per CTA |
| `M≤8` | Cluster split-K, swapped operands | 8×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤16` | Cluster split-K | 16×8 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤32` | Cluster split-K | 16×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤64` | Cluster split-K, valid-tail peer reduction | 32×16 output tile, 7 CTAs per cluster, 8 warps per CTA |
| `M≤128` | Cluster split-K | 32×32 output tile, 8 CTAs per cluster, 7 warps per CTA |
| `M≤1024` | Nonpersistent TMA GEMM, swapped operands, descriptor store | 32×64×128 tile, 4 warps, 4 starting stages |
| Larger `M` | Persistent TMA GEMM, masked output store | 128×256×64 tile, 4 warps, 4 starting stages, at most 148 workers with the local B200 cap |

- **D0.2 witness.** [MEASURED, locked GB300 seed capture 16:52 and 16:58 UTC, seed SHA-256 above] The synchronized seed route probes passed. The `num_stages` reading from compiled metadata was 4 on both descriptor routes and 3 on both strided load classes. The descriptor lowerings show `ttng.wait_barrier` and `ttng.tc_gen5_mma {is_async}`: prefill K tiles 0–2, acquire and issue MMA for tile 0, then issue the load of tile 3. On a steady beat for K tile `q`, acquire its load from `q−3` or the prologue, issue its MMA, wait for MMA `q−1` from the previous beat, then refill that freed slot with `q+3` if in range. The vectorizable strided specialization preloads two B tiles and its compiler schedule carries the next B fragment across the back edge. The unaligned specialization has zero pre-warm beats. Native routes use zero cross-tile pre-warm beats. [Seed capture](/tmp/rsi-seed-topology.PyV7KzqT/job.log), [alignment capture](/tmp/rsi-seed-topology.PyV7KzqT/alignment.log).
- **D0.2 segment caps** [MEASURED, `nvdisasm` live-range reads from the same SM103 cubins]. Values are ceilings in live 32-bit per-thread GPR words, excluding the uniform and predicate files. Where the live-range output does not isolate all accumulator words, charge the full segment peak as a conservative non-accumulator bound. In the TMA epilogue caps, subtract only still-live, unconverted TMEM readback values with traceable definitions. The probe reports both the total live peak and the non-accumulator bound by segment, with B200 allocation limits checked separately.

| Captured route or tile | Segment order for the live-set bill | Non-accumulator caps in segment order |
|---|---|---|
| Direct GEMV | Vector load and dot / warp shuffle and partial store / CTA reduction and pack | 32 / 10 / 15 |
| Cluster 8×16 swapped | Packed inputs and MMA / cluster arrival to wait / CTA-partial sum and peer send / owner wait, reduce and pack | 56 / 11 / 37 / 31 |
| Cluster 16×8 | Same cluster segments | 54 / 8 / 36 / 31 |
| Cluster 16×16 | Same cluster segments | 75 / 15 / 37 / 31 |
| Cluster 32×16 valid tail | Same cluster segments, including live local owner sum | 112 / 38 / 43 / 38 |
| Cluster 32×32 | Same cluster segments | 121 / 37 / 37 / 41 |
| Strided vectorizable | Load and first scratch handoff / layout exchange / warp MMA and weight lookahead / output exchange and pack | 57 / 51 / 57 / 19 |
| Strided unaligned | Load and first scratch handoff / layout exchange / warp MMA / output exchange and pack | 143 / 143 / 131 / 24 |
| Nonpersistent TMA | Fill and K pipeline through drain / TMEM readback, pack and store | 19 / 25 |
| Persistent TMA | Fill and K pipeline through drain / TMEM readback, pack and store | 17 / 150 |

- **D0.2 cross-target resources.** [MEASURED, offline SM100a builds and locked SM103 captures] The descriptor schedules agree on wait targets. The nonpersistent and persistent variants use 102,448 and 196,656 dynamic shared bytes per CTA and 32 and 256 TMEM columns, respectively. [ESTIMATE, B200 resource bound] Rounded register allocation and shared-memory use allow at most two nonpersistent CTAs or one persistent CTA per SM. [MEASURED, SM103 live ranges] The epilogue peaks are 31 and 217 live GPR words, respectively, before removing the traceable FP32 readback values for the non-accumulator bounds above.
- **D0.2 overlap backstop.** [MEASURED, locked GB300 seed NCU capture 16:52 UTC] `tensor_pct` was 12.67% on `wl3`, 39.19% on `wl8` and 34.31% on `wl9`, with zero local load and store sectors on all profiled routes. [ESTIMATE] Use local floors of 10%, 31% and 27% respectively, approximately four-fifths of the corresponding seed readings. Use the same metric, device and clock conditions. The floors flag a lost overlap window. Official B200 comparison remains on the full card's SOL.
