# rsi-fb-005 milestone

## 0. Problem statement and target

- Compute the card's FP16 gate GEMM with varying row count and fixed weight dimensions. The full workload group and seed routes are in the Worked Example. [Workload card](eval/leaderboard/problem.json)
- The definition's eager `torch.matmul(A, B.T)` is the correctness judge. The board's scoring baseline `T_b` is the timing reference. [MEASURED] Its group device-time geomean is 0.014949060133160351 ms. The run's equivalence threshold corresponds to [ESTIMATE] about 10.57574× that baseline's throughput. [Architecture baseline](arch_baseline.json)
- Grade on B200 SM100/SM100a. Use GB300 with the B200 resource envelope for local builds and launch checks. Deployment derives the architecture from the active device. The hardware policy supplies the resource ceilings and scheduling override. [Hardware policy](prior/HARDWARE.md)
- The timing threshold applies to the card's geometric mean of single-call CUPTI kernel spans with cold L2. [MEASURED] The campaign leader is at SOL 0.915728. Compare candidates on official B200 with full coverage. [Timing contract](window.toml) · [Campaign record](prior/B200_CAMPAIGN.json)

target_ms: 0.0014135234
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical layout | Dtype | Role |
|---|---|---|---|
| `A` | `[M, K]`, one row per token | FP16 | Input |
| `B` | `[N, K]`, one row per output channel | FP16 | Input |
| `C` | `[M, N]`, one row per token | FP16 | Caller-provided output |

- For every valid `m, n`, the mathematical result is `C[m,n] = sum_k A[m,k] * B[n,k]`, returned at the output dtype and judged against the definition reference.
- Preserve the destination-passing `run(A, B, C)` entry point and input tensors. Honor the supplied strides on the seed's strided route. An empty output has no elements to write.

## 2. Decision DAG + phase order

| Phase | Decision | Gate |
|---|---|---|
| M0 | D0.1 anchors dispatch and workload coverage to the confirmed B200 seed | M0-gate |
| M0 | D0.2 verifies the write and read families of the seed's shared-memory exchanges | M0-gate |

## 3. Decision details

### D0.1 Confirmed seed dispatch and workload coverage

- **Action** — Anchor the runnable dispatch to the hash-verified official seed, preserving its layout guard, per-regime routes, single-kernel output ownership, and FP32 accumulation through the final FP16 write. Keep the byte-exact seed as the replay control. [VERIFY: correctness] [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)
- **Purpose** — Establish the first runnable M0 checkpoint and identify the first failing stage on the workloads that the strongest incomplete B200 trial missed before starting full-card acceptance.
- **Trigger condition** — Execute when the run has no scored iteration. Check the starting source SHA-256 against the official seed record. Request a driver smoke probe that starts with the failure-first rows in the Worked Example using the card inputs through `run(A, B, C)`. For each row, record UUID, shape, strides, dtypes, alignment, source hash, build target, build outcome, selected kernel specialization and grid, and synchronized completion. Cross-compile the selected specialization from the same source for SM100a and execute the launch on local GB300 using its runtime target. If a candidate differs from the seed and fails, replay the byte-exact control with the same inputs and record the first failing stage as input setup, specialization selection, build or module load, launch, or synchronization. [Campaign record](prior/B200_CAMPAIGN.json) · [Workload card](eval/leaderboard/problem.json)
- **Cost** — The direct GEMV keeps CTA-local FP32 scratch. The compact GEMM keeps its warp-to-CTA reduction, cluster-local exchange of FP32 partials, and owner-only writes. The dense Triton routes keep staged descriptor operands and tile-local FP32 accumulation. The intermediate consumption-path ledger has no MMA result consumed as a later MMA operand, and these routes require no cross-kernel workspace. Use the seed topology readings in the Worked Example for the issue relations and live fragment budgets. Check actual compiled shared memory, registers, tensor memory where allocated, cluster size, and concurrent CTA residency against the B200 envelope. For candidate persistent grids, bound workers by output tiles and the runtime SM count clamped by a positive `FK_TARGET_SMS` override. [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)
- **Depends on** — None.

- [SYNC: none] The native compact route exchanges partials once in the epilogue across peer CTAs. The Triton routes use compiler-managed staging within the seed's tile kernel with no explicit cross-role streaming warp assignment.
- [GATHER: none] Inputs use affine addressing.
- [PHASE: none] The seed has no staggered or lockstep scalar schedule across multiple consumer warpgroups.

### D0.2 Seed shared-memory exchange contract

- **Action** — Verify each shared-memory data buffer's producer and consumer instruction families against the hash-matched seed's SM100a exchange footprint in the Worked Example. [VERIFY: correctness]
- **Purpose** — Localize the official compact-route runtime failure by distinguishing warp publication, cluster delivery, and owner readback on the route delivered by D0.1.
- **Trigger condition** — Run before M0 closes, starting with the latest official failing workload and the same-route controls in the Worked Example. Request a driver probe on the delivered source that compares its SM100a disassembly with the hash-verified seed, matching each write and read to its buffer by address and consumer. Record both families and local launch and synchronization status, and name the first failing stage with D0.1's input and launch metadata on failure. A reproduced mismatch on the compact route motivates an [ESTIMATE] candidate to restore the affected seed write/read pair and replay that workload against the control. Treat a change to the frozen topology as a separate reopen candidate that requires a verdict price. Matching pairs on the failing export rule out an access-family mismatch on that export.
- **Cost** — The warp exchange stays CTA-local and the cluster receive buffer stays owner-local through completion and readback. Use compiled static and dynamic shared memory together and check cluster size and concurrent CTA residency against the B200 limits. The probe adds a cross-build and a local launch check. [Hardware policy](prior/HARDWARE.md)
- **Depends on** — ⇐ D0.1.

### M0-gate

- [ ] **Prerequisite, whole-machine smoke on the delivered source.** Obtain a driver `PROBE PASS` starting with the failure-first rows in the Worked Example. For each row, record successful SM100a compilation of its selected specialization, the actual route and grid, and successful synchronization after the local launch. Then smoke the remaining card workloads and the strided and empty contract checks. Attribute a failure by UUID, observed route, and first failing stage before submitting the gate. [VERIFY: correctness]
- [ ] **Mechanism-verification line, actual dispatch coverage.** For each official workload, require the observed kernel activity to match the seed route and expected grid in the Worked Example, with [ESTIMATE] one compute launch per call from the seed's single-kernel dispatch. The comparator is the hash-matched seed with [MEASURED] full official B200 coverage. Verify the specialization and B200 resource bounds from build and launch evidence. A missing or mismatched route keeps M0 open. [VERIFY: correctness] [Seed source](prior/submission.py) · [Campaign record](prior/B200_CAMPAIGN.json)
- [ ] **Mechanism-verification line, shared-memory exchange.** Require a driver `PROBE PASS` for the delivered source with both access families matching each applicable measured seed pair in the Worked Example, starting with the compact failure-first case. The probe must report the buffer and side for a missing or mismatched family and record completion of the failure-first launch on GB300. Any mismatch or launch failure keeps M0 open. [VERIFY: correctness]
- [ ] **Correctness and evaluation.** Submit the gate separately and run the frozen full-card evaluation. Every official workload must pass the numerical and integrity checks and have a valid timed reading. Record the device geomean against the measured reference in §0. M0 closes on coverage and conformance. Campaign acceptance requires official B200 coverage for the same exported source. [VERIFY: correctness] [Card evaluator](eval/leaderboard.py)

| Ruling | M0-gate treatment |
|---|---|
| PASS | Record one line per passing item with the measured build, probe, or evaluation job evidence. |
| DEFERRED | Requires measured reference reachability in the same envelope, measured local non-response with a mechanism explanation, and a named receiving gate. Correctness and structural completion stay mandatory at M0. |
| INFEASIBLE | Provide a metric-by-metric reference comparison and the reachability counter-proof required in §6. The final gate resolves any deferred line as PASS or INFEASIBLE. |
| N/A | Remove an item only when it proves structurally inapplicable at runtime. |

## 4. Known dead ends

- [MEASURED] Iteration 0 stopped without an evaluation because the milestone was absent. [Run log](../../run.log)
- [MEASURED] Official trial 107156 timed 14/17 workloads and reported runtime errors on its three cases listed in the Worked Example. Trial 107447 repeated the clustered partial-tile pair. The grader supplied no first failing stage. The worker-sizing change in 107156 affects the persistent route, which all three cases bypass. The completed result for the later worker-cap variant is in the Worked Example. [Campaign record](prior/B200_CAMPAIGN.json) · [Seed source](prior/submission.py)

## 5. Global correctness / performance gate

- Use the frozen SOL-ExecBench protocol for all workload inputs, output shape and dtype, numerical tolerance, and integrity checks. The evaluator's fixed defaults give [ESTIMATE] a per-output PASS boundary of a 0.99 matched ratio under the element bound `0.01 + 0.01 * abs(reference)`, in addition to its finite and nontrivial output checks. [Card evaluator](eval/leaderboard.py)
- Require a finite positive device-time reading for every official workload. Compare their geomean to the §0 baseline and stop threshold. Use official full-coverage B200 SOL to compare campaign candidates. Use local GB300 evidence to check builds and debug launches and correctness.

## 6. Rules

- Delivery granularity is free within a phase. Build substeps get a compile and targeted probe self-check. The closing gate is a separate row and carries the whole-machine evaluation. Freeze the signature and resource topology at M0. Values identified as starting levers are available to later declared decisions.
- Record each evaluated commit once with its measurement source. Record pre-green substeps as NEUTRAL. Mark measured results `[MEASURED]` with job or artifact provenance and derived expectations `[ESTIMATE]` with their basis.
- Run the whole-machine smoke before M0-gate. Smoke each newly introduced high-risk runtime mechanism individually. If the same multi-decision bundle fails whole-machine twice, unbundle the failing mechanisms before retrying and track any conservative substitution in the placeholder ledger.
- Keep the measured watermark after green. A declared companion group's intermediate changes settle at its closing gate. List all bundled decision IDs and their shared budgets in the ledger. Attribute a revert to the bundle and provide new evidence before submitting the same bundle again.
- Read the current workspace kernel and card, the supplied licensed prior, the milestone and the target's hardware KB. Oracle implementations, equivalent upstream implementations and other branches are outside the read set. Keep public research code out of the milestone, KB and probes. The driver's L0 and frozen-harness checks reject violating deliveries.
- Argue INFEASIBLE with a metric-by-metric reference comparison and a reachability counter-proof. [ESTIMATE] The policy's stop criterion is a BLOCKED reachability ruling with an optimistic floor above `target × 1.20`. Submit that ruling through the meta diagnosis.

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

- [MEASURED] The seed `106581` timed 17/17 official B200 cases at SOL 0.669531. Its recorded SHA-256 is `7670abf8fd6c7ef726b8d2782c0b11c4e13f4862d1ca576a7f0396a65dcb5f51`, which matches both `kernel.py` and `prior/submission.py` at the start of this run. [Campaign record](prior/B200_CAMPAIGN.json)
- [MEASURED] Completed official B200 submission `107674` reported SOL 0.629660 with 16/17 timed and `RUNTIME_ERROR` on `wl6` (`3c3312fb-b5c2-41f0-b455-9d03ef097fdc`) in the live grader feedback. The campaign snapshot records the source as a persistent worker-cap variant. Start the exchange probe with `wl6` and compare `wl5` and `wl4` on the same compact specialization. [Campaign record](prior/B200_CAMPAIGN.json) · [Workload card](eval/leaderboard/problem.json)
- [MEASURED] Trial 107156 reported `RUNTIME_ERROR` on `wl13` (`4582d127-a98f-47f9-9003-b6dfdc82bd99`), `wl16` (`4ea43e93-2ac1-4c57-a3f1-699a4764808f`), and `wl3` (`d09b28b7-50a8-4382-a383-7aaf36de1087`). Keep these inputs in the failure-first smoke sequence after `wl6`. [Campaign record](prior/B200_CAMPAIGN.json) · [Workload card](eval/leaderboard/problem.json)
- [ESTIMATE] The dispatch table is the expected launch mapping derived from the seed and joined to the workload card. All rows share `N=256` and `K=7168` from the card. [Seed source](prior/submission.py) · [Workload card](eval/leaderboard/problem.json)

| Probe order | Workload ID | M | Seed route |
|---|---|---:|---|
| Failure-first | wl6 | 14 | Compact 16×8, cluster 7, 8 warps |
| Failure-first | wl13 | 56 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Failure-first | wl16 | 53 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Failure-first | wl3 | 901 | Nonpersistent TMA 32×64×128, 4 warps, 4 initial stages, swapped operands and descriptor store |
| Remaining | wl0 | 1 | Direct GEMV, 2 output channels per CTA, 448 threads |
| Remaining | wl1 | 32 | Compact 16×16, cluster 7, 8 warps |
| Remaining | wl2 | 80 | Compact 32×32, cluster 8, 7 warps |
| Remaining | wl4 | 16 | Compact 16×8, cluster 7, 8 warps |
| Remaining | wl5 | 15 | Compact 16×8, cluster 7, 8 warps |
| Remaining | wl7 | 4 | Compact 8×16, cluster 7, 8 warps, swapped MMA operands |
| Remaining | wl8 | 14104 | Persistent TMA 128×256×64, 4 warps, 4 initial stages, masked store |
| Remaining | wl9 | 11948 | Persistent TMA 128×256×64, 4 warps, 4 initial stages, masked store |
| Remaining | wl10 | 63 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl11 | 58 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl12 | 57 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl14 | 55 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl15 | 54 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |

- [ESTIMATE] The ordered seed regimes for aligned contiguous tensors use the row ceilings `1, 8, 16, 32, 64, 128, 1024`, then the persistent route. Check the empty case `M=0` for zero launches and a noncontiguous view at `M=4` for the stride-aware `32×32×64` Triton route with 4 warps and 3 initial stages. The alignment guard is 32 bytes for each tensor. [Seed source](prior/submission.py)
- [ESTIMATE] The launch grid derived from the seed is `(128, 1)` for direct GEMV, `((N / tile_N) × cluster_CTAs, ceil(M / tile_M))` for compact GEMM, and 116 CTAs for the nonpersistent TMA workload, one per output tile. The strided smoke case has grid `(1, 8)`. [Seed source](prior/submission.py)
- [ESTIMATE] With the hardware policy's local `FK_TARGET_SMS=148` and at least 148 queried SMs, each of the two persistent workloads has fewer output tiles than the worker limit. Its expected persistent grid is therefore the tile count, 111 CTAs at `M=14104` and 94 CTAs at `M=11948`. [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)

### Seed topology readings

- [MEASURED] The prior generation’s local static cross-build used the exact trial 106581 source hash above, NVRTC 12.9 and Triton 3.6.0 targeting SM100a, and CUDA 13.1.115 `nvdisasm` GPR life ranges. The issue relations come from binary control flow, checked against native source or Triton compiler IR. Official trial data supplies coverage and SOL. The prior milestone records these compile observations. [Prior milestone](../../../rsi-fb-005_261127-212049-291d/operators/rsi-fb-005/milestone.md#d02-worked-example-readings)
- [MEASURED] The table reports per-segment caps in per-thread GPR words in the listed segment order. Where only a total is given, it is a conservative ceiling on non-accumulator liveness. Keep the accumulator and reduction contribution separate when comparing like-for-like segments. Descriptor mainloop bounds exclude the TMEM accumulator by construction. Descriptor epilogue bounds subtract only GPR words with a proven live FP32 TMEM-load origin and count converted output as non-accumulator.

| Seed route or specialization | Paired issue and wait relation | Live fragment classes by segment | Static GPR bounds by segment |
|---|---|---|---|
| Direct GEMV | Global vectors feed FP32 dot and shuffle reductions. The CTA barrier waits on scratch publication from the same output tile before the final reduction. No async pre-warm. | Input vectors, lane sums and addresses → scratch reads, owner sum and output pack. | [MEASURED] Total 32 / 15 |
| Compact GEMM, including peer-only exchange | Register-fed warp MMA uses same-beat input loads and the warp scoreboard. Cluster arrival precedes the cluster wait for the same output tile. The CTA barrier waits on warp publication before reduction. Cluster sends complete the same tile's owner receive barrier before peer partials are consumed. The peer-only owner retains its own FP32 partial across this receive wait. No async K-tile pre-warm. | Input vectors, warp accumulator and address temporaries → warp partial reads, CTA sum and remote addresses → received partials, owner sum and output pack. | [MEASURED] Total 56 / 37 / 31 for 8×16, 54 / 36 / 31 for 16×8, 75 / 37 / 31 for 16×16, 112 / 43 / 38 for 32×16, and 121 / 37 / 41 for 32×32 |
| Descriptor GEMM and persistent descriptor GEMM | Pre-warm three operand beats. Wait on beat 0's TMA delivery, issue and commit its MMA, then issue beat 3's delivery. In steady state, wait for current beat `i`'s earlier TMA delivery, issue and commit its MMA, wait on the preceding beat `i−1`'s MMA completion, then refill that freed operand slot for beat `i+3` when valid. Drain the final MMA before TMEM readback. The descriptor-store specialization waits on the prior output tile's store read before reusing store scratch and drains the last store on exit. The persistent specialization uses a masked direct store. | TMA coordinates and barriers with staged operands in SMEM and FP32 state in TMEM → current and prior operand slots with descriptors, phases and loop state → FP32 readback alongside packed FP16 output and store addresses or masks. | [MEASURED] Non-accumulator ≤17 / 18 / 23 for descriptor store and ≤16 / 17 / 150 for both persistent specializations. Epilogue total peaks 31 and 217, respectively. |
| Stride-aware, Worked Example view with A's K stride 2 and contiguous B and C | Pre-warm two B copy groups. Stage current A while the earlier B delivery is outstanding. The copy wait selects current beat `i`'s B group while allowing the younger group to remain pending. The CTA rendezvous exposes the current SMEM operands to register-fed MMA. Refill for beat `i+2` when valid and drain the copy queue at loop exit. Check the actually emitted copy path for other stride classes. | B copy addresses and queue state → current A and B fragments, FP32 accumulators, address and loop state → output accumulator and packed values with store addresses. | [MEASURED] Total 44 / 70 / 16 |
| Empty output | No work or waits. | No live fragments. | [ESTIMATE] Structurally N/A, check zero launches in the smoke probe. |

### D0.2 Seed shared-memory exchange readings

- [MEASURED] A local static cross-build of the hash-verified seed used NVRTC 12.9 for the native module and Triton 3.6.0 for the descriptor and stride-aware specializations. CUDA 13.1.115 `nvdisasm` read the SM100a cubins. Buffer attribution used native address and synchronization flow or the Triton compiler IR and PTX. The native cubin SHA-256 was `6e12e0292a66b3a7e9941605e0418a51be670c9bc41b1140d84db334b1216480`. [Seed source](prior/submission.py)
- [MEASURED, job 1795820976] On the byte-exact seed, the driver smoke observed FP16 `wl6` with A/B/C shapes `(14,7168)/(256,7168)/(14,256)`, strides `(7168,1)/(7168,1)/(256,1)`, and each address aligned to 32 bytes. It built the compact specialization for SM100a with 1,600 B static and 8,192 B dynamic shared memory per CTA. The local SM103a launch synchronized at grid `(224,1,1)` with 256 threads per CTA and 7 CTAs per cluster. [Driver smoke log](.jobs/1795820976/log.txt)

| Seed route or specialization | Shared-memory data buffer and handoff | Write family | Read family |
|---|---|---|---|
| Compact 16×8, `wl6` first | FP32 warp partials from producer warps to CTA reducers | [MEASURED] `STS.64` | [MEASURED] `LDS.128` |
| Compact 16×8, `wl6` first | FP32 CTA partials from each contributing rank to the owner CTA | [MEASURED] `STAS.128` remote async stores | [MEASURED] `LDS.128` owner-local loads after the receive wait |
| Compact 8×16, swapped operands | FP32 warp partials to CTA reducers | [MEASURED] Scalar `STS` | [MEASURED] `LDS.128` |
| Compact 16×16, 32×16 and 32×32 | FP32 warp partials to CTA reducers | [MEASURED] `STS.64` | [MEASURED] `LDS.128` |
| Other compact specializations | FP32 CTA partials to the owner CTA, with peer-only delivery on the 32×16 route | [MEASURED] `STAS.128` remote async stores | [MEASURED] `LDS.128` owner-local loads after the receive wait |
| Direct GEMV | FP32 warp sums to CTA reducers | [MEASURED] Scalar `STS` | [MEASURED] `LDS.64` |
| Descriptor and persistent descriptor GEMM | Staged FP16 A from global memory to the tensor-core consumer | [MEASURED] `UTMALDG.2D` | [MEASURED] `UTCHMMA` direct shared-memory descriptor operand |
| Descriptor and persistent descriptor GEMM | Staged FP16 B from global memory to the tensor-core consumer | [MEASURED] `UTMALDG.2D` | [MEASURED] `UTCHMMA` direct shared-memory descriptor operand |
| Nonpersistent descriptor GEMM | FP16 output staging from converted fragments to TMA store | [MEASURED] `STSM.16.MT88.4` | [MEASURED] `UTMASTG.2D` bulk read of shared memory |
| Persistent descriptor GEMM | FP16 output layout-conversion scratch before the masked global store | [MEASURED] `STS.128` | [MEASURED] `LDSM.16.M88.4` |
| Stride-aware, Worked Example view | FP16 A staging from registers to the warp MMA fragment | [MEASURED] Scalar `STS.U16` | [MEASURED] `LDSM.16.MT88.4` |
| Stride-aware, Worked Example view | FP16 B staging from global memory to the warp MMA fragment | [MEASURED] Async `LDGSTS.E.BYPASS.128` | [MEASURED] `LDSM.16.M88.4` |
| Stride-aware, Worked Example view | FP16 output layout-conversion scratch before the global store | [MEASURED] `STSM.16.M88.4` | [MEASURED] `LDS.128` |

- [MEASURED] The compact receive barrier uses `SYNCS.EXCH.64` and `SYNCS.ARRIVE.TRANS64` to initialize and arm its state, and `SYNCS.PHASECHK.TRANS64` to test readiness. The descriptor routes use `SYNCS.EXCH.64` for barrier initialization, `SYNCS.ARRIVE.TRANS64` to arm TMA completion, `UTCBAR` for MMA completion, and `SYNCS.PHASECHK.TRANS64.TRYWAIT` to test readiness. Their TMEM base is published with scalar `STS` and read with scalar `LDS`. These are control paths for attributing the data exchanges.
