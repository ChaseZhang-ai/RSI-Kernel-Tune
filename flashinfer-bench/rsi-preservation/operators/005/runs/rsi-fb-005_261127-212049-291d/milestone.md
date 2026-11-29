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
| M0 | D0.2 verifies the seed's issue order, wait targets, and segmented register budget | M0-gate |

## 3. Decision details

### D0.1 Confirmed seed dispatch and workload coverage

- **Action** — Use the checked-in seed as the dispatch baseline, preserving its layout guard, per-regime routes, single-kernel output ownership, and FP32 accumulation through the final FP16 write. Apply the hardware policy's queried SM count and clamped `FK_TARGET_SMS` override to persistent worker sizing while keeping the byte-exact seed available for rollback. [VERIFY: correctness] [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)
- **Purpose** — Confirm that the full-coverage B200 seed's actual launches survive the run's build and dispatch path. The failure-first smoke makes a wrong route, build error, launch error, or hang visible before the full numerical gate.
- **Trigger condition** — Start when the trajectory has no scored iteration. Verify the starting source hash against the official seed and check the latest failing workloads in the Worked Example before the rest of the group. Use a route check and a completion check on the same call. A new failure is attributed by workload and first failing stage, with paired replay of the unchanged seed if the candidate differs. The grader record supplies no faulting instruction. [Campaign record](prior/B200_CAMPAIGN.json)
- **Cost** — Keep the seed's direct GEMV CTA-local FP32 scratch and compact GEMM's warp-to-CTA shared reduction and cluster-local exchange of FP32 partials. The compact GEMM retains warp MMA, a rendezvous before the exchange, and owner-only final writes after receipt. The dense Triton paths retain staged descriptor operands and tile-local FP32 accumulation, with the store and persistent scheduling choices in the Worked Example. There is no cross-kernel workspace. Check actual compiled memory, register and launch resource metadata against the B200 per-CTA and simultaneous per-SM limits for every route, including cluster residency and any compiler-allocated tensor memory. [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)
- **Depends on** — None.

- [SYNC: none] The native compact route exchanges partials once in the epilogue across peer CTAs. The Triton routes use compiler-managed staging within the seed's tile kernel with no explicit cross-role streaming warp assignment.
- [GATHER: none] Inputs use affine addressing.
- [PHASE: none] The seed has no staggered or lockstep scalar schedule across multiple consumer warpgroups.

### D0.2 Seed schedule and segmented live-set contract

- **Action** — Pair each applicable D0.1 route's SM100 issue order and wait targets with its live fragments and non-accumulator GPR cap by segment. Use the exact official seed as the topology reference and check the delivered tree against it at the matching specialization. [VERIFY: correctness]
- **Purpose** — Preserve the overlap between issued work and its consumer, the ownership of each rendezvous, and the register headroom needed for the live fragments. A wait on the wrong beat can preserve numerical results while removing overlap.
- **Trigger condition** — Before closing M0, use a driver probe to hash the seed against the official record, compile it and the delivered tree for SM100, and join disassembly and def-use evidence by route and segment. Resolve each wait to its producer, current or preceding beat, and prologue depth across consecutive beats, including refill, tail drain and slot reuse. Record the actual Triton API symbols and compiled specialization values in the probe. [EXPR: A=tl.load, tl.dot, triton.language.core.tensor_descriptor_base.load, triton.language.core.tensor_descriptor_base.store, num_stages; B=ttg.async_wait, ttng.wait_barrier, ttng.async_tma_store_wait; C=-] [Seed source](prior/submission.py) · [Campaign record](prior/B200_CAMPAIGN.json)
- **Cost** — Count peak simultaneous live 32-bit per-thread GPR words at each segment, with FP32 accumulator and reduction fragments accounted separately from operands, packed output, address and control temporaries. Account for SMEM and TMEM under the B200 envelope. End each upstream fragment's live range at its last consumer, including the FP32 lane fragment once converted. If the segment exceeds its measured budget, shorten address lifetimes, then drop redundant operand or pack copies. If excess liveness or spills persist, report the failing segment to meta with its paired trace. [Hardware policy](prior/HARDWARE.md)
- **Depends on** — ⇐ D0.1.

### M0-gate

- [ ] **Prerequisite, whole-machine smoke on the delivered tree.** Start with the failure-first rows of the Worked Example and complete every official workload through `run` at its real shape. Run the strided and empty contract checks as well. Synchronize after each launch before reporting completion. On failure, record the workload ID, actual route, and first failing stage. Use the driver probe verdict for the smoke certificate. [VERIFY: correctness]
- [ ] **SM100 compilation.** In the build evidence for the same exported source, record successful `sm_100a` lowering for the selected native and Triton specializations and check resource metadata against the hardware policy. Execute the local smoke using the runtime-derived GB300 target and the B200 scheduling override. [VERIFY: correctness]
- [ ] **Mechanism-verification line, actual dispatch coverage.** Match the probe's observed CUDA kernel activity, launch grid, and selected specialization to the seed route for every official workload. Require [ESTIMATE] one compute launch per official call and every route to match the source-derived table, with [MEASURED] full official seed coverage as the reference. A missing or mismatched launch keeps the gate open even if the numerical check passes. The per-workload probe is the available verification path for this run. [VERIFY: correctness] [Seed source](prior/submission.py) · [Campaign record](prior/B200_CAMPAIGN.json)
- [ ] **Mechanism-verification line, paired schedule and live-set evidence.** Require a driver `PROBE PASS` with matching issue and wait-target relations on each applicable route and a measured seed non-accumulator cap for each segment. For each delivered segment, require live non-accumulator GPR words at or below that cap. Report the accumulator and other live fragment classes at the peak, the specialization and binary provenance, and the first differing event or over-budget segment on failure. The probe checks the compiled SM100 footprint directly. Retain disassembly as report evidence and verify launch completion and correctness separately on the local runtime target. A missing applicable route, unknown wait target, or unresolved live-set split keeps this item open. [VERIFY: correctness]
- [ ] **Correctness and evaluation.** Submit the gate separately and run the frozen full-group evaluation. Every official workload must pass the card's numerical and integrity checks and have a valid timed reading. Record the device geomean against the measured reference in §0. M0 closes on coverage and conformance. [VERIFY: correctness] [Card evaluator](eval/leaderboard.py)

| Ruling | M0-gate treatment |
|---|---|
| PASS | Record one line per passing item with the measured build, probe, or evaluation job evidence. |
| DEFERRED | Requires measured reference reachability in the same envelope, measured local non-response with a mechanism explanation, and a named receiving gate. Correctness and structural completion stay mandatory at M0. |
| INFEASIBLE | Provide a metric-by-metric reference comparison and the reachability counter-proof required in §6. The final gate resolves any deferred line as PASS or INFEASIBLE. |
| N/A | Remove an item only when it proves structurally inapplicable at runtime. |

## 4. Known dead ends

- No student verdicts are available. [MEASURED] Official trial 107447 timed 12/17 workloads and reported runtime errors on the failure-first rows in the Worked Example. Trial 107156 also failed the two repeated rows marked there. Use these reports for triage and retain the complete seed for paired replay. [Campaign record](prior/B200_CAMPAIGN.json)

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
- [ESTIMATE] The dispatch table is the expected launch mapping transcribed from the seed and joined to the workload card. Run the top block of failed cases first. All rows share `N=256` and `K=7168` from the card. [Seed source](prior/submission.py) · [Workload card](eval/leaderboard/problem.json)

| Probe order | Workload ID | M | Seed route |
|---|---|---:|---|
| Failure-first | wl7 | 4 | Compact 8×16, cluster 7, 8 warps, swapped MMA operands |
| Failure-first | wl6 | 14 | Compact 16×8, cluster 7, 8 warps |
| Failure-first | wl5 | 15 | Compact 16×8, cluster 7, 8 warps |
| Failure-first, repeated | wl16 | 53 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Failure-first, repeated | wl13 | 56 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl0 | 1 | Direct GEMV, 2 output channels per CTA, 448 threads |
| Remaining | wl1 | 32 | Compact 16×16, cluster 7, 8 warps |
| Remaining | wl2 | 80 | Compact 32×32, cluster 8, 7 warps |
| Remaining | wl3 | 901 | TMA 32×64×128, 4 warps, 4 initial stages, swapped operands and descriptor store |
| Remaining | wl4 | 16 | Compact 16×8, cluster 7, 8 warps |
| Remaining | wl8 | 14104 | Persistent TMA 128×256×64, 4 warps, 4 initial stages, masked store |
| Remaining | wl9 | 11948 | Persistent TMA 128×256×64, 4 warps, 4 initial stages, masked store |
| Remaining | wl10 | 63 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl11 | 58 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl12 | 57 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl14 | 55 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |
| Remaining | wl15 | 54 | Compact 32×16, cluster 7, 8 warps, peer-only exchange |

- [ESTIMATE] The ordered seed regimes for aligned contiguous tensors use the row ceilings `1, 8, 16, 32, 64, 128, 1024`, then the persistent route. Check the empty case `M=0` for zero launches and a noncontiguous view at `M=4` for the stride-aware `32×32×64` Triton route with 4 warps and 3 initial stages. The alignment guard is 32 bytes for each tensor. [Seed source](prior/submission.py)
- [ESTIMATE] The launch grid derived from the seed is `(128, 1)` for direct GEMV, `((N / tile_N) × cluster_CTAs, ceil(M / tile_M))` for compact GEMM, and 116 CTAs for the nonpersistent TMA workload, one per output tile. The strided smoke case has grid `(1, 8)`. [Seed source](prior/submission.py)
- [ESTIMATE] With the hardware policy's local `FK_TARGET_SMS=148` and at least 148 queried SMs, each of the two persistent workloads has fewer output tiles than the worker limit. Its expected persistent grid is therefore the tile count, 111 CTAs at `M=14104` and 94 CTAs at `M=11948`. Verify the clamp independently with a smaller positive override in the smoke probe. [Seed source](prior/submission.py) · [Hardware policy](prior/HARDWARE.md)

### D0.2 Worked Example readings

- [MEASURED] The local static cross-build used the exact trial 106581 source hash above, NVRTC 12.9 and Triton 3.6.0 targeting SM100a, and CUDA 13.1.115 `nvdisasm` GPR life ranges. The issue relations come from binary control flow, checked against native source or Triton compiler IR. Official trial data supplies coverage and SOL. These compile observations have local toolchain provenance. [Seed source](prior/submission.py) · [Campaign record](prior/B200_CAMPAIGN.json)
- [MEASURED] The table reports per-segment caps in per-thread GPR words in the listed segment order. Where only a total is given, it is a conservative ceiling on non-accumulator liveness. Resolve the accumulator and reduction contribution in the paired probe before accepting those caps. Descriptor mainloop bounds exclude the TMEM accumulator by construction. Descriptor epilogue bounds subtract only GPR words with a proven live FP32 TMEM-load origin and count converted output as non-accumulator.

| Seed route or specialization | Paired issue and wait relation | Live fragment classes by segment | Static GPR bounds by segment |
|---|---|---|---|
| Direct GEMV | Global vectors feed FP32 dot and shuffle reductions. The CTA barrier waits on scratch publication from the same output tile before the final reduction. No async pre-warm. | Input vectors, lane sums and addresses → scratch reads, owner sum and output pack. | [MEASURED] Total 32 / 15 |
| Compact GEMM, including peer-only exchange | Register-fed warp MMA uses same-beat input loads and the warp scoreboard. Cluster arrival precedes the cluster wait for the same output tile. The CTA barrier waits on warp publication before reduction. Cluster sends complete the same tile's owner receive barrier before peer partials are consumed. The peer-only owner retains its own FP32 partial across this receive wait. No async K-tile pre-warm. | Input vectors, warp accumulator and address temporaries → warp partial reads, CTA sum and remote addresses → received partials, owner sum and output pack. | [MEASURED] Total 56 / 37 / 31 for 8×16, 54 / 36 / 31 for 16×8, 75 / 37 / 31 for 16×16, 112 / 43 / 38 for 32×16, and 121 / 37 / 41 for 32×32 |
| Descriptor GEMM and persistent descriptor GEMM | Pre-warm three operand beats. Wait on beat 0's TMA delivery, issue and commit its MMA, then issue beat 3's delivery. In steady state, wait for current beat `i`'s earlier TMA delivery, issue and commit its MMA, wait on the preceding beat `i−1`'s MMA completion, then refill that freed operand slot for beat `i+3` when valid. Drain the final MMA before TMEM readback. The descriptor-store specialization waits on the prior output tile's store read before reusing store scratch and drains the last store on exit. The persistent specialization uses a masked direct store. | TMA coordinates and barriers with staged operands in SMEM and FP32 state in TMEM → current and prior operand slots with descriptors, phases and loop state → FP32 readback alongside packed FP16 output and store addresses or masks. | [MEASURED] Non-accumulator ≤17 / 18 / 23 for descriptor store and ≤16 / 17 / 150 for both persistent specializations. Epilogue total peaks 31 and 217, respectively. |
| Stride-aware, Worked Example view with A's K stride 2 and contiguous B and C | Pre-warm two B copy groups. Stage current A while the earlier B delivery is outstanding. The copy wait selects current beat `i`'s B group while allowing the younger group to remain pending. The CTA rendezvous exposes the current SMEM operands to register-fed MMA. Refill for beat `i+2` when valid and drain the copy queue at loop exit. Check the actually emitted copy path for other stride classes. | B copy addresses and queue state → current A and B fragments, FP32 accumulators, address and loop state → output accumulator and packed values with store addresses. | [MEASURED] Total 44 / 70 / 16 |
| Empty output | No work or waits. | No live fragments. | [ESTIMATE] Structurally N/A, check zero launches in the smoke probe. |
