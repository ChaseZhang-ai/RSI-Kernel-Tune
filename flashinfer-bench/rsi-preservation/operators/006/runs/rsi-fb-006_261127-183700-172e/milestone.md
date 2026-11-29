# rsi-fb-006 milestone

## 0. Problem statement and target

- **Scope** — Destination-passing dense FP16 GEMM for the frozen workloads in `eval/leaderboard/problem.json`. The card defines the inputs, shapes and judge.
- **Reference** — [MEASURED, `arch_baseline.json`] Official B200 scoring baseline \(T_b\), device-window geometric mean 0.026853391085167714 ms. The card gives per-workload timings by UUID and the eager definition provides the correctness reference. The archive supplies only reference timing.
- **Target** — [MEASURED, run configuration in `student/governor_ledger.jsonl`] Apply the configured device-window stop threshold to the same CUPTI kernel-span workload group. Judge campaign gains by official B200 SOL with full workload coverage.

target_ms: 0.0084020424
target_window: device

- **Hardware** — Grade on B200 SM100/SM100a. Use the locked GB300 runner for local launch and correctness evidence and apply the B200 ceilings in `prior/HARDWARE.md` on both devices. Compute persistent worker limits from the queried SM count clamped by `FK_TARGET_SMS` when set and from the number of output tiles.

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes the supplied FP16 destination. For FP16 inputs \(A[M,K]\) and \(B[N,K]\), \(C_{ij}=\sum_k A_{ik}B_{jk}\). Preserve strides, output bounds and input immutability. The empty-row call has no output work.

## 2. Decision DAG + phase order

- **M0** — D0.1 → D0.2 → M0-gate. Reuse the delivered D0.1 tree. D0.2 adds route certification before the separate closing gate.
- **Evidence identity** — Bind each official route record to the delivered SHA, exact workload UUID, executed dispatch and compiled specialization. Identify the synthetic stride case separately. Record SM100 compilation and GB300 execution as evidence about the delivered tree. A B200 reference topology comparison requires a matching B200 reference capture for the same UUID and route.

## 3. Decision details

### D0.1 Preserve the delivered runnable architecture

- **Action** — Preserve the seeded destination-passing dispatch with vector reduction, CTA-local split-K, a stride-aware dot route, and explicit warp-specialized descriptor-fed dot. The delivered large-row route assigns one grouped output tile and one FP32 accumulator slot to each CTA.
- **Purpose** — Preserve the locally correct full-workload delivery and its distinct large-row resource topology.
- **Trigger condition** — The recorded D0.1 KEEP identifies the tree to certify.
- **Cost** — Route-specific operand staging, local reduction or writeback storage. Persistent routes consume the bounded worker grid.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Full-card destination-passing judge on the delivered tree.

### D0.2 Certify the D0.1 resource topology by route

- **Action** — Certify and freeze the delivered routes' buffer paths, ownership, issue and wait relations, and segmented live sets at M0 closure.
- **Purpose** — Detect wrong dispatch, unintended exchange paths, premature reuse and B200 residency violations that correct values or aggregate timing alone can miss.
- **Trigger condition** — After D0.1 KEEP and before M0-gate, start with the previously failed official UUID, then cover every distinct specialization in Worked Example and the separately labeled stride guard.
- **Cost** — Collect a route-scoped GPU probe and matched SM100 compiler resource record for each specialization. Account for static and dynamic shared memory, padding, barriers, rounded register and TMEM allocations, local spills and concurrent CTAs at the strictest effective B200 limit.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: correctness] Pair the executed GPU probe verdict with the same route's SM100 compile and resource evidence. Retain instruction transcriptions as supporting evidence.

**Architecture predicates** — [ESTIMATE] The delivered source gives the expectations below. Each nonempty call uses one result kernel without inter-kernel workspace, keeps the row or tile's reduction in its owning CTA, and accumulates in FP32 before FP16 writeback. The intermediate MMA consumption-path ledger is **none**. No MMA result serves as a new MMA operand. A/B rings are ingress and output staging is egress. [GATHER: none] Feed addresses are affine. [PHASE: none] There are no alternating same-role MMA consumers.

| Route | CTA resource ownership and exchange access | Issue and live-set relation |
|---|---|---|
| Vector reductions | Registers carry FP32 partials. Account for compiler-managed CTA reduction scratch if allocated, with its compiled write and read atom. | Operand fragments and partials coexist during reduction. Only merged results and output addressing remain for conversion and store. |
| CTA-local split-K and stride-aware dot | CTA-private compiler-managed operand staging and local reduction scratch when allocated. Record both access atoms for each buffer and the actual accumulator residency. Split-K partials merge inside the CTA in FP32. | Pair each compiled operand-ready wait with its consumed slice and record any prologue and lookahead. Retire operand fragments after their last use and partials after the merge, where present. |
| Explicit warp-specialized dot [SYNC: mbarrier-pipeline] | CTA-owned A/B rings are written by TMA and read by MMA through shared descriptors. CTA-local ready/free state tracks input and accumulator slots. FP32 tiles remain in TMEM until epilogue readout. The FP16 output stage is written from registers and read by shared-to-global TMA. Record its actual register-to-shared store family from the binary. | Initially free input slots allow supply ahead of MMA. The first MMA requires its current A/B pair. Later A/B transfers may run during current-slice MMA. The consumer waits for its current slice and the producer waits for retirement of the previous generation before reusing that slot. The output consumer waits for final MMA of its current tile. On persistent routes a distinct free TMEM slot lets the next tile's MMA overlap prior-tile readout and packing. The MMA role waits for the previous tile in a reused slot to be released after readout. Any prior TMA store finishes reading the FP16 stage before it is overwritten. |

- **Segmented live-set budget** — Pair the compiled issue order with the live set for each route. During supply, count address, descriptor and barrier temporaries alongside the live operand stages. During dot or vector reduction, count operand/address and handoff state separately from live FP32 accumulators or partials. During merge and writeback, count readout fragments, packed values, store and address state, including transient coexistence at conversion. End the upstream FP32 live range at conversion and release each stage after its last reader. Record peak non-accumulator register words per segment and its ceiling from matching compiler or disassembly evidence. Use the compiled register allocation as an outer bound when no finer breakdown is available and label that bound [ESTIMATE]. For the explicit pipeline, record the compiled supply prologue depth and the slice or tile generation of every wait through reuse and drain. The per-tile variants have no cross-output-tile reuse.
- **Candidate and falsification** — [ESTIMATE] Alternative staging, slot ownership or scheduling is a candidate only if matched evidence falsifies the delivered resource account and a later diagnosis supplies a reopen price. On excess live state, inspect retained converted fragments, then overlapping address and barrier temporaries. An incorrect producer or wait generation, extra launch, spill, or capacity miss with the intended live ranges falsifies the affected route predicate. Record the route and segment.

#### M0 Gate

- [ ] **Whole-machine smoke certificate** — Obtain an archived GPU probe PASS covering successful lowering and launch of every delivered route at real card shapes where applicable. Include the previously failed official UUID at its exact shape and the separate guarded-stride call.
- [ ] **Correctness** [VERIFY: correctness] — Full card judge passes on the delivered tree with the previously failed UUID included.
- [ ] **Resource-topology mechanism-verification line** [VERIFY: correctness] — Require [MEASURED, job] PASS for each route-matched probe with its SM100 compiler report. Check the selected kernel, launch geometry, one result launch per nonempty call, resource ownership, allocation bounds and applicable exchange paths against D0.1 and the Worked Example. On the explicit pipeline, prove the current-slice readiness, prior-generation retirement, accumulator release and output-stage reuse relations using the matching launch and compiled evidence. On staged routes require zero spill loads and stores using route-scoped counters or the corresponding compiled spill/local-access report. Missing matched evidence or a failed predicate leaves M0 open.
- [ ] **Sync mechanism-verification line** [VERIFY: ncu-direct] — On matched explicit-MMA route captures report `stall_barrier` and check for positive `tensor_pct` where collected [ESTIMATE, active MMA required]. Use `stall_barrier` for attribution. The archive gives no reference counter band. When counters cannot be collected, use the matching probe and compiled handoff and tensor-instruction evidence in the topology line to verify the mechanism.
- **Rulings** — PASS records the [MEASURED, job] observation or probe verdict in one line. A mechanism miss leaves the gate open even after correctness passes. DEFERRED requires same-envelope reference reachability, measured local nonresponse with an explanation and a named receiving gate with a falsification test. Correctness and structural completion are binary. N/A removes only a metric found structurally inapplicable at runtime. Use §6 for INFEASIBLE and settle all applicable lines at the final gate.

## 4. Known dead ends

- [MEASURED, `prior/B200_CAMPAIGN.json`] The earlier official seed had an uncovered runtime-error workload, detailed in Worked Example. The grader provided no fault detail. The reduced-tail memcheck and full-card correctness reading apply to their respective local jobs.

## 5. Global correctness / performance gate

- **Correctness** — Use the unchanged SOL-ExecBench judge with `eval/leaderboard.py` and the card's workload tolerances, including finite-value, destination and integrity checks.
- **Timing** — Record the device-window group geometric mean from the unchanged card. M0 closes on correctness, architecture conformance and mechanism evidence. Use §0 for the global timing threshold and complete correctness-qualified official B200 evaluation for SOL.

## 6. Rules

- Deliver in any dependency-respecting granularity. In the build phase, compile and probe substeps and record NEUTRAL. Gate rows are separate acceptance actions. After green, measure each changed tree once and reuse the tree's reading for evidence-only gate rows.
- Revert independent regressions outside run noise. For a bundle, join the decision IDs with `+`, record the shared budgets and knobs, and attribute the reading to the bundle. If the same bundle fails whole-machine verification twice, unbundle before retrying and clear any triggered placeholder through the restoration ledger before closure. Smoke each newly mounted high-risk mechanism before mounting another.
- Label observations [MEASURED] with a job or artifact and derived values [ESTIMATE] with their basis. M0 freezes the topology at closure. Tune levers only through separately declared decisions.
- Read the checked-in delivery, card, logs and licensed local material. Consult `prior/SOURCES.json` before reusing prior code. Student access excludes oracle, sealed and reference source paths listed in `loop.toml`. Reject copied online or unlicensed code, and keep implementation bodies out of the milestone. Hardware-interface examples belong in the appropriate GPU-certified KB.
- **INFEASIBLE** — Compare the failed metric to the reference metric by metric. Same-envelope reference success establishes reachability. A meta diagnosis stops the loop only with BLOCKED reachability and the policy's [ESTIMATE] `floor_opt > target × 1.20` test.

### Tightness rules for performance metric lines

Performance metric lines may appear in early milestones in a relaxed form as health checks, but
**the comment must state what exactly is being caught and what is let through**; the tightened
version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
INFEASIBLE.

Performance relaxation during the rebuild phase is distinguished by companion group, not applied
across the board: **intermediate commits inside a companion group** (declared in the ledger) are
expected to regress (let through, not refined; the performance account is settled in full at the group's
end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
this step before freezing, rather than letting it through and freezing.
**Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
implementation" cannot be told apart from "the concept is useless at this shape", so no forced
judgment — just A/B and accept the result.

Correctness lines and structural completion items are not subject to tightness tiers — rigid /
binary throughout, with no relaxed version and no deferral.

## Worked Example

**Route sentinels** — [MEASURED, `eval/leaderboard/problem.json`] The card has 29 workloads with \(N=2048\) and \(K=4096\). IDs, M and B200 \(T_b\) below come from the card. Dispatch, launch configuration and guards are [ESTIMATE, source inspection of delivered tree `0afc7f0f16ed`]. Verify them on the actual specialization. Full correctness still covers the whole group.

| Route | Workload and M | Exact UUID | Official B200 \(T_b\) (ms) | Starting launch configuration |
|---|---|---|---:|---|
| Single-row vector | wl1, 1 | `ff70a7abf26848aba6424c7571f777d4` | 0.014912 | 4 output columns per CTA, 8 warps |
| Two-row vector | wl15, 2 | `05961b272663429c878b1d87511f274f` | 0.014912 | 2 output columns per CTA, 4 warps |
| Local split-K, weights first | wl0, 6 | `bcc2cc41b7464e54b0c4d11e65da96d8` | 0.0151365 | Through M=16, 16×16×128 tile, 8 K partitions, 4 warps, 3 stages |
| Local split-K, activations first | wl9, 17 | `f3fc0b3875a240289fa1cee3be00d318` | 0.010880 | M=17–32, 32×16×128 tile, 8 K partitions, 8 warps, 3 stages |
| Explicit TMA, per tile | wl2, 34 | `f4513ae887ae4d42946dcf6630671c22` | 0.013216 | M=33–192, 64×64×128 tile, 5 input stages, 1 TMEM slot, 64-column output stage |
| Explicit TMA, persistent | wl18, 289 | `b1b357ea7c98484491f5baed129223e1` | 0.012448 | M=193–512, 128×64×128 tile, 4 input stages, 2 TMEM slots, 64-column output stage |
| Explicit TMA, persistent | wl3, 969 | `e5931dc39ece4669b866483e6e2d6773` | 0.020672 | M=513–1024, 128×128×64 tile, 6 input stages, 2 TMEM slots, 128-column output stage |
| Explicit TMA, grouped per tile | wl26, 11006 | `5ead6f71a44e46e2968fe3da8124b6af` | 0.1343205 | M>1024, 128×256×64 tile, grouping 8, 4 input stages, 1 TMEM slot, 32-column output stage, 688 CTAs at wl26 |
| Stride/alignment guard | Separate valid strided view at a card shape | — | — | 32×64×64 tile, 4 warps, 3 stages. Guard takes precedence for noncontiguous tensors or a pointer that is not 16-byte aligned. |

- **Official history** — [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 106684 (source SHA-256 `60b974dd83cc15e8944ab4bedbf6f54d8c88d05e729bd1b21d4d292a23d4e25d`) timed 28 of 29 and returned RUNTIME_ERROR at wl26. Submission 107432 is pending for a different source. The archived leader SOL is 1.0 and the campaign has no confirmed full-coverage B200 score.
- **Local evidence already collected** — [MEASURED, GB300 job 1795805422] Seed memcheck completed with zero errors on a reduced tail reproducer. [MEASURED, GB300 job 1795806088] The current D0.1 tree passed all 29 official workload cases locally, including exact wl26, with a 0.0253 ms group device-window geometric mean. [MEASURED, GB300 job 1795806799 and `student/status.jsonl`] The saved profile is from wl0's `_small_gemm`: grid (1,128,1), block (128,1,1), 131,072 dynamic shared bytes, and zero spill-load/store sectors. Use it for that route only. The large-route architecture capture and the remaining route certifications are pending.
- **Starting explicit-route resource bill** — [ESTIMATE, delivered source] With \(S\) input stages, \(Q\) output slots and output slice width \(E\), the shared payload is \(2(T_M+T_N)T_K S+2T_M E+16(S+Q)\) bytes before compiler padding and extra control state. The table's explicit routes imply 172,128, 213,088, 229,504 and 204,880 bytes in order. Shared memory alone implies at most one resident CTA per SM for each. The M=513–1024 route has 2,944 bytes of opt-in headroom before compiler overhead. The last route is expected to request 256 TMEM columns with its single accumulator slot [ESTIMATE, D0.1 delivery record]. Start with four epilogue warps plus one producer warp and one MMA warp before compiler padding [ESTIMATE, delivered source]. Initial input lookahead is bounded by \(S\) slots and the first consumer wait requires one complete A/B pair. Record the actual SM100 allocation, block size, accesses, prologue and residency per specialization.
- **Target bounds** — [MEASURED, B200 profile in `prior/HARDWARE.md`] 48 KiB default and 227 KiB opt-in shared per CTA, 228 KiB shared per SM, 65,536 registers per SM, 255 registers per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM before simultaneous allocation accounting. The portable cluster limit is 8 CTAs. Locally apply the configured 148-worker SM cap on persistent routes and the 180,000,000,000-byte B200 HBM budget, including the harness and native allocations with headroom.
