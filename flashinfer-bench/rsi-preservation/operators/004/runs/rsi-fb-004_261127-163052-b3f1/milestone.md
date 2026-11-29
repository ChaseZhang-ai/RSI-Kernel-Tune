# 004_gemm_n128_k2048 milestone

## 0. Problem statement and target

- **Operator** — FP16 GEMM with the weight stored as rows of B, as defined in `eval/leaderboard/problem.json`. The destination-passing entry is `kernel.py:run(A, B, C)`. The full shape table is in Worked Example.
- **Reference** — The card's `torch.matmul(A, B.T)` judges correctness. The architecture timing anchor is the official SOL-ExecBench scoring baseline `T_b` [MEASURED] `0.01047755330038524 ms` device-window geomean over the complete group, recorded in `arch_baseline.json` and reproducible from the card's `t_b_ms` values. The baseline has timing data only. `eval/bench.py` is the unchanged group runner. `eval/ncu_run.py` is the profiler entry, with NCU disabled for this run.
- **Target** — The configured device target is [ESTIMATE] the card's `t_sol_ms` geomean rounded to the driver threshold, equivalent to `T_b / 12.5464233869` on the same group and window. The separate official campaign target is [MEASURED] the recorded public leader's `0.894803 SOL` in `prior/B200_CAMPAIGN.json`. Use the official score on a complete evaluation to compare with the leader.

target_ms: 0.0008351028
target_window: device

- **Hardware envelope** — [ESTIMATE] The supplied B200 specification gives SM100/SM100a, 148 SMs, 48 KiB default/static and 227 KiB with opt-in per CTA, and 228 KiB total shared memory per SM. The ceilings are 65,536 32-bit registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs, and 1,024 threads per CTA. Use at most 8 CTAs per cluster unless explicit SM100 support and opt-in are verified for a larger cluster. TMEM is capped at 512 columns (256 KiB) per SM with target allocation granularity. The HBM ceiling is 180,000,000,000 bytes, including harness allocations, native workspaces, and headroom. The supplied diagnosis estimates dense FP16 peak at 2.25 PFLOP/s per B200. These bounds apply to all local trials as well.
- **Local execution** — [MEASURED] `prior/HARDWARE.md` records GB300 (SM103, 152 SMs observed). Use it to compile, smoke, and check correctness under the existing runner. For persistent grids, split counts, and per-SM workspaces, use the queried SM count capped by `FK_TARGET_SMS` when set [ESTIMATE, local configuration: 148]. Derive device architecture at runtime, build SM103 locally, and cross-check the export for SM100. Use official B200 evidence to select and rank performance candidates.

## 1. Problem contract (Math Spec)

- **Input** — FP16 row-major A of shape `[M,K]) and FP16 row-major B of shape `[N,K]); K is the contiguous dimension. Use the tensors and device supplied by the card.
- **Output** — Write FP16 row-major C of shape `[M,N]` into the supplied destination. For every legal `(m,n)`, `C[m,n] = fp16(sum_k A[m,k] * B[n,k])`. B is logically transposed by the contraction. Use the active stream and preserve both inputs.
- **Correctness triage** — Compare final rows of partial M tiles, the full K contraction, and output orientation to the card's reference. Distinguish an incomplete write from a numerical mismatch using the existing judge and integrity checks.

## 2. Decision DAG + phase order

| Phase | Order | Deliverable |
| --- | --- | --- |
| M0 — exact-shape coverage foundation | D0.1 → D0.2 → D0.3 → D0.4 → M0-gate | Runnable seeded architecture with a full-card launch certificate and local gate. Hand off the gated source for official coverage verification before a speed phase. |

## 3. Decision details

### M0 — exact-shape coverage foundation

#### D0.1 Establish the seeded launch contract and isolate the reported cases [VERIFY: correctness]

- **Action**: Exercise the checked-in `run` entry on the priority workload list and record the selected branch, real launch completion, and card correctness verdict for each case.
- **Purpose**: Establish the first runnable checkpoint on the actual seed and isolate the first failing compile, launch, synchronization, or output check by exact workload and source hash.
- **Trigger condition**: Start here on the empty ledger. Use the reported official failures before broadening to other shapes. In a runner probe, use exact card views and caller-owned destinations, allow each branch to lower, synchronize the input device's active stream after the call, and evaluate the same views with the card's correctness judge. Isolate crashing views in separate processes as needed.
- **Cost**: Probe time for cold lowering and synchronized completion outside the timed entry. Keep the seeded single-kernel-per-call dataflow. Each output tile owns the full contraction, accumulating and reducing partials in FP32 within the CTA before FP16 writeback. The intermediate MMA-to-MMA consumption ledger is empty. There is no cross-kernel intermediate ABI or global split-K workspace.
- **Depends on**: None.

#### D0.2 Qualify launch geometry and architecture portability [VERIFY: correctness]

- **Action**: Check each exercised launch against the B200 envelope and correct any demonstrated incompatibility at the smallest affected dispatch or launch boundary.
- **Purpose**: Preserve the seed's tile ownership and ensure each launched specialization runs safely on SM100 at the card's real dimensions.
- **Trigger condition**: Use the branch and verdict from D0.1. Prioritize the staged cases for descriptor, resource, active-stream, and M-tail checks, and check native compilation, launch status, and M-tail handling for the native case. Treat these as hypotheses until a matching-source log or probe locates a failure. If all checks pass locally, carry the open cases to the exact-source B200 evaluation. If the official runner reports timing activity missing after a successful launch, inspect the reported timed activity and stream binding separately from numerical correctness.
- **Cost**: Inspect compiled resource metadata where available and account for concurrent CTA allocations using §0. Reject a candidate whose metadata or resource accounting exceeds the envelope, or whose exact-shape probe or unchanged card judge fails. Keep the seed's regime-specific topology and starting launch presets from Worked Example wherever qualified. Any correction must be supported by the same-path probe and must preserve the entry and the timed call boundary.
- **Depends on**: ⇐ D0.1.

The change surface in D0.1–D0.2 is launch qualification and dispatch. Its rulings are [SYNC: none] for cross-role changes, [GATHER: none] for data-dependent global feed changes, and [PHASE: none] for multi-consumer schedule changes. Worked Example documents the inherited in-kernel handoff and operand staging.

#### D0.3 Certify the full-card candidate [VERIFY: correctness]

- **Action**: Run the whole-machine exact-shape smoke probe on the candidate tree and record the source hash for the subsequent local gate and official handoff.
- **Purpose**: Catch missed specializations or absent device work before export and let the official result be attributed to the same source.
- **Trigger condition**: The priority cases pass the smoke and correctness checks and the affected launch configurations meet the envelope. Expand the launch-only smoke to all card views, preserving the runner and workload definitions.
- **Cost**: Full-card probe time and one standalone group evaluation. For each view retain the launch verdict, specialization or launch identity, and whether the active stream synchronized successfully. The official result is supplied by the coordinator after the local gate.
- **Depends on**: ⇐ D0.2.

#### D0.4 Certify the staged MMA issue order and live-set budget [VERIFY: correctness]

- **Action**: Certify the inherited issue order, wait targets and role-local live sets together for each qualified staged MMA preset, using the schedule and caps in Worked Example.
- **Purpose**: Complete D0.2's launch qualification by checking that each local handoff leaves independent work available to cover latency and that the resulting fragment lifetimes fit together without spills.
- **Trigger condition**: After the qualified tree passes the full-card launch smoke, launch a real view for each staged preset on the active stream and check the unchanged card judge. Capture the actual compiled specialization and source hash. Use the lowered barrier targets and SASS control flow to check current-phase readiness and previous-phase reuse. Report the observed order as a dependency relation, with runtime overlap magnitude left to a timed experiment.
  - [EXPR: A=`mbarrier.wait(mbarrier, phase, pred=True, deps=(), _semantic=None)`, `tma.async_copy_global_to_shared(tensor_desc, coord, barrier, result, pred=True, _semantic=None)`, `tcgen05_mma(a, b, acc, *, use_acc=True, pred=True, mbarriers=None, mbarrier_preds=None, _semantic=None)`, `tcgen05_commit(barrier, _semantic=None)`; B=`mbarrier.try_wait.parity.shared.b64`, `cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes`, `tcgen05.mma.cta_group::1.kind::f16`, `tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64`, `tcgen05.wait::ld.sync.aligned`; C=-] Both surfaces have readings in Worked Example.
- **Cost**: One paired GPU conformance probe outside the timed entry. Check each role's live 32-bit general and uniform register words at segment boundaries and through the body of the segment. Count packed output and address temporaries against the cap, and end each raw FP32 epilogue fragment's live range at its conversion. Require zero local spills and enforce the B200 envelope for compiled allocations under §0. If a cap or spill check fails, first shorten descriptor and address lifetimes, then shorten the packed fragment's lifetime while preserving the handoffs. If the paired contract remains falsified, report [ESTIMATE, unpriced reopen candidate] joint requalification of D0.2's issue order and live-set budget for both presets.
- **Depends on**: ⇐ D0.2, D0.3.

#### M0-gate

1. **Entry prerequisite** — the candidate tree holds a [MEASURED, GPU job] whole-machine smoke PASS. Every card workload lowers on its real shape and completes its selected launch on the active stream. The smoke certificate reports launch completion separately from numerical comparison.
2. **Correctness and integrity** [VERIFY: correctness] — deliver the gate row alone. The unchanged group runner must return per-workload correctness PASS and integrity PASS for the full group.
3. **Architecture conformance and mechanism-verification line** [VERIFY: correctness] — require a passing same-tree GPU probe showing successful real-shape launch and synchronized completion for every formerly failing view, with the selected native or staged specialization identified for each. [ESTIMATE, from full-coverage requirement and the campaign failure list] Expect 7/7 in this priority set and 25/25 in the whole-machine certificate. This checks the exact-shape dispatch mechanism independently of group latency. The scoring reference has no NCU signature, so use the exact-shape launch verdict as the observable.
4. **Staged schedule mechanism-verification line** [VERIFY: correctness] — require [MEASURED, candidate GPU job] a same-tree D0.4 probe PASS for each staged preset, covering the issue order, wait targets, fragment lifetimes and non-accumulator caps in Worked Example. Use the seed's paired GPU probe as the conformance anchor. A mismatched wait target, a wait that blocks the specified independent work, an over-cap segment or a spill fails the staged contract.

**Official coverage before speed tuning** — Once the local gate passes, send the gated source through the coordinator's official workflow. Require [MEASURED, official evaluation ID and source hash] correctness and timed coverage on all 25/25 workloads, including the priority cases. A partial result goes back to exact-shape diagnosis with that source hash, the grader's workload IDs, and the reported statuses. Keep the strongest confirmed full-coverage B200 artifact when one exists.

**Line rulings** — PASS requires measured job evidence. DEFERRED requires all three: a measured reference pass within the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate whose planned change tests that explanation. The final structural gate must settle any deferred line as PASS or INFEASIBLE. N/A removes a line only when runtime evidence shows structural inapplicability. INFEASIBLE follows §6.

## 4. Known dead ends

The student and meta ledgers are empty. The prior B200 evaluation is coverage evidence for its own source and supplies the priority list in Worked Example.

## 5. Global correctness / performance gate

- **Correctness** — Use the shipped SOL-ExecBench judge for all views and keep its existing seeds, tolerance, sanity checks, and integrity checks. [ESTIMATE, exact configuration from `eval/leaderboard.py`] The default is `max_atol=1e-2`, `max_rtol=1e-2`, and `required_matched_ratio=0.99`, with any card-supplied workload overrides applied by the judge.
- **Performance** — Compare full-group device geomeans in the CUPTI kernel-span window to the §0 reference and driver target. M0 records the runner's timing for diagnosis. Its closing criteria are smoke, architecture conformance, and correctness. Official speed acceptance uses the unchanged B200 scoring protocol and full timed coverage.
- **Failure routing** — A compile or stream-completion error routes to D0.2 with the exact view and source hash. A completed launch with a wrong destination routes to output ownership, operand orientation, and accumulation checks. Missing timing activity after successful launch and correctness routes to the official timed-window evidence for that view before a performance comparison.

## 6. Rules

- **Delivery** — Substeps use compile and contract probes. Build-phase rows are NEUTRAL. Submit the M0 gate as a standalone row. Once green, use the existing per-commit measurement and KEEP/REVERT rules, including the normal noise tolerance. List the decision IDs and shared resource budgets when bundling. A bundle verdict and dead-end record apply to that combination.
- **Build recovery** — Mount each newly introduced high-risk launch mechanism separately and smoke after each mount. If the same bundle FAILs twice in a row, unbundle it and use a temporary conservative form only as needed. Mark the temporary delivery `[PLACEHOLDER: D<x>.<y> → <real form>]` and the restored decision `[RESTORED: D<x>.<y>]`. Restore one independent mechanism at a time and clear the ledger before the standalone gate.
- **Provenance and disclosure** — Use the card, the checked-in seed and `prior/` manifest, campaign and reference measurements, the run's policy and template, and certified `hw_kb/` entries. Preserve the seed as an existing starting point. Require a permitting license for any code transplant. Public material may inform original mechanism descriptions and GPU-certified probes. Kernel implementation bodies, private reference or competitor sources, and online code copying are forbidden in milestone authoring. Preserve the card and its integrity checks.
- **Measurement discipline** — Mark actual readings [MEASURED] with job or official source and estimates [ESTIMATE] with their basis. When all M0 decisions are committed, freeze the signature and topology. Future tuning of starting levers requires a separately declared decision.
- **INFEASIBLE** — Provide a metric-by-metric reference comparison and the reachability counter-proof in meta's diagnosis. The driver accepts stopping via `cause_class: INFEASIBLE` only when [ESTIMATE, policy threshold] `floor_opt > target × 1.20` and reachability is BLOCKED.

### B. Tightness rules for performance metric lines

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

[ESTIMATE, fixed card inputs transcribed from `eval/leaderboard/problem.json`] `N=128`, `K=2048`, FP16 throughout storage. The official timed views have these M values in card order.

| Workloads | M values in workload order |
| --- | --- |
| wl0–wl8 | 6, 1, 34, 17, 952, 16, 172, 16294, 12251 |
| wl9–wl16 | 64, 63, 2, 93, 4, 289, 5, 25 |
| wl17–wl24 | 8, 492, 14915, 32, 12853, 11006, 8828, 128 |

[MEASURED, official trial 106740] The trial timed 18/25 and returned partial SOL 0.473777. The cases below are its `RUNTIME_ERROR` rows, with empty grader details. The official trial hash begins `9b444183` and the checked-in seed hash begins `6e48da7c`. The last two columns are [ESTIMATE, static seed dispatch and tile arithmetic] a path mapping for the checked-in seed and a check of its final M tile, independent of the trial's underlying cause.

| Probe order | Exact M | Official workload UUID | Seed launch | Valid rows in final tile |
| --- | ---: | --- | --- | ---: |
| wl18 | 492 | b241cadb-ab4d-4113-8579-4eae2ba74a37 | Native wide MMA, variant 27 | 12 |
| wl23 | 8828 | e3fced00-f851-471a-b2a3-d3b1fb632c5b | Staged, 64-row preset | 60 |
| wl22 | 11006 | f359b25e-6be6-4bb5-b688-52c5294da1e6 | Staged, 128-row preset | 126 |
| wl8 | 12251 | 2d8af22f-d4c7-4613-8baa-7eaeb4c9bacb | Staged, 128-row preset | 91 |
| wl21 | 12853 | 5893ab1a-2e62-4157-b845-ee089f9fb9f4 | Staged, 128-row preset | 53 |
| wl19 | 14915 | 63929760-1e74-4c64-8016-4d8e1223f97a | Staged, 128-row preset | 67 |
| wl7 | 16294 | c49c96bd-bee4-479b-8000-3e6bf297aef1 | Staged, 128-row preset | 38 |

[MEASURED, `prior/baseline-b200.json`] The archived B200 baseline also records missing timing activity for wl7. The current campaign has no confirmed full-coverage score.

[ESTIMATE, static reading of the existing seed] Existing launch regimes and starting parameters for the qualification probe:

| Seed predicate | Topology and launch parameters |
| --- | --- |
| `M ≤ 8` | Vector GEMV, 8 warps, one output column per CTA, one row per CTA for `M=2` and two otherwise. |
| `8 < M ≤ 64` | Register-fed MMA, output tile 8×8, 16 warps. |
| `64 < M ≤ 128` | Register-fed MMA, output tile 16×8, 16 warps. |
| `128 < M ≤ 512` | Register-fed wide MMA, output tile 16×16, 16 warps. |
| `512 < M < 2048` | Register-fed wide MMA, output tile 16×32, 8 warps. |
| `2048 ≤ M ≤ 9216` | Staged MMA, output tile 64×128, K tile 128, initial input depth 4. |
| `M > 9216` | Staged MMA, output tile 128×128, K tile 64, initial input depth 6. |

- **Native paths** — [ESTIMATE, seed] Native tensor-core variants use a warp MMA atom of 16×8×16. The CTA-local FP32 reduction uses shared scratch for warp partials. Operand fragments live in registers during MMA. Feed and output checks must account for the exact tail at the launch.
- **Staged path** — [ESTIMATE, seed] The CTA owns an M tile and the full output N tile. A producer and an MMA worker each use one logical warp and the output role uses four. A and B occupy shared TMA stages consumed through MMA shared descriptors. The inherited mbarrier pipeline makes the consumer wait for its current K tile and makes reuse of an input slot wait for retirement of its prior occupant. The output role waits on the current output slot's MMA completion, and the accumulator slot can be reused after its prior tile is read. The epilogue converts completed FP32 TMEM accumulators to FP16. Two output slots can remain live, with operand residency limited to the input ring and output registers limited to the active epilogue. A and B payloads total `2 × stages × (tile_M + N) × tile_K = 192 KiB` per CTA at either starting preset, so at most one staged CTA fits per SM before adding barriers, alignment, and compiler overhead. Account for both TMEM slots and allocator rounding and check the actual opt-in allocation. The persistent grid is bounded by the tile count and the effective SM count from §0.

### D0.4 staged MMA schedule and live sets

[MEASURED, locked GB300 card-runner probe `rsi-d02-staged-contract.Ke6PqIRl`, seed SHA-256 `6e48da7cde42d44e01ad71c6d3ec82075a64f42bdbdfed7f6b08ab5f65ad62d1`] The 64-row preset ran `wl23` and the 128-row preset ran `wl7`. Both passed synchronized execution and the card judge. Rung A is the printed Gluon signatures with the actual wait phases, copy order and commit targets from the compiled specialization. Rung B is the emitted PTX and matching SASS order, with a probe PASS on the binaries captured from those launches. Both reported zero spills.

| Role and segment | Issue order, wait target and latency-hiding relation | Coexisting fragments and control state | 64-row cap | 128-row cap |
| --- | --- | --- | ---: | ---: |
| Producer, release and fill | Wait for the previous occupant of the selected input stage to retire. Set the current filled barrier's transaction count and issue A then B TMA to that barrier. Filling a later available stage can proceed while MMA uses an earlier stage. | Shared A/B payload stages, TMA descriptor and coordinate state, slot/phase and barrier addresses. | 34 | 25 |
| MMA worker, acquire and publish | Wait for the prior occupant of the output slot to be released, then wait per K step for the current input stage's filled phase. Issue the descriptor-fed MMA burst and commit retirement of that stage. The K loop can advance when the next stage is ready. After the final burst, commit completion to the current output slot's done barrier. | Current shared A/B descriptors, MMA and TMEM addressing, producer/consumer ring state and predicates, with the running FP32 accumulator in TMEM. | 46 | 41 |
| Epilogue, readiness and read | Wait for the current output slot's done phase, issue its TMEM read and satisfy the load wait before consuming the fragment. The MMA worker can progress on a different available output slot when the CTA has another tile. | TMEM slot handle, output coordinates and predicates, and the current readback of 64 or 128 FP32 words per thread, respectively. | 26 | 22 |
| Epilogue, conversion and store | Release the current output slot after the read completes, ahead of global stores. Packing may straddle release and ends the raw FP32 lifetime pair by pair. The slot can be recycled independently of the tail-masked FP16 stores. | Remaining unconverted readback words, transient packed FP16 output, output addresses and tail predicates. | 44 | 76 |

[MEASURED, same probe] The respective cubins issued 4 and 2 physical TMA loads for the A/B stage and 8 and 4 MMA instructions per K step. The caps are peak simultaneous live word counts per role and segment, summing general-purpose and warp-uniform registers at each instruction. Count the latter once per warp. The counts include packed FP16 payload and exclude predicate bits and raw FP32 accumulator words. The disassembler required a register-count metadata adjustment on an inspection copy. Instruction bytes matched the launched cubins, which supplied the actual resource and spill readings.

[MEASURED, same-source compile-only recheck] Both SM100a cubins matched the instruction encodings of the respective SM103a cubins. The compiled presets use 256 threads per CTA, 196,852 and 196,884 bytes of dynamic shared memory plus 1,024 static bytes each, and 128 and 256 TMEM columns, respectively. The resource reports show zero local bytes. B200 runtime conformance remains part of the official evaluation.

[ESTIMATE, preset grid arithmetic] Each staged card view assigns a single output tile per CTA under the current grid, so output-slot overlap describes the dependency available to a CTA with another tile. The local probe checks the slot's acquire and release edges on the card views, while the input ring provides the within-tile overlap opportunity.
