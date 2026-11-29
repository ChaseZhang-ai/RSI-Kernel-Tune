# rsi-fb-007 milestone

## 0. Problem statement and target

- **Operator** — dense GEMM with a transposed weight operand. The fixed FlashInfer workload group is listed in the Worked Example.
- **Reference and judge** — official SOL-ExecBench scoring baseline in `arch_baseline.json`. The card's definition reference supplies the correctness golden. Run the unchanged `eval/bench.py` for evaluation and use `eval/ncu_run.py` as the profiling entry point when collection is available.
- **Timing boundary** — one device call from first to last kernel activity (`cupti_kernel_span`), aggregated by geometric mean across the complete card. See `window.toml` for the input/output boundary.
- **Baseline** — [MEASURED, official B200 board] `0.016594995338012168 ms` in that window. The target is the board's SOL-time geometric mean over the same workload set.
- **Target hardware** — NVIDIA B200, SM100/SM100a, [MEASURED, repository target profile] 148 SMs. [ESTIMATE, repository peak model] Dense FP16 tensor ceiling 2,500 TFLOP/s and HBM bandwidth ceiling 8 TB/s. Use GB300 (SM103 locally) for compilation, smoke and correctness. Select performance candidates using B200 evidence.
- **Scheduling and resource limits** — enforce the B200 envelope in `prior/HARDWARE.md` for every launch and tuning range. Check compiled metadata and concurrent CTA allocations for shared memory, registers, warps, threads, CTAs and TMEM. Count harness and native allocations against the HBM cap. For persistent scheduling, use the smaller of `FK_TARGET_SMS` and the queried device count when the override is set, and the queried count when it is absent.

target_ms: 0.0060404858 [MEASURED, official B200 board SOL-time geomean]
target_window: device

## 1. Problem contract (Math Spec)

- **Inputs** — FP16 matrices `A[M, K]` and `B[N, K]`. On the card both are row-major, with the reduction axis contiguous. Each row of `B` is an output column's weight vector.
- **Output** — row-major FP16 matrix `C[M, N]`, supplied by the caller. The destination-passing interface is `run(A, B, C)`. All logical output elements must be written and inputs must retain their values.
- **Definition** — `C[i, j] = FP16(sum_k A[i, k] × B[j, k])`, where the sum is over the complete reduction axis. Compare values with the card's definition reference using the official judge.

## 2. Decision DAG + phase order

| Phase | Decision | Closing gate |
| --- | --- | --- |
| M0 — Establish a runnable foundation | D0.1 → D0.2 | M0-gate |

- **Order** — D0.1 covers the launch preflight, D0.2 checks the schedule and live-set contract, and M0-gate evaluates full-card correctness and topology closure. Begin speed tuning only after M0 passes.
- **Architecture reference evidence** — the board archive provides complete device-time coverage and the reference timing above. It carries no NCU signature. The latest B200 campaign submission provides a launch-coverage comparison for the smoke focus cases.

## 3. Decision details

### D0.1 Source-matched launch and coverage foundation

- **Action** — Compile and synchronously launch the current seed lineage through the frozen destination-passing dispatch under the B200 limits, beginning with the prior runtime-error workloads listed in the Worked Example. [VERIFY: correctness]
- **Purpose** — Check partial row tiles and pipeline completion on the implicated dispatches before separating launch failures from numerical errors at M0-gate.
- **Trigger condition** — No evaluated student iteration exists and the latest official trial returned runtime errors with empty diagnostics on the focus workloads.
- **Cost** — Focused GPU compilation and smoke, followed by a whole-card smoke certificate and one gate evaluation. Persistent dispatch may require fewer workers locally to match the B200 scheduling budget.
- **Depends on** — None. This is the root decision.

| Contract | D0.1 build self-check |
| --- | --- |
| Source and launch provenance | Hash the exact imported kernel source. Record the hash, workload ID, chosen dispatch, device and effective worker cap with the compile and synchronized launch outcome. Match an official failure to its archived source hash when that source is available. A reading on a different hash characterizes that tested candidate. Refresh the certificate on the exact proposed gate tree. |
| Seed dispatch and precision | Keep the existing dispatch and CTA-local FP32 reduction or accumulation with an FP16 output. The persistent path keeps staged operand tiles in shared memory, accumulators in CTA-owned tensor memory and an output staging tile on its TMA store branch. The direct-store branch owns its row mask. There is no cross-kernel intermediate. |
| Persistent handoff | [SYNC: mbarrier-pipeline] The existing operand producer feeds a staged ring, the MMA role consumes ready stages and releases them for reuse, and the epilogue consumes completed accumulators before releasing their slots. Check that the edge tile completes through both the direct and staged epilogues. [GATHER: none] Operand addresses are affine. [PHASE: none] The seed has no pair of same-role consumer warpgroups to phase. |
| Schedule and bounds | The seed queries the physical SM count. Enforce the override in its persistent launcher before any local launch that would exceed the B200 worker cap, and record the resulting source hash. Audit B200 limits before launch, including opt-in shared memory and concurrent resource use. Use runtime architecture selection for the exported source and check SM100 compatibility. |
| Failure evidence | On an error, record the first failing workload, dispatch, source hash and failure stage (compile, launch or synchronization). For a reproduced tail failure, check descriptor extents, load/write bounds and completion of the relevant epilogue before making a targeted repair. Repeat focus smoke after each repair. |

### D0.2 Pair tile wait targets with segmented live-set budgets

- **Action** — On the source-matched D0.1 candidate, build a paired schedule and live-set ledger for each dispatched asynchronous variant and verify it with a focused GPU probe and compiled evidence. [VERIFY: correctness]
- **Purpose** — Establish which work can advance under each in-flight operation and bound the register cost of that overlap before freezing the topology.
- **Trigger condition** — D0.1 has a synchronized launch certificate and its topology is up for M0 review. The official B200 archive has device timings and lacks the paired topology evidence.
- **Cost** — A schedule trace and a compiled live-range analysis per distinct asynchronous dispatch, with GPU checks of startup, steady state, slot reuse and exit. Charge registers, shared memory and tensor memory to concurrent CTAs under §0.
- **Depends on** — ⇐ D0.1 for the candidate hash, dispatch inventory and launch evidence.

| Contract | D0.2 build self-check |
| --- | --- |
| Tile and overlap | For each segment and role, record every consumer wait's target tile, its reduction slice or output segment as applicable, its ring slot or phase, and the issue iteration relative to the waiter. Record the prologue pre-warm depth in issue beats and intentional drains. Name the MMA chain, operand copy or output store in flight and the independent work issued before that operation's completion wait. Measure the issue-to-wait relation across slot reuse and the final tile. |
| Seed candidates | [ESTIMATE, prior/submission.py] Check the MMA wait on the current reduction slice's operand copies and the older output tile when recycling an accumulator slot. Check whether operand copies for the next slice advance during the current MMA chain. Check the epilogue wait on its own output tile's MMA chain. For the staged store, check whether the next segment's tensor-memory read and conversion advance while the preceding segment's store is in flight, before the staging slot is reused. Record the direct-store path separately. |
| Fragment set and cap | On the same rows, enumerate the measured coexisting fragments by role and storage, including accumulators, operand or output fragments, addresses, predicates and barrier state where live. Derive each segment's non-accumulator cap from the measured peak in 32-bit words per thread and the B200 residency budget. Record the measured peak and cap separately and label any inferred cap [ESTIMATE] with its assumptions. Count converted output data and transient copies in the budget and end the upstream fragment's live range at conversion. Cite the exact source hash, dispatch, architecture and job for each [MEASURED] row. |
| Falsification and spill | A wrong wait generation, an empty claimed overlap window, a live set above its cap or spill falsifies the candidate ledger. For pressure, first shorten address and predicate lifetimes, then end stale conversion temporaries at last use. If measured spills persist, return the offending segment and resource evidence to meta for a topology ruling. |
| B200 reference evidence | Track the missing B200 schedule trace, per-segment fragment sets and caps, and `tensor_pct` as open evidence with the teacher at M0 review. Reconcile those readings for matching dispatches and workload scope before freezing the topology. Identify GB300 probe evidence and SM100 cross-compilation evidence by their respective sources. Use a matched B200 reference reading to set the overlap utilization floor if collection becomes available. |

### M0-gate

- [ ] **Entry prerequisite — whole-machine smoke.** The gate source hash has a passing GPU smoke certificate covering every official workload at its real shape, starting with the Worked Example focus list. Every dispatch compiles and its launch synchronizes. Record this launch-only probe as `PROBE PASS max_diff=n/a` once all launches finish, with per-workload evidence attached.
- [ ] **Architecture conformance.** Attach the effective persistent worker count and compiled or derived resource usage for each dispatched kernel variant. The build and launch evidence must satisfy the B200 envelope in §0, including the concurrent CTA budget. [VERIFY: correctness]
- [ ] **Mechanism-verification line — tail completion.** [VERIFY: correctness] In a focused GPU check on the gate source, initialize the destination to a sentinel NaN and verify that every logical element in each focus workload's final row tile is overwritten and finite after synchronization. [ESTIMATE] Require successful tail completion in all focus cases. [MEASURED, official B200 submission 106680] None of those cases returned a timing on the earlier source. The board archive and configured run lack a `stall_barrier` reference or collection path, so use the observable launch and output check for this gate.
- [ ] **Full-card correctness.** Pass the unchanged official judge on every workload, including the focus cases, with full workload scope. A scoped probe cannot close the gate. [VERIFY: correctness]
- [ ] **Mechanism-verification line — wait targets and live sets.** [VERIFY: correctness] Attach the D0.2 probe verdict and compiled evidence for the exact gate source. [ESTIMATE] Require each probed wait to resolve its declared tile generation, each claimed overlap interval to contain the named work, and each segment to meet its non-accumulator cap with zero spill. Record the launch and correctness outcomes independently and keep topology closure open while the paired B200 reference evidence is outstanding.

| Gate ruling | Required treatment |
| --- | --- |
| PASS | Record one line with the passing reading and its `[MEASURED, job <id>]` provenance. |
| DEFERRED | For an eligible performance line, require measured reachability by the reference in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named receiving milestone. The final structural gate must close or rule INFEASIBLE on any deferral. M0 correctness and structural completion are binary. |
| INFEASIBLE | Apply the Rules section's metric-by-metric comparison and meta stop criterion. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

## 4. Known dead ends

The student ledger is empty. The campaign's partial B200 results are evidence for focus-case selection.

## 5. Global correctness / performance gate

- **Correctness** — run `eval/bench.py` on the full card (unset `FK_LB_WORKLOAD_SCOPE`). Preserve its output shape, dtype, finite-value and integrity checks. Use the exact card tolerances in the Worked Example.
- **M0 acceptance** — require every smoke, resource, tail and official correctness check in M0-gate. Record timing as context without an absolute M0 time cutoff.
- **Official performance** — require full coverage and judge progress using official B200 SOL and the device-window target in §0. Compare complete, same-window readings against the board baseline. Keep the strongest confirmed full-coverage B200 artifact.

## 6. Rules

- **Delivery granularity** — build substeps use compile and probe self-checks. Submit M0-gate as its own ledger row. Record one measurement per evaluated commit with its source. Record unevaluated build steps as NEUTRAL. Beyond-noise regressions outside declared companion groups are reverted. For a multi-decision commit, join IDs with `+` and record shared budgets and knobs. Attribute the verdict to the bundle and unbundle before retrying an unchanged failure.
- **Build failure path** — smoke each newly mounted high-risk mechanism separately. If the same multi-decision bundle fails whole-machine twice in a row, unbundle before resubmitting and use the conservative fallback only in response to that trigger. Use the placeholder and restoration ledger protocol in `agent/student.md`. Clear the ledger before the gate.
- **Evidence** — mark observations `[MEASURED]` with job or board provenance and predictions or calculated budgets `[ESTIMATE]` with assumptions. Freeze the signature and resource topology when M0 closes.
- **Source access** — permitted inputs are this milestone, the workspace seed, the card's public contract and evaluator, declared `prior/` material and `hw_kb/triton/`. Read permitted public technical material and describe mechanisms in original words. Respect licenses when reusing prior code. Reference implementation trees, sealed sources and teacher-only outputs are forbidden. Apply the workspace source and integrity guards and reject prohibited copying. Keep requests and submitted changes within the card's integrity rules.
- **INFEASIBLE** — show which gate metric cannot be reached with a measured reference comparison and a counter-proof of reachability. Reference success under the same resources rules out this verdict. Stop only through meta diagnosis `cause_class: INFEASIBLE` when reachability is BLOCKED and the optimistic floor exceeds the target by the policy margin.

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

| Fixed card scope (declared in `eval/leaderboard/problem.json`) | Values |
| --- | --- |
| `N`, `K` | 4096, 4096 |
| `wl0`–`wl16`, in order | `M = 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128` |
| `wl17`–`wl29`, in order | `M = 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24` |
| `wl30`–`wl42`, in order | `M = 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15` |
| Judge (configured in `eval/leaderboard.py`) | All 43 workloads pass. For each output the matched ratio must be at least 0.99 under `abs(C - ref) <= 0.01 + 0.01 * abs(ref)`. |

| First smoke checks | `M` | [ESTIMATE] Seed dispatch and row-tile tail, derived from `kernel.py` |
| --- | ---: | --- |
| `wl17` | 120 | Direct predicated store, row tile 64, final 56 valid rows |
| `wl38` | 70 | Direct predicated store, row tile 64, final 6 valid rows |
| `wl39` | 2053 | Staged TMA store, row tile 128, final 5 valid rows. Apply `FK_TARGET_SMS=148` locally. |

- **Campaign provenance** — [MEASURED, official B200 submission 106680] 40/43 timed. The three focus IDs returned `RUNTIME_ERROR` with empty diagnostics. Its source SHA-256 is `763ee6e0ef418c1e5766aec201f80c0c0e4a1e36aacb352c45d5b29f0a7c38f6`.
- **Seed provenance** — [MEASURED, local file checksum] `kernel.py` and `prior/submission.py` both hash to `425efe2541b63d7b2850bb5b058284af70b0993006d3a4043b830f18ee81345a`. [MEASURED, official B200 submission 106593] This hash has a reported partial SOL of 0.395836 with 41/43 timed. [MEASURED, campaign board snapshot] The leader is 1.0 and the campaign has no confirmed full-coverage score.
