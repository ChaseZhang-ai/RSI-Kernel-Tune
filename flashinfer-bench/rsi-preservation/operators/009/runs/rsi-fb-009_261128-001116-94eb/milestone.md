# rsi-fb-009 milestone

## 0. Problem statement and target

- Scope — dense FP16 GEMM for the complete SOL-ExecBench FlashInfer card in `eval/leaderboard/problem.json`.
- Architecture timing anchor — [MEASURED, `arch_baseline.json`] official B200 board `T_b` device geomean **0.020025820182257865 ms**, aggregated across the full card using `cupti_kernel_span`. This is the board scoring baseline. The definition's eager PyTorch reference is the value judge. The run has no reference NCU signature.
- Equivalence — [MEASURED, card `T_SOL` readings] the configured stop threshold below is the full-card device geomean of `T_SOL` (equivalence ratio `geomean(T_b) / geomean(T_SOL)`). [MEASURED, `prior/B200_CAMPAIGN.json`] The official objective is the public B200 leader's **1.0 SOL**. Official SOL and the local device-time gate are separate readings.

target_ms: 0.0086476865
target_window: device

- Hardware envelope — [ESTIMATE, ceilings from `prior/HARDWARE.md`] target B200 SM100/SM100a, 148 SMs. GB300 SM103 is the local build, smoke, correctness, and diagnostic device. Use a B200-normalized ceiling of 1.0 for the same operation, precision and instruction path.
- Launch and memory budget — [ESTIMATE, B200 ceilings from `prior/HARDWARE.md`] 48 KiB default/static shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM, including padding, dynamic storage and concurrent CTAs. Respect 65,536 32-bit registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. Cap clusters at 8 CTAs unless explicit SM100 support and opt-in are established. Budget 512 TMEM columns per SM including allocation granularity and concurrent CTAs. Keep total HBM, including runtime headroom, within 180,000,000,000 bytes. Apply the strictest compiled residency limit.
- Scheduling — clamp the framework's `FK_TARGET_SMS` override to the queried SM count for persistent grids, split counts and per-SM workspaces. Use the queried count when the override is absent. Derive target architecture at runtime and check the portable SM100 export.

## 1. Problem contract (Math Spec)

- Interface — destination-passing `run(A, B, C)`; same-device FP16 inputs `A[M,K]` and `B[N,K]`, and preallocated FP16 output `C[M,N]`.
- Values — for each output element, sum `A[m,k] × B[n,k]` over the reduction axis, equivalent to the card's `torch.matmul(A, B.T)`. D0.1 uses FP32 accumulation and converts at the FP16 store. Honor the input and output views and the card's integrity checks.
- Timing boundary — use the card's original inputs, output allocation convention, and device window in `window.toml`. Keep the original workload selection and judge for official evaluation.

## 2. Decision DAG + phase order

| Phase | Entry | Goal | Closing gate |
|---|---|---|---|
| M0 | `D0.1` (root) → `D0.2` | Establish the verified seed, qualify a source-matched coverage repair, and verify the selected routes' resource topology. | `M0-gate` |

## 3. Decision details

### D0.1 — Restore the runnable foundation with source-matched coverage

- **Action** — Retain the confirmed seed as the control, replay the reported failures against their exact exports, and qualify an independent seed-derived candidate with a single route-local change.
- **Purpose** — Recover a runnable first milestone and distinguish host dispatch or descriptor setup, specialization/compile, asynchronous launch, and numerical failure before attributing a B200 bottleneck.
- **Trigger condition** — The lineage has no first gate, and official `107614` [MEASURED, SOL Bench] scored 0.350891 with two runtime errors while `107417` [MEASURED, SOL Bench] scored 0.382119 with one. Inspect the strongest incomplete result first and replay the latest completed trial's failing cases in the same diagnostic round. Use the exact pairings in Worked Example.
- **Cost** — Separate target compiles and synchronized GPU launches per replay case, then a full-card smoke and correctness evaluation. Preserve the seed's one-launch destination-passing topology, FP32 reduction and single final conversion [ESTIMATE, `prior/submission.py` source contract]. A route repair can cost extra masking, lose descriptor throughput, or change residency. Check compiled metadata and the B200 ceilings before evaluation. Falsify the repair if its claimed route change is absent, a launch fails, resource use exceeds a ceiling, or card correctness fails.
- **Depends on** — None (M0 root).

#### Construction and topology contract [VERIFY: correctness]

| Step | Required evidence |
|---|---|
| Pin the control | Match the active starting `kernel.py` to `prior/submission.py` and the recorded official seed hash. Preserve the verified artifact while work proceeds in a separate candidate commit. Check the current campaign, pending hashes, and recent variants. |
| Replay the failed exports | Request a GPU diagnostic probe using the hash-matched coordinator exports as opaque, read-only replay controls. Verify each hash, then use the card's input construction for the exact UUID against its submitting export and the seed. For each, capture the selected kernel, dtype, shapes, tensor strides, storage offsets, pointer alignment, descriptor prerequisites, toolchain/target, and grid, launch options and compiled resource metadata. Log the stage and error if any. Compile the actual selected specialization for SM100 separately, then run the same case locally on SM103 and synchronize immediately after launch. Apply the same checks with the harness's shifted allocations. Record successful local replays as local observations and keep the official cause unresolved if no failure or incompatibility is reproduced. |
| Bound the independent change | Change one route prerequisite or specialization on the seed and preserve the DPS signature, fresh-input semantics, and other route selections. If a concrete descriptor prerequisite fails, test a stride-aware pointer alternative using a general layout/alignment or launch predicate. If replay and a one-variable differential probe leave the cause unresolved, a distinct [ESTIMATE] candidate may change the raster row tile only for partial row tiles to reduce padded work. Require a lower padded-row count and check the resulting CTA waves under the B200 budget before selecting a tile. Reject a duplicate of the pending broad guarded-dispatch trial or a recent variant. |
| Preserve resource topology | One CTA owns an output tile, with one device launch per call and zero inter-kernel scratch bytes [ESTIMATE, seed dispatch and DPS contract]. FP32 output accumulators remain local to the owning CTA through the final conversion. Keep seed tile geometry, warp roles and staging for unaffected routes. The legacy persistent path uses an existing stage-local A/B TMA feed, MMA-consumed operands, TMEM accumulators and a shared output tile for writeback [ESTIMATE, seed source inspection]. Preserve its issue and handoff topology and bound the launch with the SM budget. No MMA-to-MMA cross-kernel or chained-operand intermediate exists, so the intermediate consumption-path ledger is **none**. |

- Dispatch-repair scope — [SYNC: none] [GATHER: none] [PHASE: none] for the new dispatch condition and pointer variant where applicable. The legacy persistent kernel remains an existing implementation with its own mbarrier pipeline, outside the change under test.
- Mount an introduced launch-sensitive mechanism individually and smoke it before introducing another. Record the route and evidence in the D0.1 delivery, with the gate recorded separately.

### D0.2 — Verify access atoms and the issue-order and live-set contract [VERIFY: correctness]

- **Action** — Extend the exact-export replay with a probe that derives the buffer access atoms and paired schedule and live-set contract from the selected SM100 specialization.
- **Purpose** — Determine whether a failing case diverges at dispatch or crosses an unsafe shared-memory handoff, tile wait, or fragment lifetime, so any repair targets the observed failure stage.
- **Trigger condition** — D0.1 supplies the source-matched route and launch records, and a runtime failure report leaves the failing handoff or stage unresolved. Start with the most recent and strongest incomplete trial in Worked Example. Use the guarded-dispatch failures as the diagnostic matrix and the recorded exact-export raster replay as the positive local control. Replay each case with its submitting export and the verified full-coverage seed, using the original and shifted card allocations.
- **Cost** — Exact SM100 cross-compiles, artifact inspection, and synchronized SM103 replays. Apply the B200 residency limits in §0 to concurrent CTA shared memory, registers and TMEM. Reuse a topology row only when the route, specialization and SM100 artifact match. If a measured mismatch motivates a repair, test one distinct route-local change against the same inputs and check full-card correctness. A matching route and handoff across the paired cases falsifies that differential hypothesis and leaves the official cause open.
- **Depends on** — ⇐ D0.1.

| Probe record | Required evidence |
|---|---|
| Route and buffer faces | Key each record by export hash, workload, input view, selected specialization and target. For each shared-memory exchange buffer, record owner, lifetime, endpoints, and separate producer-write and consumer-read instruction families from the SM100 binary. Report no exchange only when the artifact supports that finding. Record the exact operand and accumulator precision path from the same artifact. |
| Paired schedule and live-set rows | For each role and segment, record the issue order, in-flight work during the segment, and each wait's tile or stage, issuing iteration and readiness/reuse condition. Record how many tiles or stages the prologue pre-warms and what the final drain waits for, where applicable. In the same row record coexisting operand, accumulator, conversion, address and predicate fragments, their storage classes, and a non-accumulator cap in live 32-bit register words per thread for that role and segment. Derive the cap from the matched SM100 live ranges within the B200 residency budget. Track accumulator storage separately and verify the upstream fragment dies after conversion at its last use. |
| Evidence and falsification | Cite each observed atom, dependency and live-set bound as `[MEASURED, job N]` with the relevant SM100 artifact. Label the SM103 launch outcome separately. An archive that stops before launch gets the measured failing stage and an explicit evidence gap for anything the probe cannot inspect. On a candidate cap overrun or spill, end upstream fragment lifetimes at conversion, then rematerialize cheap address or predicate values if needed and remeasure. A remaining overrun or spill falsifies the proposed schedule and live-set pairing. |

- For an applicable supply-order or wait variant, fill the report ladder `[EXPR: A=<verbatim DSL symbol and used value> | none(<verbatim op signature>); B=<verbatim lower-level surface> | none(<absent footprint or compile error>); C=toolchain-limit | -]`. Print A in a probe and support B with a certified SM100 mechanism or a recorded `PROBE PASS`. Record `C=toolchain-limit` only after both A and B have measured absence. Verify the issue-order or wait-target relation directly with the keyed probe verdict and keep the SASS transcription as report evidence.

#### M0 Gate (`M0-gate`)

- [ ] **Entry prerequisite** — a whole-machine smoke certificate on the candidate tree. Every selected kernel lowers at its real card specialization and completes a synchronized launch on the full card, including the replay cases. Record separate SM100 compilation and local SM103 launch outcomes.
- [ ] **Correctness and conformance** [VERIFY: correctness] — the unmodified SOL judge passes on the entire card with the DPS and FP16 output contract in §1, and the recorded launch metadata satisfies the B200 limits in §0. Check compiled resource metadata where exposed and include the bytes/columns and concurrency calculations used for the resource bound.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — the executed route and launch trace agree with the declared eligibility predicate on every replay and covered route boundary. A synchronized original-call test records [ESTIMATE, single-launch seed topology] one device kernel and zero inter-kernel scratch buffers per valid call, with zero selections of a route whose prerequisites fail. Record both sides of any changed predicate and validate against the definition reference. [MEASURED, official `106595`] The control completed 25/25 workloads. Use the probe verdict and route trace for candidate evidence because the board baseline supplies timing and no route or NCU census. A passing end-to-end result with a route mismatch leaves this gate open.
- [ ] **D0.2 mechanism-verification line** [VERIFY: correctness] — a source-matched `PROBE PASS` reproduces the control route and checks the candidate's selected SM100 specializations on the diagnostic cases against the declared atom pairs and issue-to-wait edges. Require every applicable pair and edge to match, each segment to fit its declared non-accumulator cap, and a synchronized, correct candidate replay. The probe must identify any missing producer, premature buffer reuse, or newly drained overlap window on a route where the matched baseline shows work in flight. Attach the replay stage or verdict for each archive and leave unresolved official causes explicit.

Report a clean **PASS** in one line with `[MEASURED, job N]`. **N/A** removes a structurally inapplicable line identified at runtime. **DEFERRED** requires a measured same-envelope reference hit, measured non-response to this phase's levers with a mechanism explanation, and a named later gate with a falsification check. Correctness and structural completion are rigid. This is the last defined gate, so resolve all required lines here or bring an **INFEASIBLE** case to meta under §6.

## 4. Known dead ends

- [MEASURED, `run.log` and empty ledgers] Iteration 0 exited before any GPU evaluation because the active milestone was missing. The current run has no measured dead-end kernel changes.
- [MEASURED, `prior/B200_CAMPAIGN.json`] The two official incomplete exports are replay evidence. The reported runtime status supplies no failure-stage detail.

## 5. Global correctness / performance gate

- Correctness — require the unmodified judge for every workload and the original integrity checks. The card has no per-workload tolerance overrides. [ESTIMATE, configured judge in `eval/leaderboard.py`] At least 0.99 of output elements must satisfy `|C − ref| ≤ 0.01 + 0.01 × |ref|` on each judged workload, subject to the judge's original sanity checks, including finite values and the all-zero check. Preserve original inputs and output ownership.
- Performance — report the complete device-window geomean and the ratio to the board `T_b` anchor in §0. M0 uses correctness, architecture conformance and mechanism checks. The global RSI stop threshold is `target_ms`. Use official B200 full-card SOL to rank and promote candidates against the control, and use local results for compatibility and diagnostics. Keep the strongest verified full B200 result available while independent qualifying work proceeds.

## 6. Rules

- Land delivery at any granularity consistent with the DAG. Record `M0-gate` as its own acceptance row. Build substeps receive a compile and GPU probe self-check and a NEUTRAL checkpoint until first green. After green, evaluate each changed tree and apply the measured performance ratchet with the harness noise tolerance. An official B200 result governs official promotion.
- Declare shared budgets and knobs for any multi-decision bundle and log its composite decision ID. If the same bundle fails twice in a row, unbundle it before retrying. Freeze the signature and resource topology at M0 closure.
- Mark measured claims with their job or official submission and estimates with their basis. Keep the original harness and integrity checks intact.
- Read the card, current workspace sources, declared `prior/` material, and applicable `hw_kb/triton/sm100/` entries. Use the coordinator exports identified below only as replay inputs and consume their probe readings. Oracle/competitor implementations and configured `ref_source_paths` are forbidden. Reuse prior code only when its license permits it. Public material may inform the mechanism in your own words. Reject copied online code in milestones, KB entries and probes, and reject kernel implementation bodies in milestones. Follow the KB GPU certification rules for interface guidance.
- INFEASIBLE requires a metric-by-metric reference comparison and the reachability counter-proof in POLICY. Only meta's `cause_class: INFEASIBLE` can stop the run on that basis.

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

- [MEASURED, board card] `N = 5120`, `K = 2048`, and 25 workload UUIDs with row counts from 1 to 16,294. Use all entries in the card's `group`. The local scheduling override is 148 SMs [ESTIMATE, configured B200 ceiling in `prior/HARDWARE.md`].
- [MEASURED, official `106595` and verified source hash] Control scored **0.395232 SOL**, **25/25** timed. Source `prior/submission.py` and the starting `kernel.py` both hash to `5114cf13bae2cb134b23b96ad7f9c86b54c218033fedf608f41d3917a71ebdbe`.
- [MEASURED, official `107737` and verified source hash] The guarded-dispatch export completed at **0.317597 SOL**, **20/25** timed. Compare any proposed repair with that entry and `recent_rsi_variants`.
- Archived failure exports are available in the local coordinator spool at `/home/dc/RSI/.fleet/rsi/spool/009/<source-sha256>/submission.py`. Use the following exact source and workload pairs [MEASURED, card, campaign and verified archive hashes].

| Replay order | Official submission | Timed | Workload | Row count | UUID | Source SHA-256 |
|---|---|---|---|---:|---|---|
| 1 | 107417 (0.382119 SOL) | 24/25 | wl9 | 64 | `1d7f3a89-3639-413c-b8e6-4007c90b320c` | `ec3b9268e2affbdd9b09eb7d937ba636e2ed7a2af15849d2d1218c5af426b964` |
| 2 | 107614 (0.350891 SOL) | 23/25 | wl6 | 172 | `f1f0557b-06ca-4d5d-ad0d-c8bb33cd708b` | `170a65f1f596a815b008fe4f3ef46fe2c9fa3424918cafb19c878e3087ddeb9d` |
| 3 | 107614 (0.350891 SOL) | 23/25 | wl13 | 4 | `a31da9a2-850c-4c98-a13a-a7fab92bc21b` | `170a65f1f596a815b008fe4f3ef46fe2c9fa3424918cafb19c878e3087ddeb9d` |

#### D0.2 diagnostic cases

- [MEASURED, job 1795825317] The existing `107417`/wl9 replay above is the control. Both input views selected `raster_gemm`, compiled for SM100 with 131,120 shared bytes and 64 TMEM columns per CTA, and synchronized on SM103. Use these observations to check replay identity and extract the atom and schedule/live-set rows from the exact SM100 artifact in the new probe.
- [MEASURED, official SOL Bench results and verified archive hashes] Replay `107791` first at **0.387096 SOL**, **24/25** timed, using SHA-256 `902d4962b9aa758b93494e3637106b048c2c516c01f4ef63cb060776289b00ec`. Then replay the `107737` cases using SHA-256 `4378a1000501eda1c1a8a21974268bf5c81d2c09173cfbb78f1ec206f4c528b5`. Use the archive path convention above.

| Official submission | Workload | Row count | Official runtime-error UUID [MEASURED, SOL Bench and card] |
|---|---|---:|---|
| 107791 | wl10 | 63 | `c7b9632f-de06-427b-b979-9ada3a011fa0` |
| 107737 | wl3 | 17 | `7b579664-05e4-4b3d-8a3c-9512309ed30a` |
| 107737 | wl8 | 12251 | `451a49fc-9c9d-4ecb-a0a0-f41406df708f` |
| 107737 | wl11 | 2 | `02922cc8-6ba6-4653-b56b-b82c6fac3859` |
| 107737 | wl13 | 4 | `a31da9a2-850c-4c98-a13a-a7fab92bc21b` |
| 107737 | wl23 | 8828 | `046247e6-9df1-4575-88f9-52948a88bdbd` |
