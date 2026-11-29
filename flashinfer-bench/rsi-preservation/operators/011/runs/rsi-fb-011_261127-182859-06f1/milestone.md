# rsi-fb-011 milestone

## 0. Problem statement and target

- **Operator** — Dense FP16 matrix multiplication with a transposed weight operand. The full fixed workload list is in Worked Example.
- **Reference** — Use the frozen card at `eval/leaderboard/problem.json`, the eager PyTorch definition for correctness, and the official B200 scoring baseline in `arch_baseline.json` for latency. Use `eval/bench.py` through `gpu_entry.sh` for the locked local run. The card's optional profiler entry is `eval/ncu_run.py`. This run has no reference NCU signature.
- **Hardware** — Target B200 SM100/SM100a and use GB300 SM103 for local compilation and correctness. [ESTIMATE] Nominal B200 ceilings for planning are 2.5 PFLOP/s dense FP16 and 8 TB/s HBM from the repository B200 peak table. Apply the launch and residency bounds in Worked Example.
- **Objective** — Match the public official B200 leader with the complete workload group timed. The local device-window target is the geometric mean of the frozen workload-level `T_SOL` values. Official SOL uses the board's workload-level scoring and requires a qualifying official result.
- **Baseline** — [MEASURED] B200 group device reference `T_b` is 0.07118616651002772 ms from `arch_baseline.json`. The target is 0.5557505464 times that reference, derived from the frozen board `T_SOL` readings. This is the run target. M0 qualifies coverage.

target_window: device
target_ms: 0.0395617509

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout |
| --- | --- | --- | --- |
| A | M × K | FP16 | Contiguous rows, K contiguous |
| B | N × K | FP16 | Contiguous rows, K contiguous |
| C | M × N | FP16 | Contiguous rows, N contiguous |

- **Equation** — `C[m,n] = sum_k A[m,k] * B[n,k]`, with the result stored in FP16. The correctness reference evaluates `torch.matmul(A, B.T)`.
- **Interface** — `run(A, B, C)` writes the complete result to caller-allocated C for every card workload. Preserve the card's inputs, output layout, calling convention and timing boundary.

## 2. Decision DAG + phase order

| Phase | Ordered delivery | Closing gate | Goal |
| --- | --- | --- | --- |
| M0 | `D0.1` → {`D0.2`, `D0.5`} → `D0.6` | `M0-gate` | Qualify the first runnable, source-identified launch topology on the full workload group. |

The coordinator can submit the export after the local gate evidence is complete. Official coverage on that export closes M0 for the campaign and is the prerequisite for any later speed-tuning decision.

## 3. Decision details

### D0.1 Qualify workload coverage on source-matched launches

- **Action** — Qualify the supplied launch paths with source-matched GB300 probes on the reported workload cases, then obtain official B200 coverage on the locally qualified export.
- **Purpose** — Establish a usable foundation on every workload and distinguish lowering, synchronized execution, numerical and timing-activity failures by source and workload.
- **Trigger condition** — Iteration zero ended before evaluation because the milestone was missing. The campaign records incomplete coverage with different symptoms on different source hashes. Start with the source and workload pairs in Worked Example.
- **Cost** — Isolated, locked GB300 checks, one full-group local qualification of the candidate through the existing gate, and a coordinator-run official evaluation.
- **Depends on** — None. This is the root decision.

**Qualification contract** [VERIFY: correctness]

- Match the source SHA-256 before each historical reproduction. On the existing locked GB300 runner, compile the specialization selected by the real card workload, call the public entry point, and explicitly synchronize. Then use the unmodified card judge for a numerical check of that workload. For missing timing activity, follow the synchronized and numerical checks with the card's timing path on the same workload. Record source hash, workload UUID, selected path, compile outcome, synchronized launch outcome, and judge result. Report the first failing stage and the accompanying error or timing-activity evidence. Use a fresh process after a device fault. Use the card's workload scope only for focused diagnosis.
- The coordinator supplies the archived export for its hash-matched check in an isolated runner job. The student can use the seed already in the workspace for its own check. If archived-source execution is unavailable, record that reproduction as unavailable and run the archived workload cases on the current candidate as additional coverage checks.
- Start the candidate from the admitted seed. Preserve the dispatch topology of direct reduction, tiled matrix multiplication and persistent matrix multiplication, and the FP32 accumulation role and FP16 output across paths. Preserve complete output ownership and keep scratch and synchronization internal to the selected kernel. Change the smallest implicated launch or portability contract when compile, synchronized launch, correctness, timing activity, or resource evidence identifies a defect. If local checks pass, record that the symptom did not reproduce and use the candidate's same-source official workload results to locate any remaining failure.
- For each selected specialization, record the launch count and geometry, role and scratch ownership, accumulator lifetime, shared-memory, register and tensor-memory budgets, and any output staging. In the seed's persistent path, the producer stages the operands in shared memory, the tensor-core consumer accumulates in tensor memory, and the epilogue stages the converted output for writeback. Verify the lifetime ordering by synchronized whole-entry probes and the resource ceilings by launch or compiled metadata where available. Freeze the qualified export's signature and resource topology at M0 closure. The intermediate consumption-path ledger is **none** because no MMA-produced intermediate feeds another MMA as a multiplicand.

### D0.2 Qualify the persistent pipeline handoffs and live sets

- **Action** — Complete D0.1's persistent-path qualification with the paired wait-target and fragment-lifetime contract below, using the admitted seed as the local topology reference.
- **Purpose** — Preserve independent operand supply and prior-tile writeback while the MMA consumer accumulates, within the measured per-segment working set.
- **Trigger condition** — Apply to every persistent specialization after its D0.1 launch qualification, including the first tile, stage wrap, accumulator-slot reuse and the last tile. The seed probe in Worked Example supplies the reference readings.
- **Cost** — The operand ring, alternate TMEM slot and single output staging region remain resident across their handoffs. Account for uniform address and descriptor words separately from per-lane data words, and apply the B200 residency limits to the aggregate allocation.
- **Depends on** — ⇐ D0.1.

**Persistent pipeline contract** [VERIFY: correctness]

| Segment | Issue order, wait target and eligible overlap | Fragments allowed to coexist |
| --- | --- | --- |
| Operand supply and startup | Start with the operand stages and accumulator slots available. Pre-warm the first complete operand pair before its MMA beat can issue. The loader can fill the remaining free stages concurrently. In each beat, wait for the last MMA use of the ring slot from the previous ring lap, then issue A followed by B under one readiness phase. The MMA for earlier beats can remain in flight while this pair is supplied. Keep the ring phase continuous across output-tile boundaries. | Ring address, phase and tile-coordinate state, plus descriptors. Both operand fragments reside in shared memory. |
| MMA issue and tile handoff | For output tile `t`, acquire its alternating TMEM slot using the epilogue release of tile `t−2` on reuse. For each K beat, wait for the A/B pair for that same beat, issued ahead by the loader. Issue the MMA beat and queue that operand slot's reuse signal behind the beat's last MMA. Publish tile `t` completion behind its final K beat. The loader can supply later beats and the epilogue can process completed tile `t−1` while tile `t` accumulates. | Shared operand pair, the active FP32 TMEM chain, the other tile's TMEM slot until release, and barrier, descriptor and address state. |
| Epilogue tile wait | The store role waits on completion of its own tile `t`, issued by the MMA role in that tile's iteration. It can prepare output coordinates before that wait resolves. Tile `t+1` may issue on the other slot while this epilogue proceeds. | Tile and slice coordinates, completion phase and address state. The data stays in TMEM until the completion handoff. |
| First output slice | After tile completion, start the first slice read from TMEM and wait for that read before consuming it in the FP32-to-FP16 pack. Before overwriting the shared output region, wait for the previous bulk store's read of that region, which targets the last slice of tile `t−1` at a tile boundary. The wait has no outstanding store on the first tile. | One slice of FP32 readback, its progressively packed FP16 replacement and output addresses. Each pack ends the upstream lifetime of the corresponding FP32 values. |
| Later output slices | In the same tile, overlap the preceding slice's bulk store with the current slice's TMEM read and packing. The shared-region reuse wait targets that preceding slice, and the TMEM read wait targets the current slice. Fence the staged packed output before its bulk store. The MMA role can continue its next tile throughout. | The preceding slice in shared memory, one current slice in registers during conversion, and addressing temporaries. Packed values end their register lifetime at the shared write. |
| Release and drain | Release tile `t`'s TMEM slot after its final readback and staged store issue. The following reuse targets tile `t+2`. At kernel exit, drain the final bulk store's shared read. | Release phase and store addressing state, with the final packed slice in shared memory for writeback. |

Use the [MEASURED] per-segment caps in Worked Example. If a cap is exceeded or local-memory sectors appear, first shorten packed-output lifetimes and recompute cheap address temporaries, then eliminate overlapping copies of the slice or descriptors. If the overage persists, report the segment and its wait target to meta. [ESTIMATE] Restoring the measured wait-target and fragment-lifetime pair together is the candidate for a separately priced reopen if the conformance probe exposes a mismatch.

**Conformance probe** [VERIFY: correctness] — On the D0.1 export, check the first use and reuse of both rings, including the producer phase across a tile boundary and the final store drain. Require a passing scoped synchronized card result, the stated issue and wait targets in the compiled schedule, and live-set readings within the corresponding caps in Worked Example. Check dynamic tensor activity and local-memory traffic at the gate.

### D0.5 Full small-row launch checkpoint

- **Action** — Use the delivered unmasked direct warp-MMA specialization for the exact full small-row tile.
- **Purpose** — Give the seed's failed workload a full-tile route with vector supply and FP32 accumulation.
- **Trigger condition** — Select the route when the input fills its row tile and the output-width and reduction tiles divide their dimensions. The matched case and checkpoint are in Worked Example.
- **Cost** — One accumulator tile per CTA, shared operand staging and an in-CTA output exchange.
- **Depends on** — ⇐ D0.1.

**Delivered checkpoint** [VERIFY: correctness] — The current run ledger records the synchronized memcheck and the subsequent full-group correctness KEEP. D0.6 consumes that checkpoint.

### D0.6 Close the resource-topology contract

- **Action** — Verify the matched resource-topology contract for the full small-row path and complete the persistent-path buffer ledger before closing M0.
- **Purpose** — Check that the operand and output paths, wait targets, and allowed register coexistence match their measured signatures before using this architecture for any further tuning.
- **Trigger condition** — D0.5 has a correctness KEEP and D0.2's paired schedule and live-set contract is available. Run the topology probe on the candidate tree at the Worked Example cases before submitting the standalone M0 gate.
- **Cost** — The direct path keeps one shared operand stage and reuses shared space for the output exchange. The persistent path retains its operand ring, TMEM slots and output staging region. Collect compiled segment data and workload-matched GPU counter readings.
- **Depends on** — ⇐ D0.2 and D0.5.

**Consumption and shared-memory ledger**

The MMA-to-MMA multiplicand ledger is **none** for both paths. Each FP32 sum feeds its next accumulation beat and then the FP16 output conversion. The direct sum stays in lane registers and the persistent sum stays in its owned TMEM slot through completion. Each row below identifies the produced value that endorses its shared buffer and its next consumer. The atom families are observed in the matched binaries cited in Worked Example.

| Path and shared buffer | Owner and live interval | Write atom | Read atom and consumer |
| --- | --- | --- | --- |
| Direct activation stage [SOURCE: smem] | CTA, from current-beat supply through the last activation fragment read | Vector shared store `STS.128` | Matrix load `LDSM` into warp MMA operand registers |
| Direct weight stage [SOURCE: smem] | CTA, from each current-beat supply slice through its last shared fragment read | Vector shared store `STS.128` | Matrix load `LDSM` into warp MMA operand registers |
| Direct packed output exchange [SOURCE: smem] | CTA epilogue, after final operand consumption until all output fragments are read | Matrix store `STSM` | Vector shared load `LDS.128` into the global-store layout |
| Persistent activation ring [SOURCE: smem] | Supply role produces, MMA role releases each slot after its last consumer beat | TMA bulk global-to-shared | Direct shared descriptor read by `UTCHMMA` |
| Persistent weight ring [SOURCE: smem] | Supply role produces, MMA role releases each slot after its last consumer beat | TMA bulk global-to-shared | Direct shared descriptor read by `UTCHMMA` |
| Persistent packed output stage [SOURCE: smem] | Store role owns one slice from FP16 pack through completion of the bulk store's shared read | Vector shared store `STS.128` | TMA bulk shared-to-global reads the staged result |

The persistent readiness, reuse, tile-completion and release phases use CTA-resident barrier state. Apply D0.2's current-beat and previous-use wait targets and its paired per-segment caps to the persistent rows.

**Direct issue sequence and live-set contract**

| Segment | Issue order and wait target | Fragments allowed to coexist |
| --- | --- | --- |
| Setup | Establish addresses and the output accumulator before first operand consumption. The first ready operand fragments belong to the first reduction beat. | Tile and address state, loop state and zero-initialized accumulator. |
| Operand supply and shared exchange | Issue the current beat's activation and weight vector loads. Stage and publish each current slice before its matrix loads. The barrier before a shared region is reused closes the preceding reads of that region, including the previous beat on loop wrap. Weight subfragments use the same stage in succession. | Register payload awaiting shared stores, already-read current-beat fragments, the running sum and addressing state. |
| MMA and fragment fill | Issue warp MMA with the current beat's loaded fragments. Interleave further matrix fragment reads for that beat among its MMA issues. At wrap the next beat uses the same stage after the previous beat's consumers have read it. | Current-beat fragments, the FP32 sum and addressing state. |
| Convert and write | After the final MMA, pack the FP32 partials to FP16. Each pack ends the corresponding FP32 register lifetime. Publish the packed matrix exchange before the vector shared read and global store. | During pack, remaining FP32 values, packed replacements and output addresses. After pack, only the packed values and store state. |

**Conformance probe** [VERIFY: correctness] — Match the candidate hash, workload and dispatched specialization. Require synchronized card correctness, the listed producer/consumer atom families and wait targets in the compiled report, and the paired segment caps in Worked Example. Record the disassembly and live-range readings as probe evidence. If a cap is missed or local-memory traffic appears, shorten packed-output lifetimes and recompute cheap addresses, then remove duplicate register fragments. Report a remaining mismatch at M0 with its segment and wait target. [ESTIMATE] Restoring a mismatched consumption path and its paired wait and lifetime contract is a candidate for a separately priced reopen.

### M0 Gate

- [ ] **Entry prerequisite** [VERIFY: correctness] — Hold a passing whole-machine smoke certificate on the candidate tree. All dispatched specializations in the complete card group must lower and complete synchronized launches at their real shapes. Record the launch-only probe verdict independently of numerical checks.
- [ ] **Correctness** [VERIFY: correctness] — Run the gate as the standalone `M0-gate` driver row. Require the unscoped full-group card judge and its required integrity checks to pass on the smoke-certified tree.
- [ ] **Architecture conformance** [VERIFY: correctness] — Match the smoke and gate to the same candidate tree and verify the selected launch and resource bounds on each path. Verify that the export preserves the card ABI and the SM100 path. Use the compiled metadata where available.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the gate tree, run the locked, scoped persistent-path probes from Worked Example. Require `tensor_pct` at or above each seed-derived floor and zero local load and store sectors, as measured on the seed. These floors catch loss of overlap and apply to the matched GB300 mechanism probes. Use the D0.2 wait-target and live-set evidence to diagnose a miss.
- [ ] **Architecture conformance** [VERIFY: correctness] — Require a passing D0.6 probe on the gate tree. Check the paired schedule and live-set contract, operand and output exchange faces, and B200 resource bounds at the matched workloads. Record the probe verdict with the standalone gate.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the matched direct-path GB300 case in Worked Example, require the reference-derived `tensor_pct` floor and zero local load and store sectors. The floor catches lost fragment-issue overlap and allows the measured launch variation.
- [ ] **Mechanism-verification line** [VERIFY: ncu-derived] — On the same direct case, require combined shared load and store wavefronts at or below the reference-derived ceiling in Worked Example. This catches extra shared exchange passes and allows measured counter variation.
- [ ] **Mechanism-verification line** [VERIFY: correctness] — On a single hash-matched official B200 export, the coordinator must record a correct, non-disqualified result with a finite positive device-time reading for each card UUID. Require 43/43 timed workloads as specified by the frozen card group. [MEASURED] `prior/B200_CAMPAIGN.json` reports 38/43 for the archived export and 42/43 for the seed, so the coverage gate requires five and one additional timed workloads respectively. A missing record, invalid timing, or source mismatch keeps M0 open. The local driver row provides the evidence to hand off the candidate for official qualification.

**Gate rulings**

| Ruling | Evidence and action |
| --- | --- |
| PASS | Record one line with [MEASURED] job or official submission evidence. |
| DEFERRED | For a performance line, require a measured reference pass inside the same resource envelope, measured failure of the available local levers to move the line with a mechanism explanation, and a named receiving gate with a falsification test. That gate must resolve it. |
| INFEASIBLE | Apply the Rules section's reachability procedure. |
| N/A | Remove a line only when runtime evidence establishes structural inapplicability. |

Required correctness, resource conformance and coverage are binary. On a miss, keep the gate open and investigate the failed stage.

## 4. Known dead ends

No student evaluation or probe rows are available from the initial segment. The official workload feedback in Worked Example is a reproduction list with unresolved causes.

## 5. Global correctness / performance gate

- **Correctness** — Apply the frozen card's SOL-ExecBench judge and any workload tolerance overrides. Its default absolute and relative tolerances are both 0.01 and the required matched ratio is 0.99 [card constants, `eval/leaderboard.py`]. Retain the card's sanity and integrity checks.
- **Coverage** — Require an official correct, non-disqualified B200 result on the entire frozen card group before speed tuning. Keep the strongest full-coverage official artifact once one qualifies.
- **Performance** — Report the unscoped card-group device geomean in the `cupti_kernel_span` window and the ratio to the measured reference. Report timing-window mismatches as protocol failures. The frozen board protocol sets clocks and flushes L2 before each timed call. Use B200 evidence for candidate selection and official SOL comparisons. Local GB300 readings support compilation, correctness and mechanism diagnosis.

## 6. Rules

- **Delivery** — Choose delivery granularity within the DAG and submit the gate as its own row. Build sub-steps use compile and local probes and are recorded as NEUTRAL before the first full correctness PASS. After green, record one full evaluation per code delivery using the driver's existing reuse rule for an unchanged tree.
- **Failure handling** — Smoke-test each newly mounted high-risk runtime mechanism before mounting the next. If the same multi-decision delivery fails whole-machine qualification twice in a row, unbundle it before retrying. Use the driver placeholder ledger for any temporary downgrade and clear it before closing the gate.
- **Ledger** — Name every bundled decision ID, the shared budget and the shared knobs. Attribute a failure to the measured bundle. An unchanged retry requires new evidence or a changed precondition.
- **Evidence** — Mark readings [MEASURED] with their source hash and job or submission, and predictions [ESTIMATE] with their derivation. Keep case-level observations attached to their originating source. Preserve the frozen evaluation and integrity rules.
- **L0 and source permissions** — Read the student workspace's active `kernel.py`, the admitted `prior/` inputs, the card and harness, the milestone, `hw_kb/`, and the permitted local DSL documentation. Reuse prior code only when its license permits use. The admitted seed is already the active tree. Keep cross-branch and teacher-only implementation sources outside the student workspace. The coordinator handles the isolated archived reproduction. Reject deliveries that copy reference bodies or online code, or edit protected harness files.
- **INFEASIBLE** — Compare the missed metrics with the same-window reference and show the reachability counter-proof. A reference that meets the metric with the same resources establishes reachability for that metric. Only the teacher's `cause_class: INFEASIBLE` diagnosis can stop the run, subject to the driver's BLOCKED reachability test and its `floor_opt > target × 1.20` policy threshold.
- **Tightness rules** — Template section B governs performance lines. Apply the B200 campaign's official evidence rule when deciding which correct candidate to advance.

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

### Frozen workload group

All values in this table are from `eval/leaderboard/problem.json`. Fixed dimensions are N = 28672 and K = 4096.

| Card entries | M values in card order |
| --- | --- |
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl30 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16 |
| wl31–wl42 | 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

### Source-matched qualification inputs

| Artifact | Workloads to check first | Official evidence |
| --- | --- | --- |
| Archived RSI export, submission 106703, SHA-256 `db6bb9b384bc4a1237b2a77eb28e02d45093379687010576d3826dd3999cf6be` | wl32 (M=4), wl26 (M=48), wl10 (M=176), wl9 (M=184), wl41 (M=2379) | [MEASURED] `prior/B200_CAMPAIGN.json` records `RUNTIME_ERROR` with empty details for these UUIDs, 38/43 timed and reported partial SOL 0.373778. The coordinator's matching artifact is `best/kernel.py` in the previous RSI run, also identified by `previous_rsi_round.rsi_commit`. |
| Active seed, submission 106236, SHA-256 `3c9a596e72e9efeb7c7d85a08ea4698385fd9f10a3e951443b476ad759865b6b` | wl25 (M=56) | [MEASURED] `prior/B200_CAMPAIGN.json` records 42/43 timed on the standalone seed. The separate seed collection record in `prior/baseline-b200.json` flags missing timing activity at this case. |

[MEASURED] The recorded official B200 leader is SOL 1.000. The campaign records no verified full-coverage score yet. Sources are `prior/B200_CAMPAIGN.json` and `prior/baseline-b200.json`.

### Persistent pipeline reference for D0.2

[MEASURED, local probe rsi-pipeline-ref.b3iPaR6P] The reference source is the admitted seed in the qualification table. The locked GB300 card runner profiled four successful launches per row. The probe clamped the queried SM count to `FK_TARGET_SMS=148` at the host property query so the hashed seed source and compiled pipeline could be used as-is. The SASS and generated PTX show the shared readiness phase for the two operand loads, four tensor instructions per K beat, operand-slot reuse and tile-completion commits, the alternating TMEM slot, and current-read and previous-store waits in the epilogue. The first beat requires one ready pair and the loader can fill the ring up to the stage count below.

| Workload | Tile M × N × K, operand stages, output slice N | Shared bytes per CTA / TMEM cols | Tensor activity range [MEASURED] | Tensor activity floor [ESTIMATE] |
| --- | --- | --- | --- | --- |
| wl0 | 128 × 128 × 64, 6, 64 | 213124 / 256 | 38.14–39.26% | 36.2% |
| wl37 | 128 × 256 × 64, 4, 64 | 213092 / 512 | 68.33–68.71% | 64.9% |
| wl39 | 128 × 256 × 64, 4, 32 | 204900 / 512 | 79.02–79.39% | 75.0% |
| wl40 | 128 × 256 × 64, 4, 32 | 204900 / 512 | 85.40–85.78% | 81.1% |

[MEASURED] NCU measured zero local load and store sectors in all four launches of each row. Stage counts are measured starting values. [ESTIMATE] The tensor activity floors are 95% of the unrounded observed minima, rounded down to a tenth of a percentage point. The measured allocation budgets allow one resident CTA per SM on B200 given the shared-memory ceilings.

[MEASURED, local probe rsi-pipeline-ref.b3iPaR6P] Segment caps below are live 32-bit words from the profiled cubins. Per entry, the first value is the vector non-accumulator cap per lane, the second includes the transient FP32 readback, and the third is the uniform-register peak. TMEM accumulators are accounted for separately above. Per-PC dataflow counts agreed across two disassembler-only register-header values with identical instruction bytes. The GPU ran the original cubins.

| Segment | wl0 | wl37 | wl39 | wl40 |
| --- | --- | --- | --- | --- |
| Operand supply and startup | 5 / 5 / 23 | 5 / 5 / 23 | 5 / 5 / 23 | 5 / 5 / 23 |
| MMA issue and tile handoff | 4 / 4 / 39 | 4 / 4 / 40 | 4 / 4 / 40 | 4 / 4 / 40 |
| Epilogue tile wait | 21 / 21 / 10 | 20 / 20 / 10 | 20 / 20 / 10 | 20 / 20 / 10 |
| First output slice | 35 / 87 / 8 | 35 / 87 / 8 | 28 / 48 / 10 | 28 / 48 / 10 |
| Later output slices | 41 / 79 / 13 | 37 / 78 / 16 | 26 / 43 / 16 | 26 / 43 / 16 |
| Release and drain | 14 / 14 / 12 | 14 / 14 / 12 | 10 / 10 / 12 | 10 / 10 / 12 |

### D0.5 and D0.6 workload-matched topology evidence

- [MEASURED, jobs 1795804260 and 1795807167] Current checkpoint `29b14b40c819ef6306fab10c76dcce7ff2b9aab8`, source SHA-256 `c9ae17db39dfe13cb633d9eefd6ca18364883b4873afb1b38c1f427729dd36b7`. The `wl30` memcheck reported zero errors, and the unscoped card judge passed 43/43 workloads. The preceding official seed, submission 107428, timed 42/43 and returned `RUNTIME_ERROR` for `wl30` (M=16, UUID `787cce2f-8971-4c13-94a7-860e15cc5f3a`). Submission 107427 also timed 42/43, with its reported failure on `wl29` (M=24, UUID `63685675-d12d-48c3-b9cb-3f9267730506`). These were different exports. Official coverage for the current checkpoint is open.
- [MEASURED, locked GB300 probe `rsi-fb-011-d05-evidence.RynNfa`] The direct `wl30` case uses a 16 × 64 × 128 tile, 4 warps, 1 stage, 448 CTAs and 12,288 shared bytes/CTA. The compiled start has zero TMEM allocation and no global scratch. Across 11 observed launches, `tensor_pct` was 11.72–11.93%, local load and store sectors were zero, and combined shared wavefronts were 5,978,718–5,978,801 per launch. [ESTIMATE] The local floor is 11.1% (95% of the observed minimum, rounded down to a tenth). The wavefront ceiling is 8,968,201 per launch (1.5× the observed maximum, rounded down).
- [MEASURED, current SM103 `wl30` cubin SHA-256 `541a9a55064df95d4441717f1f493493db4c2afa31cc2e273d12b5ee4f5bea87`] Both operand buffers use the vector store/matrix load pair. The output exchange uses the matrix store/vector read pair. Compiled per-PC live-range peaks are below. The full vector words include any live accumulator or readback, so each measured total also provides a conservative cap for non-accumulator words. Uniform words have a separate cap.

| Direct segment | Full vector live words per lane and conservative non-accumulator cap [MEASURED] | Uniform live words per warp [MEASURED] |
| --- | --- | --- |
| Setup | 24 | 7 |
| Operand supply and shared exchange | 58 | 5 |
| MMA and fragment fill | 56 | 5 |
| FP32-to-FP16 pack | 11 | 4 |
| Packed output exchange and store | 14 | 4 |

- [MEASURED, local probe `rsi-pipeline-ref.b3iPaR6P`] The persistent shared faces were observed on `wl0`, `wl37`, `wl39` and `wl40` in the reference above. The current D0.5 delivery changed the full small-row path and retains the persistent producer, consumer and drain definitions. [MEASURED, job 1795807392] The current checkpoint's `wl0` launch recorded 39.28% mean tensor activity, 213,124 dynamic shared bytes/CTA and zero local load and store sectors. Use the remaining matched persistent rows as reference values and verify the actual gate tree at those workloads.
- [ESTIMATE] For the direct start, apply the B200 register allocation granularity and shared-memory and warp ceilings to the compiled CTA. The persistent start fits one CTA per SM under the measured shared-memory and TMEM allocation in the reference above.

### B200 resource accounting

The limits below are policy bounds from `prior/HARDWARE.md`. Apply them to the export and local qualification.

| Resource | Qualification bounds |
| --- | --- |
| Scheduling | Clamp `FK_TARGET_SMS` to the queried count for persistent grids, split counts and per-SM workspaces. Use 148 locally through the override and the queried count when the override is absent. The active seed's persistent grid uses the queried count directly according to `prior/submission.py`. Verify the override in the candidate before persistent-path launch qualification. |
| Shared memory | 48 KiB default per CTA, 227 KiB per CTA with opt-in and 228 KiB per SM across resident CTAs, including padding and all buffers. |
| Registers and residency | 65,536 registers per SM, 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, at most 1,024 threads per CTA. Cluster size up to eight CTAs portably, or up to sixteen with explicit SM100 support and opt-in. Apply the strictest resulting residency bound. |
| Tensor memory | 512 columns or 256 KiB per SM across resident allocations, rounded to target allocation granularity. |
| HBM | 180,000,000,000 bytes total including harness and reference allocations, PyTorch, native workspaces and runtime headroom. |
