# rsi-fb-003 milestone

## 0. Problem statement and target

- **Operator** — Fused add and RMSNorm with BF16 inputs and a caller-provided BF16 output. The Worked Example gives the frozen workload group.
- **Correctness reference** — The FP32 eager definition in `eval/leaderboard/problem.json`, judged by `eval/bench.py` and `eval/leaderboard.py`. The card's `eval/ncu_run.py` is available for advisory profiling.
- **Timing reference** — [MEASURED, `arch_baseline.json`] Official B200 \(T_b\) is 0.0120323965 ms geometric mean over the full group. Use the card's single-call, cold-L2 CUPTI kernel span and preserve its timing and integrity checks.
- **Device target basis** — [ESTIMATE, `task.toml` and card B200 \(T_{\mathrm{SOL}}\) entries] The configured stop line is the geometric mean of the card's SOL floors in that device window. It is approximately 18.92% of the reference time.
- **Official B200 objective** — [MEASURED, `prior/B200_CAMPAIGN.json`] Submission 106583 scored 0.678822 on the complete group. The campaign target is the public leader's 0.863498 SOL. Rank and promote candidates using full-coverage official B200 scores.
- **Hardware** — [ESTIMATE, B200 design envelope in `prior/HARDWARE.md`] Target B200 SM100 with 148 SMs. Use GB300 SM103 for local compile, correctness and diagnostic runs. Enforce B200 shared-memory, register, CTA, cluster, TMEM and HBM ceilings on both devices, accounting for concurrent CTAs. Derive the compile architecture at runtime. For any SM-scaled choice, clamp `FK_TARGET_SMS` to the queried SM count and use the queried count when the override is absent. Model B200 capacity as 1.0 for the actual precision and instruction path.

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype and layout |
|---|---|---|
| `hidden_states`, `residual` | \(B\times H\) | BF16, contiguous row-major |
| `weight` | \(H\) | BF16, contiguous |
| `output` | \(B\times H\) | BF16, contiguous row-major, allocated by the caller |

- **Math** — \(x_{bh}=\mathrm{FP32}(hidden\_states_{bh})+\mathrm{FP32}(residual_{bh})\). For each row, \(m_b=H^{-1}\sum_h x_{bh}^2\). The output is \(\mathrm{BF16}((x_{bh}/\sqrt{m_b+\epsilon})\,\mathrm{FP32}(weight_h))\). The fixed epsilon appears in the Worked Example.
- **Interface** — `run(hidden_states, residual, weight, output)` writes the destination on the caller's current CUDA stream and treats inputs as read-only.

## 2. Decision DAG + phase order

| Phase | Decisions | Closing gate |
|---|---|---|
| M0 — Official seed and dispatch | D0.0 → D0.1 | Smoke the retained seed and confirm its runtime dispatch, then file `M0-gate` for the full card correctness run. |

- **Architecture reference** — [MEASURED, submission 106583 and source digest] The current `kernel.py` already contains the full-coverage seed. The board reference provides timing. B300 preflight job 1795820113 provides the launch and scratch signature for the first aligned workload only. Use a synchronized launch probe and compiler resource metadata for the other regimes.

## 3. Decision details

### D0.0 Retain the verified seed and establish its dispatch contract

- **Action** — Adopt the digest-matched seed as the runnable foundation and verify its native SM100 dispatch and Triton alignment fallback.
- **Purpose** — Establish full card coverage and the launch contract before optimization. Replicated reductions expose independent CTA work when row-level parallelism is limited, while disjoint output stripes keep write ownership exclusive.
- **Trigger condition** — For a nonempty call satisfying the card's dtype, device and dense-layout contract, select the native path when every input pointer and the destination meet the vector alignment in the Worked Example. Build its CUDA module for the runtime device capability in the active CUDA context and launch on the caller's stream. Select the masked Triton row path when any of those pointers misses alignment. An empty batch returns without launching. Within the native path, use the batch and cluster predicates in the Worked Example. Start the smoke with the reported runtime-error workload.
- **Cost** — [ESTIMATE, seed source and B200 resource profile] Each stripe repeats the full FP32 row reduction and reads the row inputs. Whole-row dispatch removes that replication once the batch supplies sufficient CTAs. Packed weights and fused row fragments use registers. The native CTA uses static scratch for warp partials. Verify the compile meets the Worked Example's B200 residency budgets with allocation rounding and zero spills. A dispatch mismatch, launch failure, or resource overrun falsifies the corresponding M0 predicate.
- **Depends on** — None.

- **Algorithm contract** — One fused kernel per nonempty call. Broadcast the weight along the batch dimension, keep the add and reduction in FP32, and round the final output to BF16. The CTA owns its row statistic and stores only its assigned output columns. There is no cross-kernel intermediate ABI.
- **Resource-topology contract** — [SYNC: none] Symmetric peer warps participate in the same row reduction with a CTA rendezvous. [GATHER: none] Input and weight addresses are affine within a row or stripe. [PHASE: none] Each CTA completes its row reduction before normalization. The native path retains fused values across the fold, with packed stripe weights live across the reduction on the striped paths and whole-row weights fetched in the epilogue on the whole-row path. End the FP32 result's lifetime at BF16 packing. No MMA or TMEM is used.
- **Intermediate consumption-path ledger** — The native reduction's shared buffer contains a scalar FP32 partial per warp. Peer warps publish scalar partials and the CTA fold reads that buffer after the rendezvous. The fold feeds normalization in the same CTA. No intermediate flows from one MMA to another.
- **Verification** — [VERIFY: ncu-direct] Check the launch footprint using profiler records or the runner probe below. Use the card verdict for the BF16 output and FP32 math contract.

### D0.1 Record the native fold’s shared-memory access atoms

- **Action** — Record the producer store and consumer load instruction families for the seed’s CTA-local warp-partial buffer using SM100-target SASS.
- **Purpose** — Establish the exchange contract for comparing fold changes and distinguish a change in shared access width from a change in launch or cluster configuration.
- **Trigger condition** — After verifying the seed digest and dispatch, start with the striped fold for the two official runtime-error workloads in the Worked Example. Resolve both launches to their emitted entry point, then record the remaining native entries that use the same buffer.
- **Cost** — A compile and disassembly self-check. The measured contract records a scalar producer store and vectorized consumer loads in the existing scratch buffer across the existing CTA rendezvous. Use the B200 residency bounds in the Worked Example when evaluating a fold candidate.
- **Depends on** — ⇐ D0.0.

- **Build self-check** — Use a probe verdict with the seed digest, compile target, entry point and both shared access signatures. Compare the disassembly with the Worked Example and report any mismatch. [VERIFY: ncu-direct] Use synchronized local launch records to confirm dispatch and geometry for both workloads. Treat the SASS as evidence for the seed’s access contract and keep runtime-error attribution open pending a reproducer.

### M0 Gate

- [ ] **Whole-machine smoke certificate** — Run a synchronized launch probe on the gate tree. Run the exact batch-32 workload first using the frozen card inputs. Then cover the rest of the unchanged official group and explicitly launch the fallback with dense, deliberately misaligned BF16 storage. Require successful lowering and completed launches. Report a runner-backed `PROBE PASS` with `max_diff=n/a`.
- [ ] **Correctness and coverage** [VERIFY: correctness] — Run the unchanged card for all eight official workloads, explicitly checking the batch-32 row. Require the card's correctness and integrity verdict to pass for every workload and retain all device-window readings. Check the forced alignment fallback against the same FP32 definition and tolerance.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — [MEASURED, B300 job 1795820113] The aligned batch-7 seed launches `split_four` with grid \((7,4,1)\), block \((448,1,1)\), and zero dynamic shared memory. Require parity with that footprint. [ESTIMATE, seed dispatch] For the full group and forced fallback, require the entry point, kernel count, grid, block and cluster in the Worked Example. Use the synchronized runner probe to capture launch records and selected attributes when automatic NCU is unavailable. Record source digest and compile target. Keep this line open on any mismatch even if correctness passes.
- [ ] **Resource conformance** — Compare candidate SM100 compile records against the Worked Example's scratch, spill and residency bounds. Include the native entry points and the compiled fallback. Verify local launch compatibility on SM103 separately, using B200 resource budgets in both checks.

## 4. Known dead ends

| Evidence | Outcome | Reconsideration |
|---|---|---|
| [MEASURED, official B200 submission 106685] Earlier source failed on the batch-32 UUID in the Worked Example | `RUNTIME_ERROR` with no grader detail, 7 of 8 workloads timed | Reproduce at the exact workload before attributing a cause. Capture dtype, shapes, strides, pointer alignment, context, stream, entry point and launch geometry at the failure. |

## 5. Global correctness / performance gate

- **Correctness** — [ESTIMATE, frozen SOL evaluator defaults] The card uses \(|out-ref|\le 0.01+0.01|ref|\) and a matched fraction of at least 0.99 per round and workload. The unmodified card verdict is authoritative, including shape, finite-value and integrity checks.
- **M0 health** — Full synchronized launch coverage, full correctness, observed dispatch and B200 resource conformance are the acceptance lines. Record the device geometric mean against the §0 timing baseline as a diagnostic. M0 admits a correct, conformant seed at any measured latency.
- **Official comparison** — [MEASURED, `prior/B200_CAMPAIGN.json`] Use submission 106583 at 0.678822 SOL as the full-coverage control. Use B300 readings for compatibility and diagnosis.

## 6. Rules

- **Delivery** — File D0.0 against the existing seed with its build self-check. Use a notes-only record if the source already implements the decision. File `M0-gate` on its own using the assessed tree and freeze the API and topology at closure. Before green, record build-phase rows as NEUTRAL and obtain mechanism evidence through runner probes. Record one sourced assessment per evaluated commit. Keep regressions beyond noise out of the retained foundation. If a commit bundles decisions, join their IDs with `+`, list shared resource budgets and knobs, and attribute the verdict and any rollback to the bundle.
- **Build failures** — Mount new high-risk runtime mechanisms individually and smoke after each mount. If the same multi-decision bundle fails twice consecutively, unbundle it before retrying. Route a reproducible launch crash through the runner's sanitizer probe.
- **Evidence and L0** — Use [MEASURED] for observations with a job, official submission or frozen input record, and [ESTIMATE] for predictions and source-derived bounds. Read the card, checked-in seed, licensed `prior/` sources, certified `hw_kb/` entries and permitted public documentation. Forbidden sources include oracle bodies, reference solutions outside the card and hidden branches. Reject a delivery containing a kernel body in the milestone, transcribed optimized code or copied online code.
- **Gate rulings** — **PASS** takes one line with measured evidence. **DEFERRED** requires measured reference reachability within the same resource envelope, measured local nonresponse and its explanation, and a named later gate with a falsification test. **INFEASIBLE** requires a metric-by-metric ref comparison and the driver's reachability counter-proof through meta diagnosis. **N/A** removes a line when runtime evidence establishes structural inapplicability. The final gate closes or rules INFEASIBLE on every outstanding deferred line. Correctness and structural completion require PASS.

**Tightness rules for performance metric lines** (template §B)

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

- **Card constants** — [ESTIMATE, frozen definition parameters] \(H=7168\), \(\epsilon=10^{-6}\). The BF16 path uses FP32 arithmetic throughout the reduction and normalization.
- **Seed identity** — [MEASURED, submission 106583 and SHA-256] 8/8 workloads timed. `kernel.py` and `prior/submission.py` both match `a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0`.
- **Alignment and launch** — [ESTIMATE, seed source] Require 32-byte alignment for all four base pointers on the native path. Native vector ownership is 16 BF16 elements wide. The native grid is \((B,S,1)\), where \(S\) is the stripe count. A clustered launch has shape \((1,S,1)\) when \(B\le24\), with load-balancing scheduling. Other striped calls keep that scheduling policy with cluster \((1,1,1)\). Whole-row calls use an ordinary nonclustered launch. The Triton fallback is `_unaligned_row`, with one CTA per row, 8 warps and an 8192-element tile masked to \(H\). Force the fallback using a dense BF16 view shifted by one element from an aligned allocation.
- **Native resource budget** — [ESTIMATE, seed source and B200 policy] Striped CTAs use 448 threads, 14 warps and 56 bytes of nominal static scratch. Whole-row CTAs use 224 threads, 7 warps and 28 bytes of nominal static scratch. Each native CTA has one reduction rendezvous and zero dynamic shared memory. Check at least two striped or four whole-row CTAs per SM by register, shared-memory, thread and warp limits with allocation rounding. Cluster scheduling still governs placement. Require zero compiled spills, or zero local spill sectors if collected. Check the Triton fallback's compiled launch and resources against the same hardware envelope.
- **Local architecture signature** — [MEASURED, B300 job 1795820113] The aligned batch-7 seed has 56 bytes of static scratch, zero dynamic shared memory and zero local load/store sectors. This reading supplies the local footprint comparison for that workload.
- **First smoke** — [MEASURED, B200 submission 106685] `wl2`, batch 32, UUID `042aaf83-e452-482a-844f-0267918beaf2`, reported `RUNTIME_ERROR`. [ESTIMATE, seed source] With aligned official inputs expect `split_four`, grid \((32,4,1)\), 448 threads per CTA and cluster \((1,1,1)\). Check the actual input properties and selected launch in the smoke.
- **Fold diagnostic workloads** — [MEASURED, official B200 submission 107665] The changed striped fold reported `RUNTIME_ERROR` on `wl2` (batch 32, UUID `042aaf83-e452-482a-844f-0267918beaf2`) and `wl3` (batch 18, UUID `37a25eac-6754-4c33-b5ca-37775bd5acc9`), with 6/8 workloads timed and 0.508026 reported SOL. [MEASURED, local SM103 seed smoke, `PROBE PASS`] Both aligned workloads launched `split_four` on the digest-matched seed, with cluster \((1,1,1)\) for `wl2` and \((1,4,1)\) for `wl3`. Inspect the same SM100 entry point for both.
- **Shared-memory access atoms** — [MEASURED, local SM100 compile/disassembly probe 2026-11-28T00:41:01Z, `PROBE PASS`] Compiled the digest-matched 106583 seed through NVRTC 12.9 with its native flags targeting `sm_100`. Disassembled with `cuobjdump` 13.1.115. Cubin SHA-256 `d9c84cbfe02065dcc1e32b6124d719764766e202d6a0ea297a2ae645e6e95284`. Counts are static instruction sites for the warp-partial buffer.

| Native entry | Producer store family | Consumer load family after the CTA rendezvous |
|---|---|---|
| `split_four` | Predicated scalar 32-bit `STS` (one site) | Vectorized `LDS.128` (three sites) and `LDS.64` (one site) |
| `split_two` | Predicated scalar 32-bit `STS` (one site) | Vectorized `LDS.128` (three sites) and `LDS.64` (one site) |
| `whole_row` | Predicated scalar 32-bit `STS` (one site) | Vectorized `LDS.128` (two sites) |

| Aligned card workload | Batch [MEASURED, card] | Native regime [ESTIMATE, seed source] | Cluster extent along stripe axis [ESTIMATE, seed source] | \(T_b\) ms [MEASURED, B200 board] | \(T_{\mathrm{SOL}}\) ms [ESTIMATE, B200 card floor] |
|---|---:|---|---:|---:|---:|
| wl0 | 7 | `split_four` | 4 | 0.004992 | 0.0004 |
| wl1 | 1 | `split_four` | 4 | 0.004608 | 0.0004 |
| wl2 | 32 | `split_four` | 1 | 0.004928 | 0.0006 |
| wl3 | 18 | `split_four` | 4 | 0.0050555 | 0.0005 |
| wl4 | 539 | `whole_row` | 1 | 0.007584 | 0.0034 |
| wl5 | 14521 | `whole_row` | 1 | 0.156384 | 0.0819 |
| wl6 | 11949 | `whole_row` | 1 | 0.1299045 | 0.0674 |
| wl7 | 64 | `split_two` | 1 | 0.004976 | 0.0008 |

| Aligned native predicate [ESTIMATE, seed source] | Entry point | Threads per CTA | Output stripes |
|---|---|---:|---:|
| \(0<B\le40\) | `split_four` | 448 | 4 |
| \(40<B\le64\) | `split_two` | 448 | 2 |
| \(B>64\) | `whole_row` | 224 | 1 |
