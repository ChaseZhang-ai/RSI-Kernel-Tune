# rsi-fb-010 milestone

## 0. Problem statement and target

- Scope — destination-passing FP16 matrix multiplication over the frozen SOL-ExecBench workload group in `eval/leaderboard/problem.json`. The row count varies by call. See the Worked Example for the workload dimensions.
- Scoring reference — SOL-ExecBench `T_b`, with a device-window geometric mean of **0.021029904675352106 ms** [MEASURED, `arch_baseline.json`, B200, `cupti_kernel_span`]. The archive supplies timing and has no NCU or kernel-footprint rows. The card uses its mathematical reference for correctness and sets `time_reference=false`.
- Driver target — the reference device geomean divided by 1.20 [ESTIMATE, target factor derived from the reference and the configured threshold in `student/governor_ledger.jsonl`].

target_ms: 0.017524920562793422
target_window: device

- Execution envelope — develop on GB300 (CC 10.3, 152 SMs) with local clocks verified at 1500 MHz graphics and 3996 MHz memory [MEASURED, job 1795756245 for clocks, run hardware specification for capability and SM count]. Grade on B200 (CC 10.0, 148 SMs, run hardware specification). Query capability, SM count and resource limits on the executing device. Compile from portable Triton source for the queried target and check the B200 lowering separately.

## 1. Problem contract (Math Spec)

- Entry contract — `run(A, B, C)` writes the supplied output tensor in place on the current stream. The card supplies FP16 tensors with logical shapes `A[M,K]`, `B[N,K]` and `C[M,N]`. Do not mutate the inputs.
- Math — `C[i,j] = sum_k A[i,k] × B[j,k]` over the full reduction axis. Output layout follows the destination strides. The frozen card defines the legal input domain and the correctness reference.

## 2. Decision DAG + phase order

| Phase | Dependencies and delivery | Checkpoint |
|---|---|---|
| M0 | `D0.1` is the root decision with no upstream decisions. Repair the harness-provided seed and establish its launch and dataflow contract. | `D0.1` → whole-machine smoke certificate → standalone `M0-gate`. |

The archived reference is an input to the gate. M0 is the complete phase order for this patch.

## 3. Decision details

### M0 — First runnable Triton architecture

#### D0.1 Bring the seeded fused GEMM up on the job image

- **Action**: Repair the seeded Triton entry point's TMEM-to-register layout contract so the existing destination-passing routes lower and launch on the job toolchain.
- **Purpose**: Establish a runnable foundation with each output tile owned by one CTA through the complete reduction and final FP16 writeback.
- **Trigger condition**: Iteration 0 has no completed decision, and the seed's representative dense launch failed during lowering because `tensor_memory_descriptor.load` requires an explicit layout [MEASURED, preflight job 1795756245]. Select a layout supported by the installed Gluon release that matches TMEM ownership and the store orientation for both MMA operand orders.
- **Cost**: The dense route reserves shared staging for the two inputs and one output face, plus handoff state and FP32 TMEM accumulators. Epilogue registers carry the fragment being drained and its conversion temporaries. Check the compiled allocation and spill footprint against the device limits.
- **Depends on**: none (root entry).

- [VERIFY: correctness] **Algorithm contract** — For each positive row count use a single GPU kernel. A CTA owns its entire output tile, keeps the full reduction on chip in FP32, and narrows to FP16 at the final store. There is no inter-kernel intermediate ABI or materialized transpose. The dense route uses the seed's descriptor-compatible contiguous inputs. Its skinny tiles may exchange the MMA operand roles while preserving logical output orientation. For the single-row case use the seed's FP32 vector reduction. For strides or addresses outside the descriptor contract, retain the seed's stride-aware Triton dot route with output-boundary masking. Retain the seed's empty-input no-op.
- **Hardware contract** [ESTIMATE, source-prescribed architecture from the provided `kernel.py` and matching `prior/submission.py`] — Dense CTAs persist across output tiles with `grid_size = min(output tile count, queried SM count)`. An operand producer and a tensor-core consumer each have one logical warp, and a four-warp epilogue drains the result. Register allocation is compiler-managed. Starting depths, tile geometry and specializations are in the Worked Example. Stage depth and descriptor swizzle within the selected access family are tunable starting values, subject to a future DAG decision.
- **Handoff rulings** — [SYNC: mbarrier-pipeline] on the dense route for the streaming operand and accumulator handoffs. The vector and stride-aware routes have no specialized cross-role handoff. [GATHER: none] because all input addresses are affine functions of tile coordinates and strides. [PHASE: none] because the dense route has one MMA consumer.

**Intermediate consumption-path ledger:** none. No MMA result becomes an operand of a subsequent MMA. The separate shared-buffer ledger below accounts for operand transport, output transport and their metadata. Access families are [INFERRED] from the seed and are subject to the mechanism probe.

| Shared buffer and owner | Write access family | Read access family | Lifetime and scope |
|---|---|---|---|
| A and B operand stages, producer → MMA role | TMA bulk load | Shared descriptors read by MMA | One paired A/B panel per stage. Retire the consuming MMA before stage reuse. |
| FP16 output face, epilogue → TMA store | Collective shared-tile store | TMA bulk store | One output tile pending at a time. Retire the store before face reuse. |
| Operand and accumulator handoff state, producer/MMA/epilogue | mbarrier arrival or completion signal | mbarrier wait | Per-slot ready/free state, live for the CTA. |

**Issue order and live set** [ESTIMATE, source-prescribed contract]

| Segment | Wait target and overlap | Live set |
|---|---|---|
| Operand supply | Pre-warm the ready stages up to the starting depth as capacity permits. Each supply wait protects the previous use of the same ring slot. The MMA role waits for the panel it consumes, which the producer can issue while earlier panels are in flight. | A/B stages remain in shared memory. Producer carries only addressing and control state. |
| Reduction | Consume one staged panel per reduction beat. Release the operand slot only after its MMA completes. Before reusing an accumulator slot, wait for the epilogue's release from its previous use. Publish the current tile to the epilogue only after its final reduction beat completes. | FP32 sums remain in TMEM across reduction beats. MMA role carries descriptors and control state. |
| Output drain | Wait for the current tile's ready signal. Finish the TMEM read before releasing its slot. Retire the previous tile's output store before reusing the shared face. The drain can run while the MMA role accumulates in a different, available slot where capacity permits. | Permit one output fragment per epilogue warp plus addressing and conversion temporaries. End the FP32 register lifetime at conversion. |

- **Resource bounds and falsification** — Budget the dense shared payload as `sizeof(FP16) × (stages × (tile_M + tile_N) × tile_K + tile_M × tile_N)` plus handoff state, layout padding and compiler overhead [ESTIMATE, buffer inventory]. TMEM carries the configured number of output accumulators. Verify the compiled footprint fits the executing CTA's limits. If the footprint spills, first eliminate duplicate fragment lifetimes and unnecessary copies, then check the epilogue layout lowering. A remaining spill or a missing access family or handoff falsifies this commissioning contract and goes back to meta with the probe evidence.
- **Build order** — Check the layout change on the existing dense route first. Then exercise all routes and tile specializations, including the slot-wrap, odd-row-tail and shifted-address cases in the Worked Example. Use the existing Triton probe channel. If a launch-sensitive mechanism must be introduced anew, mount and smoke-test each mechanism in isolation before combining them.
- **Smoke checkpoint** — On the locked development image, run the real entry point with card-shaped inputs and synchronize after each call. Cover the full workload group's shapes and exercise the stride-aware and shifted-address routes independently. Require a job-backed `PROBE PASS max_diff=n/a` after every delivered kernel lowers and completes. Value comparisons belong to the gate. Compile-check the delivered specializations for SM100 and record that separately from the SM103 launch verdict.

#### M0-gate — Gate

- [ ] **First prerequisite** — Record the whole-machine smoke certificate for the delivery tree before submitting this gate row. The certificate must cover every delivered route.
- [ ] [VERIFY: correctness] **Card correctness** — The frozen evaluator passes every official workload and every judged round under §5. In a focused layout probe, check the dense route in both MMA orientations and verify a partial final row tile and a genuinely strided or misaligned destination.
- [ ] [VERIFY: ncu-direct] **Launch conformance** — For positive-size calls, observe exactly one device kernel per call, with the dense grid equal to the CTA formula in D0.1 [ESTIMATE, source and tile arithmetic]. Use CUPTI launch activity or the GPU probe's launch trace and compiler metadata when NCU is unavailable. A second launch or a dense grid inconsistent with the formula falsifies this contract.
- [ ] [VERIFY: correctness] **Mechanism-verification line** — On both dense orientations, require a job-backed probe of the actual launch specialization. Check compiled lowering for TMA operand supply, tensor-core FP32 accumulation in TMEM, and the TMEM read and TMA output drain. Check for both ready/free handoff paths in compiler output and require a runtime layout/synchronization check on a persistent case that wraps the stages and reuses accumulator slots. The expected signature is both handoff paths active, with the result independent of prior output contents [ESTIMATE, D0.1 topology]. A correct output alone does not pass this line. Collect `stall_barrier` as an attribution reading if an NCU profile is available. For this run the reference stall band is unavailable and the direct probe verdict supplies the handoff check. Record shared access families and spill evidence from that same specialization.
- [ ] **Timing record** — Record the full-group device-window geomean via the frozen timer and verify that every workload emitted a device activity record. Use the §0 archive for comparison. M0 has no absolute latency cutoff [MEASURED, §0 reference timing basis].

**Ruling per applicable line** — PASS records one line with the measured reading and job. DEFERRED requires a measured reference pass in the same envelope, measured local nonresponse with a mechanism explanation, and a named later gate with a falsification check. INFEASIBLE requires the comparison in §6. N/A removes a structurally inapplicable line. Correctness and structural completion are rigid. With M0 as the final gate here, resolve all applicable lines before closing. A missing mechanism result keeps the gate open even if correctness and timing pass.

## 4. Known dead ends

| Evidence | Scope | Retry condition |
|---|---|---|
| [MEASURED, preflight job 1795756245, `.jobs/1795756245/log.txt`] The representative dense seed fails to lower at the TMEM read because the installed API requires a layout. The NCU wrapper completed without a profile. | Harness seed on this job image. The student ledger has zero evaluations. | Check the installed layout contract and obtain a passing launch smoke under D0.1. |
| [MEASURED, `prior/baseline-b200.json`] The earlier B200 run for the matching seed had incomplete timing coverage. | Historical seed evidence only. The archive labels the missing collection records “timing activity missing.” | Obtain fresh launch activity and a full timing record for the frozen card. |

## 5. Global correctness / performance gate

- **Correctness** — Use `eval/bench.py` and the frozen SOL-ExecBench evaluator. The card requires the expected shape and FP16 dtype, finite outputs, and a matched element ratio of at least 0.99 per judgment under `abs(C - ref) ≤ 0.01 + 0.01 × abs(ref)` (configured thresholds in `eval/leaderboard.py`). All 10 judged rounds per workload and all 43 workloads must pass (frozen evaluator and workload manifest).
- **Performance** — The driver's threshold is the §0 device-window geometric mean across the full workload group. Use `window.toml` for the call boundary and preserve the frozen card's timer basis. Use local measurements for comparisons on the locked development GPU and full B200 results for official score and coverage.
- **Health checks** — Compile failure routes to the TMEM layout or the reported target-specific error. A missing device activity routes to the actual call's dispatch and launch evidence, with any collector error recorded separately. Wrong dense orientation or partial rows route to the output layout and bounds probe. A hang or stale slot data routes to the corresponding ready/free handoff and slot reuse. Excess shared footprint or register spill routes to the epilogue live set and measured compiler allocation.

## 6. Rules

- **Delivery** — Deliver D0.1 through the normal entry point. Before first green, delivery records are NEUTRAL and use build self-checks. Submit `M0-gate` on a separate row after the smoke PASS. After green each code commit receives one card evaluation. Use the measured watermark, with differences within the harness noise treated as parity. For a multi-decision delivery, record the shared budgets and knobs and join decision IDs with `+`. A bundled ruling applies to the combination.
- **Failure response** — If the same bundle fails the whole-machine run twice in a row, unbundle and isolate the high-risk mechanism in a smoke probe before another attempt. If temporary conservative forms are needed after that trigger, ledger them with `[PLACEHOLDER: D0.1 → <real form>]` and restore independently with `[RESTORED: D0.1]`. Close the gate only once the ledger is clear.
- **Freeze and evidence** — Freeze the signature and resource topology on M0 closure. Keep lever changes inside explicit later DAG decisions. Label GPU readings [MEASURED] with their job and scope. Label calculated predictions and source-derived starting choices [ESTIMATE] with their basis. Definitions and evaluator constants are cited as contracts.
- **Anti-plagiarism** — Read the current workspace branch, its own kernel, the card contract and evaluation files, the admitted `prior/` inventory, the Triton hardware KB, installed DSL sources, and public documentation per the harness rules. Reuse ideas from the prior and work from the harness-supplied seed. Require a permissive licence before copying from a prior distribution. The prior manifest lists the seed's licence as unknown. The oracle, equivalent reference sources in the run's forbidden paths, sealed payloads or keys, and other branches are outside the read set. Use original wording for public mechanisms and GPU-certify hardware recipes under the KB rules. The harness source fence and integrity checks reject forbidden reference access, benchmark manipulation and frozen-card changes.
- **INFEASIBLE** — Compare each missed metric to the reference under the same resource envelope and explain why the limit is hardware-bound. A reference pass in the same envelope cannot support INFEASIBLE. Only meta's diagnosis can stop the run on this ground, with reachability BLOCKED and a proven optimistic floor above the driver's target allowance.

### Tightness rules for performance metric lines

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

- Card scope — `N=6144`, `K=4096`, with varying `M` across `wl0`–`wl42`. The representative `wl0` has `M=256` (frozen workload manifest).
- Source-derived commissioning settings [ESTIMATE, provided seed]. The stride-aware route takes precedence over the single-row and dense routes when a tensor is noncontiguous or its base address fails the seed's 16-byte alignment check. The dense route starts with the descriptor layout selected for each tile.

| Dispatch case | Starting tile `M × N × K` | Input stages | Accumulator slots | MMA orientation |
|---|---:|---:|---:|---|
| Stride-aware route | 32 × 64 × 64 | 3 | — | Standard dot, 4 warps |
| Aligned single row | 4 output columns per CTA, full reduction | — | — | Vector reduction, 8 warps |
| Dense, `2 ≤ M ≤ 64` | `max(16, next_power_of_two(M))` × 64 × 256 | 3 | 1 | Swapped |
| Dense, `64 < M ≤ 128` | 128 × 64 × 128 | 4 | 1 | Swapped |
| Dense, `128 < M ≤ 192` | 64 × 128 × 128 | 4 | 2 | Standard |
| Dense, `2048 < M ≤ 2560` or `M ≥ 4096` | 128 × 256 × 64 | 3 | 2 | Standard |
| Remaining dense cases | 128 × 128 × 128 | 3 | 2 | Standard |

- At `wl0`, 2 row tiles × 48 column tiles give 96 launched dense CTAs on either target, with 229,376 bytes of shared payload per dense CTA before padding and handoff overhead [ESTIMATE, grid and buffer formulas in D0.1].
- For the layout and handoff probes use the aligned single-row case `wl34 (M=1)`, the swapped odd-tail case `wl35 (M=7)`, the swapped wider case `wl22 (M=80)`, the standard narrow tile case `wl14 (M=144)`, the default dense case `wl0`, and the wide persistent case `wl40 (M=8192)` (frozen workload manifest). The last case has 1,536 output tiles [ESTIMATE, table geometry] and exercises repeated output-slot reuse. Also smoke the stride-aware route with a noncontiguous view and with a misaligned contiguous view using card dimensions. The historical B200 collection archive identifies missing timing activity on the `M=1, 80, 144, 200` workloads [MEASURED, `prior/baseline-b200.json`]. Include `M=200` in the trace check.
