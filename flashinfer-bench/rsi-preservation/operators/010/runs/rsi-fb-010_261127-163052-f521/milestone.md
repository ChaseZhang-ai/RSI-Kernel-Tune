# rsi-fb-010 milestone

## 0. Problem statement and target

- **Operator** — Dense FP16 GEMM with the right operand stored as `B[N,K]`. The card computes `A @ B.T` into the caller's output.
- **Scope** — The full fixed workload group in `eval/leaderboard/problem.json`. See Worked Example for the axes and coverage.
- **Reference and judge** — The B200 board's SOL-ExecBench scoring baseline `T_b` is the timing reference. The definition's eager PyTorch matmul is the correctness reference. The card owns evaluation via `eval/bench.py` and profiling via `eval/ncu_run.py`. Keep the ABI and timed windows in `window.toml`.
- **Hardware** — Grade on B200 SM100/SM100a and develop on GB300 SM103 under the card's locked runner. Use the B200 resource envelope in `prior/HARDWARE.md` for both. Worked Example records the ceilings and nominal peaks.
- **Objective** — Improve official B200 SOL across the full group. The device target below comes from the governor ledger and is approximately 0.4202 × the board baseline [ESTIMATE, configured target divided by measured group baseline]. Record local device timings for diagnosis and use official evaluation to confirm B200 gains.

target_ms: 0.0088362181
target_window: device

## 1. Problem contract (Math Spec)

- **Inputs** — `A[M,K]` and `B[N,K]`, FP16 on the same CUDA device. The official card supplies row-major inputs. The supplied starting entry also handles valid strided views.
- **Output** — FP16 `C[M,N]` on the same device, written by `run(A, B, C)` into the caller-provided destination. Preserve the inputs and the destination's logical layout.
- **Definition** — For each valid output row `i` and column `j`, `C[i,j]` is the FP16 result of the sum over the full contraction axis of `A[i,k] × B[j,k]`. An empty output has no elements to write.

## 2. Decision DAG + phase order

- **Phase order** — M0 begins at `D0.1` from the provided checkout. Once its final tree has a whole-machine smoke certificate, submit `M0-gate` as a standalone row.
- **Reference anchor** — `arch_baseline.json` reports a [MEASURED] B200 group device-time geomean of 0.021029905 ms using the CUPTI kernel span. The reference record has no NCU signature and `loop.toml` has NCU disabled. Use the launch and lowering probe below for the M0 mechanism, and record the full device-time geomean against the board baseline.

## 3. Decision details

### D0.1 Establish the prior-backed runnable GEMM

- **Action** — Qualify the checked-in destination-passing GEMM and its exact B200 export across the full card, using the prior's dispatch and persistent topology and the card's B200 scheduling cap.
  - **Algorithm contract** — Keep a single GPU kernel dispatch per nonempty call. Use the strided tiled GEMM for a descriptor-ineligible view, the row reduction for an eligible single-row input, and the persistent tiled GEMM for other eligible inputs. Accumulate in FP32 and convert at output. Every tile owns its destination elements through the full contraction. There is no cross-kernel workspace or intermediate ABI.
  - **Hardware architecture** — The persistent grid has `min(output_tile_count, effective_sms)` CTAs, where `effective_sms` is the queried device count capped by `FK_TARGET_SMS` when set. Retain the prior's tile order, operand orientation by regime, dedicated load and MMA roles, and epilogue role. See Worked Example for the starting tile and warp assignments. Derive architecture from the device and preserve the SM100 export path.
  - **Resource topology and access** — The shared A/B stage rings carry TMA-filled operands directly to descriptor-fed tensor MMA. FP32 tile accumulators stay in TMEM until the epilogue. The epilogue's converted output tile is the only payload in its shared store face, which feeds a TMA write to `C`. Shared metadata carries the per-slot ready/free handoffs. The MMA-to-MMA intermediate consumption ledger is empty since the accumulator belongs to one contraction.
  - **Handoff and live set** — [SYNC: mbarrier-pipeline] The loader can fill future operand slots while MMA consumes the current contraction tile. MMA waits for that tile's operand slot and the accumulator slot needed for that output tile. On wraparound, a slot is reusable only after its previous consumer releases it. The epilogue waits for the finished output tile, then retires the prior store before reusing the shared store face. The epilogue may overlap MMA for a later tile when a separate accumulator slot is available. Outside the TMEM accumulators, keep only the current role's control state and at most the draining tile's converted values live. End the high-precision epilogue fragment's lifetime at conversion.
  - **Feed and phase** — [GATHER: none] Operand addressing is affine. [PHASE: none] There is one MMA consumer role. Descriptor swizzle and ring depths are starting values. Hardware interfaces are documented in the Triton SM100 KB.
- **Purpose** — Establish a runnable foundation with complete workload coverage and enough launch evidence to distinguish a runtime failure from a numerical failure.
- **Trigger condition** — Start here when the current lineage lacks a runnable M0. Apply the prior's dispatch predicates and prioritize the cases listed under Prior coverage in Worked Example when isolating failures. Tune for speed once the coordinator's official B200 evaluation confirms full correctness and timing coverage.
- **Cost** — The operand rings, store face and handoff metadata consume shared memory. Live accumulator slots consume TMEM. Each additional slot trades residency for overlap. Check compiled resource metadata against the B200 caps and account for padding, register allocation and simultaneous residency. A grid outside the cap, an absent required path or a failed slot-reuse launch falsifies the topology. An over-budget compilation calls for checking duplicated live ranges and padding, then the starting stage depth within the same topology.
- **Depends on** — None.
- **Build self-check** — Export the candidate through the board packager and record the tree and SHA-256 of the exported source. Compile that source for SM100 with the actual signatures, descriptor layouts, constexprs and launch options for every specialization reached by the official workloads and the representative descriptor-ineligible case. Map each case to its specialization and record the target, compiler version and result. Shared specializations can reuse a compile result when their inputs to the compiler match. A partial check leaves the uncovered specializations open, including ones skipped by the generic Triton checker.
  - [VERIFY: ncu-direct] Use the runner's GPU launch trace and compiled kernel output in lieu of NCU. Run local GB300 smoke from the same export source using the locked runner. If adding a high-risk runtime mechanism, mount it individually and rerun smoke before adding the next.

### D0.2 Complete the persistent schedule and live-set contract

- **Action** — Verify the tile-relative handoffs and their paired live-set budgets on the persistent path delivered by D0.1.
  - **Indexing** — Let `q` be a CTA's output-tile ordinal and `t` its operand-beat ordinal across output tiles. Let `S` and `P` be the operand and accumulator ring depths. Use the corresponding slot generation in every wait. The table transcribes the compiled starting schedule [MEASURED, GB300 smoke job 1795758605 cubins]. It specifies which work may overlap. Worked Example gives the register-word cap for each segment.

  | Segment | Wait target and overlap | Fragments allowed to coexist |
  |---|---|---|
  | Operand supply | To issue beat `t`, wait for MMA to release beat `t−S` from the previous use of that slot. The release can belong to the previous output round at the tile boundary. Issue future fills while MMA consumes the current beat, including across output rounds when a slot is available. | Control, descriptor and address state with the A/B fragments in the shared ring. A/B payload stays in shared memory. |
  | MMA issue | At output round `q`, acquire the accumulator slot released by the epilogue of `q−P`. For each beat `t`, wait for the producer's delivery of that same beat, which may already have been issued ahead of the consumer. Release the operand slot when that beat's MMA work retires and publish accumulator readiness only after the last MMA of `q`. Future operand fills can overlap the chain. | Current operand descriptors, TMEM address and handoff state. Operand payload remains in shared memory and independently owned accumulator slots remain in TMEM. |
  | Epilogue reload and conversion | In drain round `q`, wait for the completion of MMA tile `q`, then issue its TMEM read and wait for that read before consuming its fragment. Issue the TMEM read ahead of the wait for store `q−1` to release the shared store face. A later MMA tile can advance during this segment when it owns a different accumulator slot. | Address and handoff state, the current tile's unconverted FP32 fragments and its converted FP16 fragments. Conversion ends each upstream FP32 live range. The previous tile's pending TMA store reads shared memory. |
  | Epilogue publish and store | The store-face wait protects against the store of `q−1`, issued in the previous drain round. It must resolve before the first shared overwrite for `q`. Release the accumulator slot after staging tile `q` and issue its store from the published shared face. That store can remain in flight into the next drain round or across MMA on a released slot. | The current tile's residual packed FP16 values and address and handoff state, with FP16 payload staged in the shared store face. The register payload ends at staging. |
  | Final store drain | After the last drain round, wait for the final issued store group to release the shared face before exit. | The final shared tile and exit control state. No output fragment remains in registers. |

  - **Prologue** — Initialized free generations admit the first `S` operand fills and the first `P` accumulator acquisitions without predecessor releases. The first MMA needs the first operand beat ready. The producer can fill the initial window independently, with up to `S−1` beats ahead of the current beat and no required full-ring rendezvous [ESTIMATE, derived from the measured wait targets]. The first epilogue round has no previous store to retire.
- **Purpose** — Preserve overlap between operand supply, MMA and writeback while bounding register pressure from the fragments that share each window.
- **Trigger condition** — Apply when auditing D0.1's persistent ring through its initial fill, steady state, wraparound and final drain. Use a case that actually wraps each ring and cover both accumulator-depth regimes in the compiled report.
- **Cost** — The caps account for non-accumulator vector registers and count converted payload until shared staging. Check the total compiled register allocation, including FP32 reloads, against the B200 envelope. If a segment exceeds its cap or introduces spills, first shorten address and phase lifetimes, then stage converted fragments as their last uses permit. If the mismatch persists, report the measured excess and the affected handoff. A different overlap or live-set bound is an [ESTIMATE] candidate for a priced reopen.
- **Depends on** — ⇐ D0.1.
- **Build self-check** — [VERIFY: ncu-direct] Use the same-tree synchronized slot-reuse probe and its compiled artifacts. Report the barrier-slot generations and store-group predecessor across adjacent rounds, the independent work between async issue and its reuse wait, the per-segment live-word peaks, and any spills. A wait on the wrong generation, a serialized handoff that removes the independent issue, or an exceeded cap falsifies the contract. Include the report with the M0 mechanism evidence.

### D0.3 Verify D0.1 shared-memory access families by dispatch

- **Action** — Complete the D0.1 exchange inventory with the producer write and consumer read families for each shared allocation in each dispatch regime. Use the source-matched SM100 and SM103 readings in Worked Example as the architecture evidence. The board reference supplies timing alone.
- **Purpose** — Verify the operand feed and output staging that actually lower. In the persistent epilogue, trace the writes of converted output to the shared allocation read by the TMA store. A kernel-wide opcode count can mix these writes with compiler scratch traffic.
- **Trigger condition** — Run on the D0.1 export coverage map. Cover each distinct persistent specialization, the row reduction and the representative descriptor-ineligible specialization. Record the empty dispatch as having no exchange.
- **Cost** — This check uses the existing export builds and smoke path. Narrower stores can increase issued store instructions for an equal payload [ESTIMATE]. The static counts document lowering and carry no B200 latency estimate.
- **Depends on** — ⇐ D0.1.
- **Build self-check** — Pair the two target builds by export hash and specialization, using the same signatures, descriptors, compile-time values and launch options. Trace each write and read to the same shared allocation using address provenance and the compiler IR. Record both target readings with cubin and probe provenance, including the epilogue's vector or halfword write family and its TMA read. Require complete attribution and a passing same-source GB300 launch smoke [VERIFY: ncu-direct]. Report any changed family or missing path with the affected target and specialization before ruling on the check. Attach the probe verdict and its disassembly report to the M0 mechanism evidence.

### M0 Gate

- [ ] **Prerequisite** — The final delivery tree already holds a passing whole-machine smoke probe for the recorded export. Invoke `run` on every official workload and exercise the descriptor-ineligible route at a representative real shape. Synchronize after each launch and record branch and shape so every delivered kernel is shown to lower and complete. Report the launch-only verdict as `PROBE PASS max_diff=n/a`.
- [ ] **Correctness** [VERIFY: correctness] — Submit `M0-gate` alone after smoke. Require `correctness.pass` with a passing result for every official workload under §5.
- [ ] **Timing coverage** [VERIFY: correctness] — Require a finite, positive device-window timing for each official workload on the same export source before recording the group geomean against §2's baseline. Record workload ID, selected branch, launch result, correctness result and timing status. Investigate any missing entry at its first failing stage using the unchanged card protocol.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — From the same-tree launch probe, verify one candidate GPU kernel per nonempty call [ESTIMATE, single-dispatch topology] and a persistent grid equal to the D0.1 worker rule. On a persistent case that reuses operand and accumulator slots, check that the executed specialization lowers to TMA and tensor MMA with per-stage ready/free barriers and survives slot reuse. With the reference `stall_barrier` signature unavailable, the compiled handoff and synchronized slot-reuse probe are the observable substitute. A launch or lowering mismatch blocks closure even when correctness passes.
- [ ] **Resource conformance** [VERIFY: ncu-direct] — Use compiled resource metadata or the same-tree launch report to verify the actual CTA footprint and effective resident allocations against the B200 envelope. Require a successful SM100 compilation result for every specialization in the export coverage map, including the descriptor-ineligible path. Hand the coordinator the locally qualified export and its source hash for official B200 coverage evaluation. Record the official correctness and timing coverage against that hash before proceeding to speed tuning.

**Gate rulings**

| State | Record and disposition |
|---|---|
| PASS | One line with the check and its [MEASURED, job] evidence. |
| DEFERRED | Requires all three findings: a [MEASURED] same-resource reference pass, [MEASURED] local nonresponse with a mechanism explanation, and a named later gate with the lever that controls the metric. Correctness and structural requirements are binary. M0 has no receiving gate in this DAG. |
| INFEASIBLE | Provide a metric-by-metric comparison and the reachability counter-proof in §6. Any deferred line still open at the last structural gate must be closed or ruled INFEASIBLE. |
| N/A | Remove a line only if the run establishes that it is structurally inapplicable. |

## 4. Known dead ends

- No student trial has been evaluated. Iteration zero stopped with the milestone absent. Prior board coverage gaps are recorded in Worked Example as smoke and timing checks.

## 5. Global correctness / performance gate

- **Correctness** — Use the card's SOL-ExecBench comparison against its eager PyTorch reference, with no changes to input generation, tolerances, integrity checks or coverage. The matched-element rule is `abs(C − ref) ≤ max_atol + max_rtol × abs(ref)` for the required fraction. The judge checks output sanity and rejects a zero result against a nonzero reference. The configured tolerance values appear in Worked Example.
- **Timing** — Record every workload and the device-time geomean with the card's cold-L2, single-call CUPTI kernel-span protocol. Report gaps in activity explicitly and verify complete timings on the official B200 evaluation. The measured board anchor in §2 is the comparison basis. M0 closes on smoke, correctness and mechanism conformance and has no absolute latency threshold.
- **Attribution** — If launch coverage is incomplete, check the last runtime mechanism mounted and the failing specialization. If launch and resources pass but correctness fails, check operand orientation, row tails, output strides, FP32 accumulation and final handoff in the failed workload. If local timing is complete, official B200 evaluation remains necessary for a SOL claim.

## 6. Rules

- Choose delivery granularity within the DAG. Build sub-steps require compile and local probe checks. Before first whole-machine correctness PASS, the driver records sub-step commits as NEUTRAL. Submit each gate as its own row. Freeze the signature and topology at M0 closure.
- Record one measured reading per eligible commit, with [MEASURED] provenance. Mark analytic values and source-derived starting configurations [ESTIMATE]. Record all decision IDs joined with `+` and the shared tile, smem, register or sync budgets for a multi-decision delivery. A revert and its dead-end entry apply to the full composite ID. Unbundle for a retry unless the original precondition has changed.
- Smoke the whole machine before submitting the gate and after each newly mounted high-risk runtime mechanism. If the same bundle fails the whole machine twice in a row, unbundle and use a conservative form for the failing mechanism as needed. Record any temporary form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before gate submission. Restore one independent mechanism per measured step. A coupled restoration requires a declared step package.
- Read the current workspace `kernel.py`, evaluation and card contracts, the supplied `prior/`, the milestone, allowed local DSL sources and the Triton KB. Consult the supplied provenance manifest before reusing code. The prior source license is recorded as unknown, so use the tracked starting tree in place and use the prior for architectural facts. The oracle, its source equivalents and other branches are outside the student read set. Under the run's public-material allowance, describe mechanisms in original words and certify them on GPU under the KB rules. Copying online code into the milestone, KB or a probe, or disclosing a kernel body in the milestone, voids the result.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison and a reachability result of BLOCKED with `floor_opt > target × 1.20` [ESTIMATE, policy cutoff]. Send the evidence through meta diagnosis as `cause_class: INFEASIBLE`, the driver's stop channel. The same-envelope reference meeting a metric precludes using that metric as the basis for INFEASIBLE.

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

- **Fixed card scope** — `N=6144` and `K=4096`. The 43 values of `M` in card order are 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136, 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8, 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 [ESTIMATE, exact declared axes from `eval/leaderboard/problem.json`].
- **Correctness settings** — `max_atol=0.01`, `max_rtol=0.01`, `required_matched_ratio=0.99`, no separate max-error cap, and no allowed negative infinities [ESTIMATE, exact card settings from `eval/leaderboard.py` with no workload overrides].
- **Prior coverage** — [MEASURED, `prior/baseline-b200.json`] Standalone submission 106234 timed 42 of 43 and has no verified SOL. Collection submission 106079 reports SOL 0.359819 and missing timing activity for `M` values 1, 80, 144 and 200. The recorded public leader was June at SOL 1.0 (submission 104647). Recheck missing-activity shapes on the official runner before drawing conclusions about B200. [MEASURED, `prior/B200_CAMPAIGN.json`] The subsequent submission 106704 timed 0 of 43 and supplied no per-workload diagnostic. [MEASURED, GB300 preflight job 1795797121] At `M=256`, the seed failed to compile because its TMEM epilogue load lacked an explicit register layout. The later export supplied the layout, and the cause of the official failure remains open.
- **Target envelope** — [ESTIMATE, supplied B200 limits and nominal specifications] 148 SMs, 2.25 PFLOP/s nominal dense FP16, 8 TB/s nominal HBM, and 180,000,000,000 bytes total HBM budget including runtime headroom. Shared memory ceilings are 48 KiB default/static per CTA, 227 KiB opt-in per CTA and 228 KiB per SM. Account for 65,536 registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs per SM, and 1,024 threads per CTA. TMEM is 512 columns per SM including allocation rounding and all resident CTAs. The starting paths use single CTAs without clustering. Use `FK_TARGET_SMS=148` locally with the runtime clamp.

**Starting dispatch and configuration** [ESTIMATE, source-derived from the tracked `kernel.py` and `prior/submission.py`]. Use the first applicable row. `S` and `P` are the starting operand and accumulator slot counts.

| Predicate | Path and tile `(TM, TN, TK)` | Operand orientation | `(S, P)` |
|---|---|---|---|
| `M = 0` | Empty destination, zero launches | — | — |
| Any tensor is noncontiguous or has a base address misaligned to 16 bytes | Strided GEMM `(32, 64, 64)`, 4 warps, 3 compiler stages | Normal | — |
| `M = 1` | Row reduction, 4 output columns per CTA, 8 warps | — | — |
| `1 < M ≤ 64` | Persistent `(max(16, next_power_of_two(M)), 64, 256)` | Swapped MMA with output orientation restored | `(3, 1)` |
| `64 < M ≤ 128` | Persistent `(128, 64, 128)` | Swapped MMA with output orientation restored | `(4, 1)` |
| `128 < M ≤ 192` | Persistent `(64, 128, 128)` | Normal | `(4, 2)` |
| `2048 < M ≤ 2560` or `M ≥ 4096` | Persistent `(128, 256, 64)` | Normal | `(3, 2)` |
| Remaining eligible cases | Persistent `(128, 128, 128)` | Normal | `(3, 2)` |

- **Persistent resource starting bill** — [ESTIMATE, prior source and analytic sizing] The epilogue has 4 default warps, with 1 producer warp and 1 MMA warp as starting role widths. The raw shared payload plus barriers is `2 × (S × (TM + TN) × TK + TM × TN) + 16 × (S + P)` bytes. At the listed starting configurations its maximum is 229,456 bytes before padding. These configurations need opt-in shared memory and at most one resident CTA per SM at their starting ring sizes. The largest logical TMEM bill is 512 columns from two full-width accumulator slots of 256 columns each. Compiled allocation, alignment and rounding determine whether each case fits the §3 resource line.

**D0.2 starting live-set bill** — Peaks are per-thread 32-bit vector-register words. The SASS def-use count includes address and control temporaries and packed output, and excludes the FP32 accumulator reload fragments, TMEM contents and the separate uniform register file. The maxima are from the persistent specializations of GB300 smoke job 1795758605 [MEASURED, static cubin analysis]. The caps are rounded above those peaks for compiler variation [ESTIMATE]. The same cubins contained no local-memory spill loads or stores [MEASURED, static cubin analysis].

| Segment | Observed peak [MEASURED] | Cap [ESTIMATE] |
|---|---:|---:|
| Operand supply | 4 | 8 |
| MMA issue | 7 | 12 |
| Epilogue reload and conversion | 76 | 96 |
| Epilogue publish and store | 42 | 48 |
| Final store drain | 1 | 4 |

**D0.3 starting shared-memory exchanges** — [MEASURED, static disassembly of source-matched SM100 and SM103 cubins] The `ws/.exec/d01_export` and `ws/.exec/d01_export_103` compile reports use Triton 3.6.0 and export SHA-256 `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`. Their specialization maps agree. Locked GB300 smoke job 1795797824 launched the same source and recorded the corresponding dispatch map [MEASURED]. The families below agree on both targets. The epilogue counts are static instruction sites per cubin.

| Dispatch and shared allocation | Write family [MEASURED] | Read family [MEASURED] |
|---|---|---|
| All persistent specializations, A and B operand rings | TMA global-to-shared `UTMALDG.2D` into each ring | `UTCHMMA` reads both shared descriptors directly, in the dispatched operand order |
| All persistent specializations, ready/free barrier state | `SYNCS.EXCH.64` initialization, `SYNCS.ARRIVE.TRANS64` variants, TMA completion and `UTCBAR` arrivals | `SYNCS.PHASECHK.TRANS64.TRYWAIT` |
| All persistent specializations, compiler scratch | `STS`, `STS.U8` | `LDS`, `LDS.U8` |
| Persistent with swapped operands, output face (`s2`–`s5`) | Halfword `STS.U16`. Sites for `s2`, `s3`, `s4`, `s5` are 64, 32, 16, 8 respectively | TMA shared-to-global `UTMASTG.2D` |
| Persistent with normal operands, output face (`s0`, `s1`, `s7`, `s8`) | Vector `STS.128`. Sites for `s0`, `s1`, `s7`, `s8` are 16, 8, 16, 32 respectively | TMA shared-to-global `UTMASTG.2D` |
| Row reduction, cross-warp partials (`s6`) | `STS` | `LDS` |
| Row reduction, final layout conversion (`s6`) | `STS.64` | `LDS.U16` before the global store |
| Representative descriptor-ineligible case, A operand tile (`s9`) | `STS.U16` | Transposed matrix load `LDSM.16.MT88.4` |
| Representative descriptor-ineligible case, B operand ring (`s9`) | Async copy `LDGSTS.E.BYPASS.128` | Matrix load `LDSM.16.M88.4` |
| Representative descriptor-ineligible case, output layout scratch (`s9`) | `STS` | `LDS` before the global stores |
| Empty dispatch | N/A | N/A |
