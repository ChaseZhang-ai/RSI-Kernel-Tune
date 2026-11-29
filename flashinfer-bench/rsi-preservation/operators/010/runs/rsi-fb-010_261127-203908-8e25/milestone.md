# rsi-fb-010 milestone

## 0. Problem statement and target

target_ms: 0.0088362181
target_window: device

- Compute the FlashInfer FP16 projection GEMM with the card's destination-passing interface. The official workload group and concrete dispatch parameters are in the Worked Example.
- [MEASURED, `arch_baseline.json`] The run's scoring reference is SOL-ExecBench `T_b`, with a B200 device-time geomean of 0.021029904675352106 ms over the entire group. The device window is the CUPTI kernel span for one call per sample, as specified in `window.toml`. The card's eager matmul is the correctness reference. The checked-in seed is the implementation starting point.
- [MEASURED, official B200 board recorded in `eval/leaderboard/problem.json`] The target above is the geomean of the workload `t_sol_ms` values, rounded to the displayed precision. Success requires full official correctness and timing coverage, the device geomean at or below that target, and the official SOL goal in the Worked Example.
- Target SM100/SM100a on NVIDIA B200. Use local GB300/SM103 under the existing runner and locked clocks for launch, correctness, and diagnostic timing. Judge official coverage and speed from the exported SM100 candidate on B200.
- [ESTIMATE, specification ceilings from `prior/HARDWARE.md`] Use at most 48 KiB static/default or 227 KiB total with opt-in per CTA and 228 KiB per SM. Include padding and all concurrent stages. Respect 255 registers per thread, 65,536 registers per SM, 64 warps and 2,048 threads per SM, 32 CTAs per SM, 1,024 threads per CTA, and 512 TMEM columns per SM with allocation rounding. The portable cluster ceiling is 8 CTAs. Account for all memory allocations including the harness and native workspaces within 180,000,000,000 bytes of HBM with runtime headroom. Use the strictest effective residency limit across these resources.
- Clamp persistent grid sizing to the real queried SM count and the `FK_TARGET_SMS` override when set. Use the queried count when the override is absent. Derive the actual device architecture at runtime.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and layout |
| --- | --- | --- |
| `A` | `M × K` | FP16, rows index output positions |
| `B` | `N × K` | FP16, rows index output channels |
| `C` | `M × N` | FP16, caller-provided destination |

`C[i,j] = Σₖ A[i,k] B[j,k]`. The entry is `run(A, B, C)` and writes into `C`. Preserve the card's input and destination semantics, including supported strides.

## 2. Decision DAG + phase order

| Phase | Decision order | Closing gate |
| --- | --- | --- |
| M0 | `D0.1` fixes the dispatch contract and delivers the first runnable coverage candidate | `M0-gate` |
| M1 | `D1.1` verifies the inherited M0 persistent pipeline contract on the coverage candidate | `M1-gate` |

The scoring reference and timing protocol are in §0. The run has no reference NCU signature (`arch_baseline.json` and `loop.toml`). Use observed launches and synchronized completion to verify dispatch.

## 3. Decision details

### M0 — Seed dispatch and workload coverage

### D0.1 — Isolate the seed's uncovered workload [VERIFY: correctness]

- **Action** — Use the exact campaign seed already present in `kernel.py` and select its existing stride-aware tiled Triton GEMM for the uncovered contiguous workload identified in the Worked Example.
- **Purpose** — Restore complete workload coverage with a single dispatch change and retain the seed routes that produced successful official timings.
- **Trigger condition** — The exact seed has an official runtime error on the isolated workload. Apply the exception only to the failed shape on the descriptor-eligible path. The compatibility route for supported noncontiguous or misaligned views retains precedence. Use the Worked Example to identify the failed shape and the regression checks from the latest trial.
- **Cost** — The isolated workload uses a nonpersistent tiled grid, with potential extra CTA scheduling and weight rereads [ESTIMATE]. Reusing the existing route avoids new GPU code and global scratch. Validate the SM100 compiled resource footprint against §0 before benchmarking. The candidate fails if the alternative does not complete or if a previously covered workload loses coverage.
- **Depends on** — None. This is the first decision.

| Contract | D0.1 scope |
| --- | --- |
| Algorithm and precision | Each workload dispatches one kernel. Accumulate in FP32 and write FP16 directly to the existing destination. Intermediate ABI and MMA-to-MMA consumption-path ledger are both empty. |
| Hardware topology | The alternate route assigns one output tile per CTA, uses affine stride-based loads and a compiler-managed operand pipeline, and keeps the accumulator local to the CTA. It uses the existing tile and launch starting values in the Worked Example. The persistent route retains the seed's operand and accumulator rings and SM-clamped grid. |
| Tags for the isolated route | [SYNC: none] for explicit cross-role handoff, [GATHER: none] for data-dependent addressing, and [PHASE: none] for multiple consumer warpgroups. The seed's persistent path already has a cross-role pipeline and is outside the change. |

#### M0-gate

- **Prerequisite** [VERIFY: correctness] — Obtain a whole-machine smoke certificate on the delivery tree. At the real workload shapes, every selected kernel must lower, launch and synchronize successfully. Include the existing stride-aware route with a representative supported view. Attach the runner's probe verdict and per-workload completion record.
- **Mechanism-verification line** [VERIFY: correctness] — Record the actual kernel symbol and grid for each workload through the normal entry point in a GPU probe. Assert that the isolated workload launches the stride-aware GEMM with the expected tile grid in the Worked Example and that the other workloads resolve to the same seed routes and launch configurations, under the same SM cap. The reference covers the entire group. The expected effect is completion on the one workload missing from the seed, with zero route mismatches elsewhere [ESTIMATE, Worked Example]. A mismatch keeps the gate open even if aggregate timing improves.
- **Architecture conformance** [VERIFY: correctness] — Attach the compiled launch footprint for each distinct selected specialization where metadata is available. Check §0 against the observed block size, registers, shared memory and TMEM with concurrent residency accounted for. Verify SM100 export and the persistent grid cap. Check the alternative's tiled grid and single-kernel direct destination write.
- **Correctness and timing** [VERIFY: correctness] — Run the card's full workload group from the delivered entry point. Require every workload to pass the existing numeric and integrity checks and produce a device timing. Record the per-workload readings and full-group geomean. M0 uses timing for observation. Official B200 acceptance uses §5.

**Gate rulings**

| State | Evidence and disposition |
| --- | --- |
| PASS | Record the passing line once with its [MEASURED, job] evidence. |
| N/A | Remove a line only when runtime evidence establishes that it is structurally inapplicable. |
| DEFERRED | Require all of measured ref reachability in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named planned receiving gate with a concrete falsification test. Correctness, structural completion, and metrics controlled by the current milestone are ineligible. The last structural gate closes every deferred line with PASS or INFEASIBLE. |
| INFEASIBLE | Require the metric-by-metric reference comparison and reachability counter-proof in §6. |

### M1 — Inherited persistent pipeline contract

### D1.1 — Pair pipeline issue order with segment register budgets [VERIFY: correctness]

- **Action** — Certify the inherited persistent GEMM's issue order, tile-specific wait targets and coexisting live fragments on the delivered dispatch using the workload-matched readings in the Worked Example.
- **Purpose** — Preserve the overlap of operand supply with MMA and of epilogue drain with adjacent output work within the existing shared-memory and TMEM rings.
- **Trigger condition** — The entry selects the inherited persistent route after the coverage decision. [ESTIMATE] Incorporating these constraints into M0 itself is a candidate for a later foundation revision if a matched GPU verdict prices a change to the schedule or live set.
- **Cost** — The pipeline pays for simultaneous operand slots in shared memory, accumulators in TMEM, and a shared output staging tile. The epilogue also carries live register fragments through the prior-store wait. Check the measured per-segment caps and the stricter of the §0 residency limits. If a cap is exceeded in a future implementation, shorten address and descriptor lifetimes first, then shorten packed-fragment lifetimes through staging. Persistent spills or a dependence violation falsify the contract and require a new measurement.
- **Depends on** — ⇐ `D0.1`.

**Protocol** — [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]. The producer and MMA roles exchange per-slot operand ownership. The MMA and epilogue roles exchange per-slot accumulator ownership. Shared memory holds the operand payloads and the single output staging tile. TMEM holds in-flight FP32 accumulators. There is no MMA-to-MMA intermediate consumption path.

**Issue order and live-set ledger** — [MEASURED, locked GB300 pipeline probe and matching SM100a build in the Worked Example]. An operand beat is a K slice of an output tile. The previous occupant of a ring slot can be several beats or tiles earlier. The last output store means the preceding output tile of the same CTA.

| Segment | Issue order, wait target and overlap | Fragments allowed to coexist |
| --- | --- | --- |
| Supply | Wait for MMA to retire the previous occupant of the operand slot before issuing both current-beat TMA transfers under its ready signal. The prologue starts with free slots. Both transfers of the first beat must be ready for the first MMA. The producer can fill available later slots while earlier beats are consumed. | Operand pairs across occupied shared-memory slots. The producer holds transfer descriptors, coordinates and slot/phase scalars in registers. |
| MMA tile entry | Reserve the current output's accumulator slot after the epilogue releases the earlier tile that used it. Initially the slots are free. Capacity for another accumulator lets a later tile begin while the epilogue still owns an earlier tile. | Other occupied accumulator slots in TMEM, with tile coordinates, ring state and accumulator addressing in registers. |
| MMA operand beat | Wait on the current beat's operand-ready phase, including when the producer issued it ahead of the consumer. Issue that beat's MMA chain, then commit its operand-slot release on completion. Commit output readiness after the final beat of the current output tile. Later operand transfers can overlap in-flight MMA. | Current operand fragments in shared memory and current FP32 accumulator in TMEM. Registers carry descriptors, addresses and phase state through issue and commit. |
| Epilogue tile entry | Wait for the current output tile's final MMA completion in its accumulator slot. A prior output store can still be in flight. | Current accumulator in TMEM, the previous output in the shared staging tile, and tile/phase/address state in registers. |
| Epilogue load, pack and stage | Issue the current tile's TMEM load before draining the previous tile's store. Wait for the current tile's TMEM load before consuming the FP32 fragment, and for the previous store's shared-memory read before overwriting the staging tile. Packing ends the FP32 live range of the values it converts. | Unconverted FP32 fragments may coexist with packed pieces of this tile and staging addresses. Count the packed output, conversions and layout/address temporaries against the non-accumulator cap. |
| Epilogue release and store | Release the current accumulator once the epilogue has staged its result. Order the shared writes before issuing that tile's TMA store. The next iteration waits for this store only at staging-buffer reuse. Drain the final tile's store on exit. | The output payload is in shared memory. Store descriptors, coordinates and boundary state remain live. The next MMA can use a released slot while the store is in flight. |

**Expressibility** — [MEASURED, pipeline probe API and lowering records in the Worked Example]. Supply uses [EXPR: A=mbarrier.wait and tma.async_copy_global_to_shared; B=mbarrier.try_wait.parity.shared.b64 and cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes; C=-]. MMA uses [EXPR: A=tcgen05_mma and tcgen05_commit; B=tcgen05.mma.cta_group::1.kind::f16 and tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64; C=-]. Epilogue reuse uses [EXPR: A=tma.store_wait; B=cp.async.bulk.wait_group.read; C=-]. The role-specific issue and wait counts and the starting depths are in the Worked Example.

**Barrier-stall attribution** [VERIFY: ncu-direct] — Record `stall_barrier` alongside the matched readings for diagnosis. If it rises while `tensor_pct` falls, inspect which tile the wait protects and whether async work issues before that wait. Gate acceptance uses the wait-target probe and the tensor and spill readings.

#### M1-gate

- **Mechanism-verification line** [VERIFY: correctness] — Require a passing probe on the delivered tree for every persistent launch signature in the Worked Example. Record issue order and actual wait ownership, including reuse of both rings, the previous-store wait before staging overwrite, and the final drain. Check that the coexisting fragments fit each segment's non-accumulator cap. A schedule with the right instruction families and a wrong tile or phase fails.
- **Overlap and spill** [VERIFY: ncu-direct] — On the matched workloads, require `tensor_pct` at or above the fraction of the locked GB300 seed median specified in the Worked Example, and `spill_ld_sectors` and `spill_st_sectors` at their measured zero baseline. The tensor floor catches a loss of overlap while allowing profiling variation. Use the compiled lowering as supporting evidence in the probe report.
- **Correctness and timing** [VERIFY: correctness] — Use the full-group card reading on the delivery tree, reused under §6 when eligible. Require full numeric correctness and timing coverage. Compare the device geomean with the coverage reading on the same window and report against the scoring reference in §0. Official B200 acceptance follows §5.
- **Gate rulings** — Use the four states above. Settle the wait-target and register-budget probe at this gate.

## 4. Known dead ends

None from this run's student trajectory. Earlier official coverage results are recorded in the Worked Example.

## 5. Global correctness / performance gate

- Apply the unchanged card judges in `eval/bench.py` and `eval/leaderboard.py`, with the original workload inputs, repetitions and integrity checks. [ESTIMATE, card defaults] The SOL elementwise bound is `0.01 + 0.01 × abs(reference)` with matched ratio at least `0.99`. The card applies any workload overrides. A failed, missing, or untimed official case leaves full coverage unverified.
- Require an official B200 result for the exact exported source with all workloads correct and timed. Compute the geomean of the per-workload device timings and compare to the same-window scoring reference and §0 target. Compare official SOL to the public leader. Keep the seed artifact available and record future official coverage and scores against the exact candidate hashes.
- Use per-workload launch, correctness and finite timing records to diagnose coverage. If a case fails, identify the actual path and B200 error before attributing it to a mechanism. Local GB300 timing is diagnostic evidence.

## 6. Rules

- Freeze the destination-passing signature and M0 resource topology at closure. Stage depth is a starting value within the inherited topology. Tuning requires a later decision in the DAG.
- Sub-steps use compile and local contract-probe checks. Whole-machine evaluation during build belongs to the gate row. Build sub-steps are recorded as NEUTRAL. Mount each new launch-sensitive mechanism individually and smoke it. After the same multi-decision bundle fails whole-machine twice, unbundle it. Any temporary conservative form requires the failure trigger and a `[PLACEHOLDER: D<x>.<y> → <real form>]` record. Record `[RESTORED: D<x>.<y>]` on restoration and clear the placeholder ledger before gate acceptance.
- Delivery granularity is free within dependencies and declared companion groups. Record the gate as a separate acceptance row. After green, `[CLOSES: M<k>-gate]` can reuse the delivery reading on a separately filed gate row, and a notes-only gate can reuse the same tree's last KEEP reading.
- Measure each post-green commit once and mark the result's provenance. Revert clear independent regressions beyond the measured noise, with the declared companion-group exception settled at gate closure. For a bundled commit, join IDs with `+` and record shared budgets and knobs. Measure and revert at bundle granularity. Record dead ends against the composite ID and unbundle or change the precondition before retry.
- Mark readings with `[MEASURED, source]` and analytic expectations with `[ESTIMATE]` and their basis. Cite official submissions for official B200 readings.
- L0 allows `milestone.md`, the current `kernel.py`, `prior/` campaign and permitted seed files, repo harness files, and certified `hw_kb/triton/sm100/` material. Read local priors for evidence and reuse the checked-in entry directly. Code copied from a prior requires a permitting licence. The oracle, sealed reference internals, other branches, and equivalent upstream implementations are forbidden inputs to student work. Public material may inform mechanism descriptions. Reject iterations that copy online code into milestones, probes or the KB, disclose any kernel implementation body in the milestone, or use forbidden reference sources.
- An INFEASIBLE ruling requires a metric-by-metric reference comparison and a blocked reachability proof. [ESTIMATE, policy criterion] The driver stops only on a meta diagnosis of INFEASIBLE supported by `floor_opt > 1.20 × target` and a BLOCKED reachability ruling.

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

| Item | Value and evidence |
| --- | --- |
| Official workload group | [MEASURED, official B200 card and `arch_baseline.json`] All 43 workload IDs in `eval/leaderboard/problem.json` at `N=6144`, `K=4096`, with `M` from 1 to 8192. Use the exact group, including workload IDs with the same shape if present. |
| Starting source | [MEASURED, `prior/B200_CAMPAIGN.json` and checked-in SHA-256] Submission 107431 matches both `kernel.py` and `prior/submission.py` at `a891e687e61ed84a46b7bb0f5f6d96278ad5dad800c8dc78143d487b7103740b`. It timed 42/43 and reported partial SOL 0.396165. The campaign has no verified full-coverage best and lists no pending trial. The public B200 leader and official SOL goal are 1.0. |
| Isolated workload | [MEASURED, official B200 submission 107431 and card mapping] The only runtime error was `wl40`, `M=8192`, UUID `33a78bbf-0071-43b4-874b-60aee52b5f08`. The grader supplied no detail. For this workload the measured scoring baseline is 0.274128 ms and the board SOL reference is 0.228 ms. |
| Exact dispatch exception | [ESTIMATE, direct reuse of the config in `kernel.py`] For descriptor-eligible `M=8192` only, route to the existing `_strided_gemm` using tile `(32,64,64)`, four warps, and the existing three-stage starting value. Expected grid `(256,96)` follows from dividing the output by the tile. Keep the seed's empty-input handling, descriptor eligibility guard, row-vector route, and persistent selection outside the exception. |
| Resource check | [ESTIMATE, tensor dimensions and tile arithmetic] The alternative's unpadded operand stage payload is `3 × (32+64) × 64 × 2 = 36 KiB` per CTA. Verify compiled totals, actual register and TMEM allocations, and concurrent residency before timing. Use single-CTA tiles and no split-K scratch. The raw input/output payload is `2 × (8192×4096 + 6144×4096 + 8192×6144) = 208 MiB` before all other allocations. Apply the local `FK_TARGET_SMS=148` ceiling to the inherited persistent path. |
| Prior coverage regressions to check | [MEASURED, official B200 campaign and card mapping] Submission 107542 timed 37/43 and missed `M=1,40,48,216,224,240`, all outside its advertised `M≥4096` change. Submission 107437 timed 39/43 and missed `M=15,24,72,200`. The exact seed timed those cases. Probe the isolated workload and these regressions explicitly within the full group. |
| Falsification | [ESTIMATE, coverage difference] The targeted change should produce one additional completed workload and maintain the seed route on every other workload. Compare the seed and candidate on GB300 for launch behavior and correctness under the B200 limits. The official SM100 grader settles whether the runtime error is resolved and supplies the first full-coverage score if all cases pass. |

### D1.1 persistent pipeline readings

- [MEASURED, locked GB300 pipeline probe `rsi-pipeline-contract.t9Lo2B`] The seed SHA-256 in the Starting source row supplied the persistent path. NCU profiled three calls per workload through the normal entry, with the card inputs, SM and memory clocks at 1500 and 3996 MHz, and `FK_TARGET_SMS=148`. The source's persistent path also compiled offline for SM100a. The default tile has both a single-wave and a multi-wave launch in the table. GB300 readings anchor local mechanism checks. [GPU job log](/tmp/rsi-pipeline-contract.t9Lo2B/job-final.log) · [Probe verdict](/tmp/rsi-pipeline-contract.t9Lo2B/probe-verdict.txt)
- [MEASURED, probe PTX and cubin disassembly] Each operand beat issues one logical TMA transfer per operand, lowered to the total number of TMA loads in the table. The producer primes the first beat and can issue up to the operand-ring depth before a slot must be reused. There is one operand release commit per beat and one accumulator-ready commit per output tile. The preceding store wait uses `pendings=0` for the one staging tile, as does the final drain. The first output tile has no preceding store. Store reuse is exercised on the multi-wave rows.
- [MEASURED, GPU cubin and offline SM100a cubin live-range bill] Each cap is the observed upper bound across both builds, in live 32-bit GPR words per thread / uniform GPR words per warp. The epilogue load/pack/stage bill excludes still-unconverted values defined by a TMEM load and includes the packed results. The caps describe live fragments within the listed segments. The compiled launch footprint covers setup and teardown separately. [Live-range bill](/tmp/rsi-pipeline-contract.t9Lo2B/live-registers.txt)

| Workload, M | Output/K tile (M,N,K) | Operand / accumulator slots | TMA loads / MMA issues per beat | Grid CTAs | Shared memory bytes / TMEM columns | Local tensor_pct median |
| --- | --- | --- | --- | --- | --- | --- |
| wl30, 16 | 16,64,256 | 3 / 1 | 8 / 16 | 96 | 125020 / 32 | 5.04% |
| wl28, 32 | 32,64,256 | 3 / 1 | 8 / 16 | 96 | 151644 / 32 | 10.23% |
| wl24, 64 | 64,64,256 | 3 / 1 | 8 / 16 | 96 | 204892 / 64 | 19.91% |
| wl16, 128 | 128,64,128 | 4 / 1 | 4 / 8 | 96 | 213084 / 128 | 33.47% |
| wl8, 192 | 64,128,128 | 4 / 2 | 4 / 8 | 144 | 213092 / 256 | 52.23% |
| wl0, 256 | 128,128,128 | 3 / 2 | 4 / 8 | 96 | 229476 / 256 | 28.30% |
| wl37, 972 | 128,128,128 | 3 / 2 | 4 / 8 | 148 | 229476 / 256 | 52.63% |
| wl41, 2379 | 128,256,64 | 3 / 2 | 2 / 4 | 148 | 213092 / 512 | 56.22% |

| Workload | Supply | MMA tile entry | MMA operand beat | Epilogue tile entry | Epilogue load, pack and stage | Epilogue release and store |
| --- | --- | --- | --- | --- | --- | --- |
| wl30 | 5 / 44 | 8 / 15 | 8 / 53 | 13 / 7 | 18 / 12 | 12 / 12 |
| wl28 | 5 / 43 | 8 / 14 | 8 / 54 | 13 / 7 | 23 / 12 | 12 / 12 |
| wl24 | 5 / 43 | 8 / 15 | 8 / 53 | 13 / 7 | 30 / 12 | 12 / 12 |
| wl16 | 4 / 31 | 5 / 18 | 5 / 57 | 12 / 10 | 43 / 13 | 11 / 13 |
| wl8 | 4 / 31 | 4 / 21 | 4 / 48 | 11 / 14 | 27 / 15 | 10 / 15 |
| wl0 | 4 / 29 | 4 / 20 | 4 / 55 | 11 / 14 | 30 / 15 | 10 / 15 |
| wl37 | 4 / 29 | 4 / 20 | 4 / 55 | 11 / 13 | 30 / 15 | 10 / 15 |
| wl41 | 4 / 21 | 4 / 19 | 4 / 41 | 10 / 13 | 77 / 16 | 9 / 15 |

- [MEASURED, matched NCU profiles and compiled metadata] All readings show zero local-memory load and store sectors. Each launch uses a single-CTA tile, 256 threads, dynamic shared memory as listed, and zero global scratch. [ESTIMATE, §0 ceilings and compiled footprints] Opt-in shared memory limits these specializations to one CTA per SM even before checking registers and TMEM. The rounded TMEM allocation reaches the B200 limit on the widest tile.
- [ESTIMATE, local mechanism floor] Use 0.85 times each workload's measured tensor median to allow replay and run-to-run variation while screening for a material loss of tensor activity. A mismatched wait target or violation of the measured live-set cap fails even if that floor passes.
