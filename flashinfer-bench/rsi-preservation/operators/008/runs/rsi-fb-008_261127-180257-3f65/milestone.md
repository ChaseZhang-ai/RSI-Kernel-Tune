# Fixed-width FP16 GEMM milestone

## 0. Problem statement and target

Write the card's matrix product into the caller's destination. Use the full card and its frozen correctness, integrity and device-window timing protocol. The target platform is B200. Locked GB300 readings establish local launch and mechanism evidence. Official B200 results determine SOL and coverage.

The configured `arch_baseline.json` provides the official board timing anchor. The executable architecture reference is the shipped `prior/submission.py` entry `run`, identified by its source digest in the Worked Example. The card's eager matrix product remains the correctness reference.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

- Given FP16 `A[M,K]` and `B[N,K]`, the destination-passing interface `run(A, B, C)` writes the FP16 result `C[m,n] = sum_k A[m,k] * B[n,k]` into the caller-owned destination on the current stream.
- Honor logical indexing for supported strides and leave an empty destination untouched. Evaluate numerical equivalence using the frozen card judge.

## 2. Decision DAG + phase order

| Phase | Order | Closing gate |
|---|---|---|
| M0 | Recorded D0.1 KEEP → D0.2 architecture contract → whole-machine smoke | M0-gate |

D0.1 is the existing runnable checkpoint. D0.2 is the new DAG entry on that checkpoint. Freeze the signature and the topology qualified by M0. Operand stage count and accumulator slot count in the Worked Example are starting settings. Later tuning requires a separately planned decision and must account for the supply and consumer granularity together if those differ.

## 3. Decision details

### D0.2 Establish the executable-reference contract for D0.1

- **Action** — Qualify the existing entry against the executable reference's route-specific launch, dataflow and resource contract, and evaluate the direct-output candidate below on the route with a measured gap.
- **Purpose** — Account for the extra split finalizer and low tensor and warp activity on the representative route before freezing M0.
- **Trigger condition** — The first correctness KEEP has a different launch sequence on the representative workload in the Worked Example. Start with the latest official runtime-error workload IDs there. Match each candidate profile to the same card workload, seed, strides, dtype, hardware, software and locked clocks on the executable reference. Synchronize each normal-entry call and check the affected SM100 specializations and tail cases.
- **Cost** — Keeping an output tile in one CTA avoids partial-plane allocation, write and read traffic and a second launch. It trades for full K traversal by that owner, CTA-owned operand stages, FP32 TMEM and a drain exchange. Split routes pay for disjoint K ownership, FP32 global partial planes and a same-stream finalizer. Count actual compiled shared memory, register allocation granularity, warps, threads and TMEM across simultaneous CTAs. Apply the limits in `prior/HARDWARE.md` and account for total HBM use including the harness.
- **Depends on** — Root on the existing KEEP checkpoint in §2.

[VERIFY: ncu-direct] [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]

**Algorithm contract.** For the aligned descriptor route, each persistent CTA owns a sequence of output tiles for its K partition. A full-K owner writes directly to the destination in one launch. A split owner writes a disjoint FP32 partial plane. Use a tile-rounded pitch for the planes when whole-tile stores write padded rows. The same-stream finalizer sums only valid logical rows in FP32 and converts once to FP16. Preserve the aligned single-row vector route and the stride-aware route for descriptor-ineligible data. Check the normal-entry route before interpreting any metric.

**Hardware contract.** The descriptor path has distinct load, MMA and drain roles. A pair of CTA-owned SMEM faces supplies one logical consumer K beat. The FP32 accumulator stays in CTA-owned TMEM over that tile's K traversal. The intermediate MMA-to-MMA operand ledger is empty. The operand and output paths are recorded here because they define the shared allocations.

| Buffer and owner | Producer and write face | Consumer, read face and release |
|---|---|---|
| Operand rings, CTA load role | Paired TMA bulk writes | MMA reads both SMEM descriptors. Each stage can be reused when its preceding MMA read retires. [MEASURED, job 1795759841] |
| Ready/free state, CTA roles | TMA completion, MMA retirement and drain release | Consumers wait for the corresponding stage or accumulator generation. State lives for the CTA. [MEASURED, job 1795759841] |
| FP32 accumulator, CTA MMA role | Tensor-core updates in TMEM | Drain reads fragments from TMEM after tile completion and releases the slot after its last read. [MEASURED, job 1795759841] |
| Output exchange, CTA drain role | Shared fragment store after TMEM readback | TMA bulk store reads SMEM. Reuse follows the preceding store's completion. [MEASURED, job 1795759841, compiled IR/PTX and SASS] |
| Partial planes, split route | Each partition writes its own FP32 plane | Finalizer reads in stream order. Plane lifetime ends with the finalizer. [MEASURED, job 1795759841, synchronized routes and source ABI] |

**Issue order and live sets.** The prologue issues the first paired load before its consuming MMA. Supply can post later pairs while MMA consumes a prior beat. When the ring wraps, supply waits for the old beat that used that slot. MMA waits for the pair for its current beat and for the previous tile's drain to release the accumulator slot when it wraps. Drain waits for the current tile's MMA completion. After TMEM readback, the writeback moves one converted fragment at a time through the shared output face. The previous store must finish before that face is overwritten. The terminal store is drained before exit. These relations and the non-accumulator live-word bounds for prologue, supply, MMA, drain acquire, read/convert, exchange/store and tail come from the same compile audit in the Worked Example. Retain descriptors, indices and phase state in the supply and MMA segments. In the drain, conversion ends the upstream FP32 register live range on direct stores. Check surviving drain fragments and then address and phase lifetimes if local memory appears. A remaining spill or a premature stage, accumulator or exchange reuse falsifies the candidate's resource topology. [MEASURED, job 1795759841]

**Candidate for the recorded D0.1 route [ESTIMATE].** Test a route-local full-K owner with direct output, starting at the reference's tile, role and operand-pair granularity in the Worked Example. The hypothesis is that the matched route can remove the partial handover and recover steady tensor activity within the B200 budget. Use a paired probe on the current KEEP as control. Record the candidate's compiled specialization, normal-entry launch sequence, slot waits and live sets, static and dynamic SMEM, TMEM, register allocation, spill, main-kernel warp/tensor activity, and per-launch time. Use the standalone NCU window for both sides of the comparison and keep SASS as probe evidence. Run the full card on the trial and check the exact SM100 export before official evaluation. A wrong output, resource excess, unexpected finalizer, missing handoff, or tensor activity below the mechanism band falsifies this reference match. If a broader D0.1 redesign is needed, record it as a separately priced candidate using a reading on the current KEEP.

**Advisory attribution** [VERIFY: ncu-direct]. Record `stall_barrier`, long scoreboard stalls and producer and finalizer timings. Compute the resident warp ceiling from the compiled block, actual launch grid and device resources. On the representative workload, raw warp activity is largely explained by the difference in allocated warps per CTA at a similar grid and one resident CTA. Compare activity relative to that ceiling before attributing the difference to idle scheduling. Use `tensor_pct` and the normal-entry launch sequence for M0 acceptance.

### M0 Gate

- [ ] **Whole-machine smoke prerequisite.** On the delivered lineage, obtain a GPU probe PASS for successful lowering and synchronized completion at the real full-card extents, including all producer and finalizer launches and a supported stride-aware case.
- [ ] [VERIFY: correctness] Require full-card correctness and integrity. Where splits are used, check disjoint ownership and finalization over valid rows, including ragged tails.
- [ ] [VERIFY: ncu-direct] Confirm that the representative direct route has the reference's one owning GEMM launch per entry and zero main-kernel spill-load and spill-store sectors [MEASURED, job 1795797121]. Check the documented split/finalizer sequence where split is selected. Require a GPU probe PASS on the compiled supply, retirement and drain dependencies and check SM100 resource fit under `prior/HARDWARE.md`. Justify the CTA grid from tile and split ownership. Persistent workers, split planning and per-SM storage use the positive runtime `FK_TARGET_SMS` override clamped to the queried SM count, with the queried count used when the override is absent.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] On the matched representative workload, require the main GEMM median `tensor_pct` to reach the relaxed band in the Worked Example. The band catches the measured low-activity split path and permits modest variation from the reference's schedule. A faster wall-time reading with a mechanism miss requires re-attribution before closing.
- [ ] Record the full-card device-window geometric mean against the configured B200 timing baseline. Correctness and the architecture and mechanism checks close M0.

Record **PASS** with the measured observable and job. **DEFERRED** requires measured reachability at equivalent resources, measured non-response to available local levers with a mechanism explanation, and a named planned receiving gate and falsification test. Resolve applicable lines at this gate while no later receiver is planned. Use **N/A** only when runtime evidence establishes structural inapplicability, and remove that line. **INFEASIBLE** follows §6.

## 4. Known dead ends

The matched profile exposes an extra launch and lower tensor activity on the current tree. It does not establish that split K is unprofitable on other dispatch routes or that any of the official failures has been reproduced.

## 5. Global correctness / performance gate

- Use the frozen card's tolerance, coverage, integrity tests and timing window. Keep scoped readings for mechanism attribution. Full-group evidence is required for coverage.
- Report official B200 results by exact source digest. GB300 is used for smoke, correctness, compilation and mechanism attribution. Use official B200 timing and full coverage to compare correct B200 candidates.

## 6. Rules

- Use the frozen card, allowed in-tree prior material and certified hardware KB. Observe source licences before reuse. Use the seed as an executable measurement reference. Oracle bodies and protected competitor implementations are excluded. Reject copied kernel bodies and changes to the card, correctness checks or timing protocol.
- Choose delivery granularity within the DAG. Build-phase commits use compilation and probe self-checks. File a gate as its own row. After green, record the measured result and source for each delivery. A notes-only gate can reuse the result from the same KEEP tree.
- State shared budgets in a multi-decision commit and join its IDs with `+`. Attribute the result to the bundle. Mount newly introduced high-risk mechanisms individually with smoke coverage. If the same bundle fails the whole-machine check twice in succession, unbundle it under the policy's failure-response rule and clear any recorded placeholders before closing the gate.
- Mark measured observations [MEASURED] with their sources and derived thresholds and candidates [ESTIMATE] with their basis.
- An INFEASIBLE ruling requires a metric-by-metric comparison with the reference and the policy's reachability counter-proof. Stop through meta's `cause_class: INFEASIBLE`.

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

**Card and official timing [MEASURED, `eval/leaderboard/problem.json`, `arch_baseline.json`, `student/governor_ledger.jsonl`, `prior/B200_CAMPAIGN.json`].** The card has 43 workloads with `N=4096` and `K=14336`. Official device-window group geomeans are 0.0468682877 ms for the board baseline and 0.0197063862 ms for the configured target. The public leader is SOL 1.0. The campaign lists no full-coverage best. The latest official evaluation, 107161, timed 38 of 43 and reported RUNTIME_ERROR at wl4 (M=224), wl6 (M=208), wl10 (M=176), wl35 (M=7) and wl37 (M=972). Its digest differs from both the reference and the current KEEP. Local seed memcheck completed on that workload set [MEASURED, job 1795803076]. The current KEEP passed the full card at 0.0746 ms [MEASURED, job 1795803921]. Those local results leave the official runtime-error cause open. For the next SM100 export, start the normal-entry audit on those cases and check masking, partial-plane bounds and launch completion for each affected route [ESTIMATE, checks suggested by the workload-to-route mapping].

**Executable reference identity [MEASURED, `prior/SOURCES.json`, campaign record and job 1795797121].** The shipped seed has SHA-256 `da009679c98dac2fcd039887936af33a697313021af00a5b6dc0ae009e3aed99`, the source used for official submission 106594, which timed 40 of 43 and reported SOL 0.413696 on incomplete coverage. The exact seed is the NCU control at wl0. The capped seed derivative in archived job 1795759841 retained the same descriptor device pipeline and recorded its SASS, schedule and live-word budgets. Its dispatcher uses the local target cap of 148 SMs. Use the cap for any persistent profile that would otherwise exceed the target scheduling budget.

**Matched NCU at wl0 (M=256)** [MEASURED, seed job 1795797121 in run `261127-163052-f748` and current D0.1 job 1795804747]. Both jobs use the card's representative normal entry on GB300 with SM/memory clocks locked at 1500/3996 MHz. The medians below use eight calls. Reproduce the comparison using `FK_LB_WORKLOAD_SCOPE=wl0` and the unchanged `gpu_entry.sh ncu` in isolated reference and trial trees. Use other scopes in the same way for affected routes.

| Observable | Executable seed | Current D0.1 |
|---|---:|---:|
| Launches per entry | 1 GEMM | 1 GEMM + 1 partial finalizer |
| Main grid and block | 128 × 1 CTAs, 256 threads | 64 × 2 CTAs, 128 threads |
| Main dynamic SMEM | 213,084 B | 122,896 B |
| Main registers/thread observed | 255 | 202 |
| Main local load/store sectors | 0 / 0 | 0 / 0 |
| Main median active warps | 9.615% | 4.92% (sample high 5.03%) |
| Main median tensor activity | 58.635% | 36.92% |
| Main median active time | 43.584 µs | 67.696 µs |
| Finalizer median active time | N/A | 6.496 µs |

The measured main GEMM spends 24.112 µs longer in device activity and its median tensor activity is 21.715 percentage points lower [MEASURED, difference of the job medians]. The current split scratch allocation is 8 MiB [ESTIMATE, two FP32 planes of 256 × 4096 elements]. The observed shared allocations permit at most one CTA resident per SM for both main kernels [ESTIMATE, 228 KiB B200 shared limit]. On the 152-SM profiling device, their launch-wide warp ceilings are about 10.53% and 5.26%, derived from 128 CTA owners × 8 or 4 warps divided by 152 × 64 warp slots [ESTIMATE, launch footprints and warp limits]. The measured warp fractions are about 91% and 93% of those ceilings [ESTIMATE]. The M0 main-kernel tensor band is at least 52.77%, rounded from 90% of the seed median [ESTIMATE, job 1795797121 anchor]. The extra margin accommodates differences in Triton lowering. This is a local mechanism check. The official timing anchors are in the first paragraph of this example.

**Reference route and resource settings [MEASURED, seed dispatch and capped launch/SASS audit job 1795759841 in run `261127-053600-28c0`].** Descriptor eligibility uses contiguous layout and 16-byte aligned operands and output. The vector path handles eligible `M=1`. Descriptor launch sizes below follow measured dispatch or the capped dispatch's starting settings. Choose the persistent worker count as the lesser of the logical tile count and the effective SM budget divided among K partitions. Every listed descriptor specialization used a 256-thread block and fit one resident CTA within the B200 budget in the capped audit.

| Aligned descriptor M | Logical tile M × N × K | K partitions | Operand stages | Accumulator slots | Dynamic SMEM (B) | TMEM columns | Launches per call |
|---|---|---:|---:|---:|---:|---:|---:|
| 2–16 | 16 × 64 × 256 | 2 | 5 | 1 | 200,796 | 32 | 2 |
| 17–32 | 32 × 64 × 256 | 2 | 4 | 1 | 204,892 | 32 | 2 |
| 33–64 | 32 × 64 × 256 | 1 | 4 | 1 | 209,020 | 32 | 1 |
| 65–128 | 128 × 64 × 128 | 2 | 4 | 1 | 229,468 | 128 | 2 |
| 129–256 | 64 × 128 × 128 | 1 | 4 | 1 | 213,084 | 128 | 1 |
| Above 256 | 128 × 256 × 64 | 1 | 4 | 2 | 213,092 | 512 | 1 |

In the audit, the operand order is exchanged for the narrow-row tiles through `M=128`. The two descriptor configurations with an M-tile of 32 and one partition, or an N-tile of 256, use row grouping of 4. The latter drains 64 output columns per exchange. At wl0 the compiled SASS showed the TMA load, descriptor MMA, barrier, TMEM read and bulk output store families `UTMALDG / UTCHMMA / UTCBAR / LDTM / UTMASTG`. The static counts were `4 / 8 / 2 / 2 / 1`. The audited non-accumulator virtual live-word peaks, in the segment order above, were `22 / 25 / 29 / 26 / 91 / 57 / 1`. Use these as the starting segment budgets for the reference-shaped trial. The prologue requires the first ready pair, the MMA waits for the current reduction beat, and the supply and drain reuse waits target the previous users of their slots. These are compiled-probe observations, with zero spill in the reference audit [MEASURED, job 1795759841]. Apply the B200 limits from `prior/HARDWARE.md` to each compiled trial and check on the exact SM100 export.

