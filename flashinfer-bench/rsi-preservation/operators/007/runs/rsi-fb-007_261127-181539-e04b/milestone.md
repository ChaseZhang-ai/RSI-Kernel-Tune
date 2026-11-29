# rsi-fb-007 milestone

## 0. Problem statement and target

- Operator scope is the complete SOL-ExecBench card in `eval/leaderboard/problem.json`. See the Worked Example for the shape and dispatch regimes.
- The correctness reference is the definition's eager matrix product. `gpu_entry.sh` and `eval/bench.py` run the frozen card. The timing reference is the board's `T_b` declared in `loop.toml`, with no same-job reference timing.
- [MEASURED, official B200 board archive] The device-window `T_b` geometric mean is 0.016594995338012168 ms in `arch_baseline.json` (`cupti_kernel_span`). The board's per-workload `T_SOL` readings in the card give the configured target by geometric mean.
- [MEASURED, official B200 campaign archive] The public SOL leader is 1.0. The campaign has no full-coverage score. Seed submission 106593 timed 41 of 43 workloads and reported partial SOL 0.395836. Submission 107418 is queued on a distinct source hash. Source and status are recorded in `prior/B200_CAMPAIGN.json`.
- Target hardware is B200 SM100/SM100a. Local GB300 SM103 jobs establish launch, correctness and diagnostics. Official B200 results determine leaderboard progress.

target_ms: 0.0060404858
target_window: device

## 1. Problem contract (Math Spec)

- Destination-passing interface `run(A, B, C)`. The caller supplies FP16 `A[M,K]`, `B[N,K]` and the FP16 destination `C[M,N]`. The output contract is the complete logical destination with the caller's layout.
- For each logical output row and column, `C[m,n] = sum_k A[m,k] * B[n,k]`. The seed uses FP32 accumulation and converts the final result to FP16. Its stride-aware path preserves the logical indexing for inputs or destinations outside the dense-path layout/alignment contract.

## 2. Decision DAG + phase order

- M0 establishes a runnable, correct seed lineage. `D0.1` supplies attribution evidence for two independent conditional repairs, `D0.2 ⇐ D0.1` and `D0.3 ⇐ D0.1`. Each repair can land separately. Close `M0-gate` after both triggers have been adjudicated on evidence and any triggered repairs have passed their checks.
- The shipped `kernel.py` is the implementation under test. `prior/SOURCES.json` identifies the matching seed. The board archive supplies timing anchors and has no reference instruction or stall signature for these paths.

## 3. Decision details

### M0 — Establish seed coverage

#### D0.1 Seed launch and dispatch baseline

- **Action**: Replay the shipped seed through its public destination-passing entry, prioritizing the Worked Example's dispatch and tail cases, then cover the full official workload group.
- **Purpose**: Establish the first runnable lineage and determine whether either failure reported for the earlier source reproduces on the current seed.
- **Trigger condition**: Awaiting the first full-group seed verdict. Start with the exact seed source and record its hash, the build target, the selected launch path, synchronized completion, and the per-workload correctness result. Check the priority workloads in isolation so a device error in one row cannot hide another.
- **Cost**: One scoped diagnostic pass followed by the full group. Preserve the seed's launch and storage topology. If a persistent launch would exceed the effective target SM count, reproduce with the capped count in the diagnostic probe and correct only host scheduling for the card run. Record the source hash and cap mode separately.
- **Depends on**: None.
- [VERIFY: correctness] Use the existing runner and card inputs. Capture the actual launched path in the probe. Run compile and synchronized launch smoke first, then use the card's correctness judge. A compile result establishes lowering only.
- **Dispatch and resource-topology contract**: Preserve a single native launch per positive-size call, affine addressing, and the seed's layout/alignment-first dispatch. The direct paths keep their partial sums local, reduce them before the FP16 store where applicable, and use a stride-aware GEMM for the general layout. The persistent path streams both operands through shared rings to one MMA role and keeps FP32 accumulator slots in TMEM. The epilogue consumes a ready accumulator slot, then releases it for reuse. It writes a masked direct output or stages FP16 segments in shared memory for TMA output, according to the selected regime. There is no intermediate tensor passed between kernels and no MMA result reused as an MMA operand.
- **Resource ledger** [ESTIMATE, source-derived from `kernel.py`]: The operand rings use TMA fills and MMA descriptor reads. The output staging buffer exists only for the segmented path and uses register writeback and TMA reads. Duplicated storage is limited to the operand ring, accumulator slots, output staging on that path, and handoff barriers. The reader fills available stages ahead of the MMA consumer. The consumer waits on the current operand stage and the free accumulator slot for the current output tile. The writer waits on that tile's ready slot, and the segmented writer waits for the previous store before reusing its scratch. The epilogue processes one output segment at a time. Use compiled resource metadata to check the actual shared memory, registers, TMEM and residency against §5.
- **Topology rulings**: [SYNC: mbarrier-pipeline] for the inherited persistent supply handoffs. [GATHER: none] for affine operands. [PHASE: none] for the single persistent MMA consumer.
- **Lever starting values**: Use the seed's stage counts and layout defaults in the Worked Example for this baseline.

#### D0.2 Small-M dispatch and direct-store repair

- **Action**: Isolate and correct a reproduced failure in the small-M swapped-operand dispatch or its masked direct output.
- **Purpose**: Restore the correct mapping from accumulator lanes to logical output rows and columns, with complete in-bounds stores on partial row tiles.
- **Trigger condition**: D0.1 establishes a current-source launch or correctness failure on the priority small-M regime and localizes it to this path. If it passes, record the probe verdict and leave the path as shipped.
- **Cost**: A separate native decision and commit when triggered. Check dispatch selection, lane-to-output mapping and the row predicate. Re-run both priority small-M workloads and a full-row-tile control through the same judge. Preserve the persistent grid cap and shared-memory/TMEM bounds.
- **Depends on**: ⇐ D0.1
- [VERIFY: correctness] Require the scoped reproducer and control to pass on the repaired source. A passing seed replay records a closed trigger without a code change.

#### D0.3 Large-M partial-tile store repair

- **Action**: Isolate and correct a reproduced failure in the persistent segmented output path on a partial row tile.
- **Purpose**: Ensure the output descriptor and store path deliver every valid tail row and issue no out-of-range write.
- **Trigger condition**: D0.1 establishes a current-source launch or correctness failure on the priority large-M tail case and localizes it to this path. If it passes, record the probe verdict and leave the path as shipped.
- **Cost**: A separate native decision and commit when triggered. Check descriptor bounds, segment coverage and completion before scratch reuse. Re-run the priority tail case and a full-row-tile control. Keep any repair scoped to the failing output path and validate against the same B200 limits.
- **Depends on**: ⇐ D0.1
- [VERIFY: correctness] Require the scoped tail reproducer and control to pass on the repaired source. A passing seed replay records a closed trigger without a code change.

#### D0.4 Persistent-pipeline contract audit

- **Action**: Complete the D0.1 foundation record with the inherited exchange atoms, wait targets and segmented live-set limits below. On the current seed lineage, record the matching compiled evidence and synchronized replay verdict for each persistent output path.
- **Purpose**: Preserve the operand feed, accumulator handoff and writeback overlap across future changes. The contract ties each wait to the work it protects and limits the fragments kept live across that wait.
- **Trigger condition**: D0.1 has a runnable persistent seed. Use the exact inherited device code as the structural reference and compare each path on the tree being certified. Use a workload that rolls over the accumulator slots to check the segmented path.
- **Cost**: A compile and disassembly check per persistent specialization and a scoped runner replay for the direct and segmented paths. Check the compiled resource envelope against §5. If live ranges exceed the budget or spill, first end each FP32 fragment's lifetime at conversion, then shorten the lifetimes of address and control temporaries. If the excess survives both steps, report the role, segment and spill reading. Record any proposed change to the topology as an [ESTIMATE] candidate for a separately priced reopen.
- **Depends on**: ⇐ D0.1
- **Build self-check** [VERIFY: correctness]. Require synchronized completion and correct, complete writes on the Worked Example controls. Attach the SASS atom and wait-target transcription and the live-range bill to the probe report. The disassembly shows the permitted overlap windows. The runner establishes liveness and output coverage.

**Shared-memory exchange inventory** [MEASURED, inherited seed binary audit in Worked Example]

| Buffer | Write atom and producer | Read atom and consumer | Lifetime |
|---|---|---|---|
| Logical A ring | Bulk TMA global-to-shared (`UTMALDG.2D`) by the supply role | Shared descriptor operand of `UTCHMMA` by the MMA role, in the operand position selected by dispatch | One K-stage generation through MMA retirement |
| Logical B ring | Bulk TMA global-to-shared (`UTMALDG.2D`) by the supply role | Shared descriptor operand of `UTCHMMA` by the MMA role, in the complementary operand position | Same generation and retirement as the A stage |
| Segmented output scratch | Vector FP16 writeback (`STS.128`) by the epilogue | Bulk TMA shared-to-global (`UTMASTG.2D`) after the async proxy fence | One staged output segment through TMA source-read completion. Direct output uses predicated global stores. |
| Operand-ready barriers | Supply transaction expectation (`SYNCS.ARRIVE`) and TMA completion for both operands | MMA phase wait (`SYNCS.PHASECHK`) | One ready phase per populated operand stage |
| Operand-free barriers | MMA retirement commit (`UTCBAR`) | Supply phase wait (`SYNCS.PHASECHK`) | Release for the next generation of that operand stage |
| Accumulator-ready barriers | End-of-tile MMA commit (`UTCBAR`) | Epilogue phase wait (`SYNCS.PHASECHK`) | Publication of the current tile's complete TMEM slot |
| Accumulator-free barriers | Epilogue arrival (`SYNCS.ARRIVE`) after the last TMEM read completes | MMA phase wait (`SYNCS.PHASECHK`) | Release for the next generation of that TMEM slot |
| Compiler control mailboxes | Scalar shared stores (`STS` family), including the TMEM handle and role state | Scalar shared loads (`LDS` family, including byte reads of role state) | Setup, role dispatch and teardown. The compiler reuses setup scratch before payload staging. |

**Wait targets and coexisting fragments** [MEASURED, inherited seed binary audit in Worked Example]. A stage beat counts across successive output tiles within a worker. An output beat counts that worker's output tiles. Conversion ends the corresponding upstream FP32 live range in both output paths. The Worked Example gives the non-accumulator cap for every row.

| Segment | Wait target and allowed overlap | Coexisting fragments |
|---|---|---|
| Supply | A stage reuse waits for retirement of the beat one operand-ring turn earlier, which can belong to the preceding output tile. The initial free window lets supply run ahead by up to one ring. Only the head beat must be ready for first MMA issue. Future operand fills may proceed while the MMA role consumes earlier ready beats. | Tensor-map and shared addresses, coordinates, phase and transaction state. Operand payloads stay in the rings. |
| MMA | At output beat entry the free wait targets the prior occupant of the selected TMEM slot, one slot-ring turn earlier. Initial slots start free. Every K-stage wait targets TMA completion for that same beat of the current output tile. Commit operand release after that beat and publish slot readiness after the tile's final beat. The next ready stage can issue while the preceding MMA beat is in flight. | Shared operand descriptors, instruction descriptors, phase and loop state, and the TMEM slot handle. FP32 accumulation stays in TMEM. |
| Writer readiness | Wait for the MMA commit of the tile about to be written, with the matching slot phase. The first writer beat needs only its own tile's commit. The slot ring permits the MMA role to start the next assigned tile in a different slot while the segmented writer consumes the current tile. | Slot address, tile coordinates, predicates and output address setup. |
| Direct writeback | Wait for the current tile's TMEM load before releasing its slot. The completed register read allows the direct stores to continue after release. A next MMA tile on the same slot can start then, when the worker has further work. | One tile's FP32 load fragment and its progressively converted FP16 values, plus lane mapping, predicates and destination addresses. |
| Segmented writeback | TMEM load and conversion of the current segment can proceed before the scratch-reuse wait. That wait targets the previous issued TMA store's source read, from the previous segment or, at the tile boundary, the previous tile's last segment. The first segment of the first tile has no prior store. Release the accumulator slot after the last TMEM read completes. | FP32 and packed FP16 portions of a single TMEM segment, address and phase state, and the prior segment's already staged payload in shared memory. |
| Segmented drain | At worker exit, wait for the last TMA store's source read. | Store completion and loop-exit state. |

### M0 Gate

- [ ] **Whole-machine smoke certificate**. Before submitting the gate row, cite a runner `PROBE PASS` on the gate tree. Every dispatched kernel variant must lower and complete a synchronized launch at the card's real workload shapes.
- [ ] **Correctness** [VERIFY: correctness]. All official workloads pass the frozen card's numerical and integrity checks on the same tree. Record the per-workload result and evaluation job.
- [ ] **Architecture conformance and mechanism-verification line** [VERIFY: correctness]. From the smoke probe, require one completed native launch per workload and the expected path and effective grid for every regime. Check both priority small-M workloads for the swapped direct-store path and the priority large-M tail workload for the segmented output path, or the explicitly repaired path when the corresponding failure was reproduced. Use a separate sentinel-filled destination in the probe to confirm all valid output rows are written on the priority and control cases. Check compiled launch resources against §5 and account for concurrent CTAs.
- [ ] **Persistent handoff liveness** [VERIFY: correctness]. Require synchronized completion and correct output on persistent workloads that reuse operand stages and accumulator slots. The launch probe and card verdict establish handoff liveness. Keep `stall_barrier` advisory because the architecture-reference archive lacks a stall signature.
- [ ] **Persistent overlap mechanism** [VERIFY: ncu-direct]. When certifying D0.4, require the Worked Example's scoped `tensor_pct` floor on the same GB300 control and locked runner. This is a check for lost tensor utilization in the operand feed. Use the D0.4 wait-target report and slot-rollover replay for the segmented handoff.
- [ ] **Gate row**. Submit `M0-gate` separately on the certified tree. Archive the full-group device-window timing alongside correctness. M0 has no absolute performance cutoff.

**Gate rulings**

- **PASS**. Record one line per satisfied item with `[MEASURED, job …]` or the probe job and reading.
- **DEFERRED**. For an eligible missed metric, require a measured reference pass in the same resource envelope, measured lack of response to the local levers with a mechanism explanation, and a named later gate whose lever can falsify it. Carry the line as mandatory at that gate and give it a final ruling at the last gate.
- **INFEASIBLE**. Record the metric-by-metric reference comparison and reachability evidence required by §6.
- **N/A**. Remove a line only when structural inapplicability is discovered at runtime.

## 4. Known dead ends

- No student dead ends are recorded.
- [MEASURED, official B200 submission 106680] A different source hash timed 40 of 43 workloads and returned `RUNTIME_ERROR` with empty detail on the priority workloads listed below. [MEASURED, iteration 0 run log] The current seed compiled for those cases. Runtime and correctness remain to be checked on the current source.

## 5. Global correctness / performance gate

- Correctness is binary for the whole card. The card uses an elementwise bound of `max_atol + max_rtol × abs(reference)` with its matching-ratio, finite-output and integrity checks. The Worked Example records the card tolerances.
- Every figure used for performance acceptance must cover the entire card and match the declared device window. M0 records the first full-group reading. The global target in §0 is the official B200 device-window geometric mean. Track official SOL separately using the coordinator's full-coverage B200 verdict.
- [ESTIMATE, hardware bounds from `prior/HARDWARE.md`] B200 budgets for all probes and candidates are 48 KiB static/default shared memory per CTA, 227 KiB opt-in per CTA and 228 KiB per SM including padding and staging. Use at most 255 registers per thread and 65,536 per SM, with at most 1,024 threads per CTA, 2,048 threads, 64 warps and 32 CTAs per SM. The portable cluster ceiling is 8 CTAs, with explicit SM100 support and opt-in required for up to 16. TMEM has 512 columns per SM (256 KiB), with allocation granularity and simultaneous allocations counted. Cap total HBM use at 180,000,000,000 bytes including the harness and any native scratch, leaving runtime headroom.
- [ESTIMATE, scheduling bound from `prior/HARDWARE.md`] Derive the persistent worker limit from the minimum of the available work and effective SM count. When set, clamp `FK_TARGET_SMS` to the queried count. Its local setting is 148. Use the queried count on the grader when the override is absent. Verify the local launch metadata under that cap and cross-check the exported source for SM100.

## 6. Rules

- Sub-steps have build self-checks. The closing gate is the acceptance action and has its own ledger row. During build, record probe evidence for delivered changes. After first green, record one whole-card evaluation per changed tree and reuse the existing reading for unchanged-tree rows where the driver supports it. Use a separate record for each triggered repair.
- Introduce risky launch mechanisms one at a time and smoke each mount. If the same bundle FAILs twice in a row, unbundle it before retrying. If using a temporary conservative form after that trigger, write the required placeholder ledger markers and clear the ledger before submitting the gate.
- Label observed evidence `[MEASURED, job …]` with its source and analytic expectations `[ESTIMATE]` with their basis. Preserve the destination-passing interface, workload list, judge, inputs, clocks and timing protocol.
- Allowed implementation sources are the current workspace `kernel.py`, license-permitted material in `prior/` and the local Triton KB and DSL interfaces. Use the current branch, the read-only card infrastructure and the campaign records. The reference source paths configured in `loop.toml`, other branches, external same-operator implementations and sealed reference material are outside the student read scope. Online material may inform an independently written mechanism description. Reject copied implementation bodies in the milestone, KB or a probe and certify hardware-interface mechanisms through the KB GPU rules.
- INFEASIBLE requires a metric-by-metric reference comparison, a BLOCKED reachability ruling and an optimistic floor greater than the target multiplied by 1.20 [ESTIMATE, POLICY's reachability rule]. The meta diagnosis carries that ruling to the driver.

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

- [MEASURED, frozen `eval/leaderboard/problem.json`] The 43 workloads are `wl0` through `wl42`. `N = K = 4096` and the official `M` values span 1 through 8192. The card and `eval/leaderboard.py` use `max_atol = max_rtol = 0.01` and `required_matched_ratio = 0.99` for this group.
- [ESTIMATE, seed dispatch from `kernel.py`] For contiguous A, B and C with 16-byte pointer alignment, use the following reference dispatch. Check actual launch and allocation metadata against these source-derived expectations.

| Dispatch range | Seed path | Tile / starting stages | Accumulator slots and output |
|---|---|---|---|
| `M = 1` | GEMV | 4 output columns per CTA | FP32 reduction and FP16 output |
| `2 ≤ M ≤ 16` | Thin GEMM | 16 × 16 × 128, 4 interleaved local K parts, 3 stages | Local FP32 partials, masked output |
| `16 < M ≤ 128` | Persistent, swapped operands | `min(64, next_pow2(M)) × 64 × 256`, 3 operand stages | 1 FP32 TMEM slot, masked direct output |
| `128 < M ≤ 256` | Persistent, swapped operands | 64 × 128 × 128, 4 operand stages | 1 FP32 TMEM slot, masked direct output |
| `M > 256` | Persistent, unswapped operands | 128 × 256 × 64, 4 operand stages | 2 FP32 TMEM slots, 32-column TMA store segments |
| Noncontiguous or misaligned | Stride-aware GEMM | 32 × 64 × 64, 3 stages | FP32 accumulation, masked strided output |

- [ESTIMATE, seed source arithmetic] The persistent output groups are 1 row tile except for the unswapped path above `M = 1024`, which uses groups of 4. The launch sets 4 base warps for output and requests 1 supply warp and 1 MMA warp. The descriptors use the seed's default MMA shared layout for their respective tile shapes. Count the compiled block and register allocation, including warp specialization overhead. The two operand rings use 147,456 or 196,608 bytes in the smaller swapped regime and 196,608 bytes in the other persistent regimes from `stages × (tile_M + tile_N) × tile_K × 2`. The segmented epilogue adds 8,192 bytes from `tile_M × epilogue_N × 2`. Include the barrier storage, compiler padding and the resident CTA count in the actual resource check.
- [MEASURED, submission 106680 and frozen card] Check `wl17` (`M = 120`) and `wl38` (`M = 70`) first for D0.2, then `wl39` (`M = 2053`) for D0.3. [ESTIMATE, seed dispatch] The small pair selects the swapped direct path with 128 workers on the aligned inputs. The large case selects the segmented TMA path with 5 valid rows in the final row tile and 148 workers under the local B200 cap. Use `wl24` (`M = 64`) and `wl40` (`M = 8192`) as full-row-tile controls for their respective paths.
- [ESTIMATE, `roofline/peaks.toml` and the card] The optimistic dense FP16 floor is 0.00122031 ms as a full-card geometric mean, derived from `1,000 × (2 × M × N × K) / 2.5e15` per workload with a zero assumed serial residual. It provides reachability context only.

**D0.4 binary evidence and live-set caps**

- [MEASURED, local seed binary audit, source SHA-256 `425efe2541b63d7b2850bb5b058284af70b0993006d3a4043b830f18ee81345a`] Triton 3.6 compiled 13 distinct persistent specializations per target from the card dispatch with the 148-SM cap. SM100a and SM103a matched on access atoms and the peaks below. The `nvdisasm` live-range pass used a disassembly-only metadata adjustment and verified identical machine instructions. Maxima cover the successful pipeline paths, including wait retries. Entries report live non-accumulator 32-bit GPR words per lane, then live uniform words per warp. The GPR count includes packed values and address temporaries and excludes live FP32 TMEM readback values. Use these maxima as segment caps.

| Persistent regime | Supply | MMA | Writer readiness | Writeback | Final drain | Peak FP32 / total GPR words per lane in writeback |
|---|---:|---:|---:|---:|---:|---:|
| Swapped, `tile_M = 32`, `tile_K = 256` | 5 / 43 | 8 / 55 | 39 / 13 | 48 / 13 | — | 16 / 55 |
| Swapped, `tile_M = 64`, `tile_K = 256` | 5 / 43 | 7 / 53 | 72 / 10 | 86 / 10 | — | 32 / 103 |
| Swapped, `tile_K = 128` | 4 / 30 | 5 / 53 | 5 / 30 | 40 / 30 | — | 64 / 80 |
| Unswapped, segmented | 13 / 21 | 4 / 41 | 19 / 14 | 29 / 19 | 9 / 10 | 32 / 47 |

- [MEASURED, same binary audit] The K-stage supply emits 4, 2 or 1 TMA atoms per operand for `tile_K = 256, 128, 64`, respectively. The matching MMA stage emits 16, 8 or 4 descriptor-fed atoms before its release commit. The prologue can use the 3 or 4 initially free operand stages from the dispatch table. For worker output beat `t`, the direct path reuses the slot released by `t−1` and the segmented path reuses the slot released by `t−2`. The first 1 or 2 beats, respectively, start with free slots.
- [MEASURED, replay job 1795804301] The inherited seed passed the synchronized replay and frozen judge across all 43 workloads. Use `wl0` for the direct control and `wl40` for segmented slot rollover. [MEASURED, NCU job 1795807670] On the capped lineage, the representative `wl0` GB300 profile had median `tensor_pct = 22.24%` and minimum `21.73%`. [ESTIMATE, 90% of that minimum rounded down] Use `tensor_pct ≥ 19.5%` for the scoped local overlap check.
