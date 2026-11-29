# rsi-fb-011 milestone

## 0. Problem statement and target

- Compute the dense FP16 projection `C = A @ B.T` through the card's destination-passing `kernel.py::run(A, B, C)`. The official workload list and dimensions are in `eval/leaderboard/problem.json` and Worked Example.
- The correctness golden is the definition's eager PyTorch matmul. The performance reference is SOL-ExecBench's board `T_b`. [MEASURED] Its B200 device-time geometric mean is `0.07118616651002772 ms` over the full group, using `cupti_kernel_span` (`arch_baseline.json`). The card runs via `gpu_entry.sh` and `eval/leaderboard.py`. `eval/ncu_run.py` is the profiling entry point where supported.
- The run ledger configures the equivalence threshold below for the full workload group. [ESTIMATE] Dividing that threshold by the measured reference gives approximately `0.55575 × T_b`.

target_ms: 0.0395617509
target_window: device

- [ESTIMATE] Use the supplied B200 ceilings for all designs and sweeps. The grading ISA is SM100/SM100a with 148 SMs and 8 TB/s advertised HBM bandwidth. The diagnosis uses 2.25 PFLOP/s dense FP16 as a favorable compute-floor assumption. GB300 SM103 results at the card's locked clocks provide local correctness and directional evidence. Compile the exported source for SM100 and use official B200 results for SOL comparisons. See `prior/HARDWARE.md` and the B200 target profile.
- [ESTIMATE] Enforce 48 KiB default/static and 227 KiB opt-in shared memory per CTA, 228 KiB per SM, 65,536 32-bit registers per SM and 255 per thread, 64 warps, 2,048 threads and 32 CTAs per SM, and 1,024 threads per CTA. For cluster use, cap at 8 CTAs unless explicit SM100 support and opt-in justify up to 16. Include padding, barriers, dynamic allocations and allocation granularity when accounting for total residency. TMEM is capped at 512 columns (256 KiB) per SM. HBM allocations across the submission, framework, and evaluator must fit within 180,000,000,000 bytes with runtime headroom.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Dtype | Layout and ownership |
|---|---|---|---|
| `A` | `M × K` | FP16 | Contiguous row-major input |
| `B` | `N × K` | FP16 | Contiguous row-major input, indexed by output column then reduction coordinate |
| `C` | `M × N` | FP16 | Contiguous row-major destination supplied by the caller |

- For each valid row `i` and column `j`, `C[i,j]` represents the sum over all `k` of `A[i,k] × B[j,k]`, rounded to FP16. The evaluator compares the caller's filled destination to the card golden and checks output sanity.
- For mismatches, check the weight axis, reduction coverage, partial row tiles, and complete, in-bounds destination writes.

## 2. Decision DAG + phase order

| Phase | Ordered decisions | Closing row |
|---|---|---|
| M0 | `D0.1` → `D0.2` and `D0.3` → `D0.4`. The direct and persistent branches both depend on the ABI and both precede the resource and dispatch audit. `D0.5` follows that audit. | `M0-gate` |

- The local starting point is the card's checked-in `kernel.py`. `prior/submission.py` is the identical seed recorded in `prior/SOURCES.json`. Its branch structure and starting values are source evidence for M0. The prior's B200 result is incomplete and the iteration-zero run stopped before delivering a student result.
- [MEASURED] The board reference provides the device-time baseline in §0. Its NCU and kernel tables are empty and `loop.toml` records `ncu_available = false`. Use observable launch traces and compiled artifacts for the M0 mechanism checks. Expected footprints are [ESTIMATE] from the seed's dispatch and the topology's resource formulas.

## 3. Decision details

### D0.1 Destination ABI and precision

- **Action** — Keep the destination-passing entry and give each output tile a single owner that accumulates the full reduction in FP32 and converts once to FP16 at write-out. [VERIFY: correctness]
- **Purpose** — Cover the card's row-major output exactly and preserve its comparison semantics without a cross-kernel intermediate.
- **Trigger condition** — Every official call, including calls with a partial output row tile.
- **Cost** — The FP32 sum stays live through the full reduction. There is no cross-kernel workspace or split-reduction ABI.
- **Depends on** — None.

### D0.2 Direct small-row dispatch

- **Action** — Keep the seed's row-count dispatch among the vector reduction, the direct masked tensor-core dot, and the weight-first descriptor dot, using the starting tiles and cutoffs in Worked Example. [VERIFY: ncu-direct]
- **Purpose** — Keep independent output-column tiles available when the row dimension is small and limit padded tensor-core work. The weight-first tile is transposed back to the destination's row-major convention at store.
- **Trigger condition** — The vector or small-row ranges in Worked Example.
- **Cost** — The vector branch streams weights and holds its FP32 reduction in registers. The dot branches keep one FP32 accumulator tile and current operand fragments live through the reduction. The direct dot masks the row tail and the descriptor branch bounds its input and output row tails. Compiler-managed staging holds only the operand slabs needed by the dot pipeline.
- **Depends on** — ⇐ D0.1.

[SYNC: none] The direct paths have no explicit producer/consumer role split. [GATHER: none] Operand addresses are affine. [PHASE: none] Each tile has one logical consumer.

### D0.3 Persistent tensor-core dataflow

- **Action** — Keep the seed's persistent output-tile ownership, with an affine descriptor-fed operand ring, one MMA consumer, two alternating FP32 accumulator slots in TMEM, and a sliced FP16 output drain. [VERIFY: ncu-direct]
- **Purpose** — Allow input supply to run ahead of MMA and the output drain to overlap MMA on a different tile while keeping the full reduction local to its CTA.
- **Trigger condition** — The persistent ranges in Worked Example.
- **Cost** — The shared operand stages, handoff state and output slice remain resident for the CTA lifetime. The FP32 accumulator slots consume TMEM and constrain simultaneous CTA residency. Register lifetimes follow the segment ledger below.
- **Depends on** — ⇐ D0.1.

[SYNC: mbarrier-pipeline] Per-slot transactions hand off operand ownership, and separate completion and release state protects the accumulator slots. [GATHER: none] Descriptors use affine coordinates. [PHASE: none] The MMA role has a single logical consumer.

**Intermediate consumption-path ledger** — None. No MMA result is consumed by a second MMA. The operand slabs serve the original A and B inputs, and the output staging slice serves the final write to C.

| Shared buffer | Ownership and lifetime | Write access | Read access |
|---|---|---|---|
| A and B operand slabs | Producer publishes each stage. MMA holds the stage through operand-read retirement. | [ESTIMATE] TMA bulk to shared | [ESTIMATE] MMA shared-descriptor read |
| FP16 output slice | Drain owns the slice until the bulk store releases it. | [ESTIMATE] Cooperative shared store from the converted slice | [ESTIMATE] TMA bulk from shared |
| Handoff state | CTA-lifetime state for operand readiness and reuse, and accumulator completion and reuse | [ESTIMATE] Barrier arrival or completion | [ESTIMATE] Slot-specific wait |

| Segment | Issue, wait and overlap contract | Live-set budget and release |
|---|---|---|
| Supply and MMA | Supply can issue later stages while MMA consumes an earlier stage. At entry, MMA needs publication of the first operand stage. For the current reduction beat it waits on that beat's ready stage, and supply waits on retirement of the prior generation before it reuses that stage. | [ESTIMATE] One staging slab pair per pipeline stage. The issuing roles keep descriptors, coordinates and handoff state in registers. The running sum occupies the current TMEM slot. |
| MMA and output drain | The drain waits for reduction completion of the output tile it is consuming. MMA can issue a newer tile into the other slot. Before reuse, MMA waits for the drain's release from the previous generation of that slot. | [ESTIMATE] Two full accumulator slots. The drain holds at most one FP32 slice and its FP16 conversion per output step, plus addressing state. Conversion ends the FP32 register live range. |
| Slice reuse and exit | The drain waits for the preceding store's read of output shared memory before it overwrites that slice and drains the final pending store before exit. | [ESTIMATE] One shared output slice. If the compiled live set exceeds budget, first shorten the slice temporaries' lifetime, then report persistent spills or excess residency to meta as a falsification of the budget. |

The seed stage counts are starting values. A stage supplies one logical reduction tile to the consumer. Any later proposal to change supply granularity must account for the consumer's granularity and obtain a joint verdict if they differ.

### D0.4 Portable launch and resource audit

- **Action** — Bound the persistent grid by available tile work and `FK_TARGET_SMS` clamped to the runtime device SM count, using the queried count when the override is absent. Audit compiled resources for the direct and persistent branches under the B200 ceilings. [VERIFY: ncu-direct]
- **Purpose** — Exercise B200-sized scheduling on GB300 and keep the exported path valid at the grading limits.
- **Trigger condition** — Before timing a candidate or any tuning configuration. Apply the same scheduling limit if persistent workspaces or plan heuristics are introduced.
- **Cost** — The persistent grid may launch fewer blocks locally than the device can support. Budget on the strictest of shared memory, registers, TMEM, threads, warps and architectural CTA residency limits, including allocation rounding. Check launch and allocation metadata where available and account separately for native HBM allocations.
- **Depends on** — ⇐ D0.2 ⇐ D0.3.

### D0.5 Persistent generation and register audit

- **Action** — Attach a paired issue/wait and register live-set report for D0.3 to the persistent probe in M0 Gate item 4. [VERIFY: ncu-direct]
- **Purpose** — Preserve producer lookahead and the drain's overlap with the next MMA tile while bounding the fragments that can coexist in each role.
- **Trigger condition** — Every persistent specialization in the delivery. Exercise both ring wraps and the store tail, including successive output tiles on the same CTA.
- **Cost** — The audit needs a synchronized GPU probe and per-segment register liveness on its uninstrumented binary. If a cap is exceeded, end each FP32 temporary's lifetime at its final conversion, then shorten the lifetime of address and pack temporaries. A remaining over-cap segment or spill falsifies the budget and goes back to meta with the measured row.
- **Depends on** — ⇐ D0.3 ⇐ D0.4.

Let `b` be the CTA's operand beat across tile boundaries, `S` the operand-ring depth, `t` the CTA-local output tile, and `j` its drain slice. A generation means the current logical occupant of a physical slot. The ring depth and wait encoding remain separate from these wait-target relations.

| Segment | Issue, wait and overlap relation | Allowed coexistence |
|---|---|---|
| Prologue | The first use of each slot sees initialized free state. The producer can issue up to `S` beats before it needs a reused slot. The first MMA requires publication of beat zero, so the minimum pre-warm is one published beat. Later free slots can be filled while MMA runs. | Descriptor bases, warp and CTA state, barrier setup and TMEM allocation handles. |
| Operand supply | Before issuing both transfers for beat `b`, wait for the MMA retirement of `b−S` on a reused stage. Publish `b` once both transfers arrive. Transfers for later free beats can issue while MMA works on an earlier beat. | Descriptor bases, current coordinates, stage address, phase and transaction state. Operand payloads reside in shared memory. |
| MMA | Before tile `t` claims its TMEM slot on reuse, wait for the drain release of tile `t−2`. Each current beat `b` waits for the producer's publication of exactly `b`. Its MMA completion releases that operand stage. Publish tile `t` completion after its final MMA. The MMA role can start `t+1` in the other slot while the drain handles `t`. | Current beat's shared operand descriptors, slot and phase state, and TMEM handles. The running FP32 sums reside in TMEM. |
| Drain admission | The drain for tile `t` waits for the MMA completion of that same tile generation before its first TMEM read. MMA for `t+1` has no dependency on the drain release of `t`. | Tile coordinates, completion state, TMEM slice address and shared-output addressing state. No output payload is needed before the completion wait. |
| Slice conversion and store | A slice's load and conversion can advance while the preceding store group owns the shared slice. Before overwriting shared memory for slice `j), wait for the store of `j−1` to finish reading it. At a tile boundary the predecessor is the previous tile's last slice. The new store group is issued after the shared write is visible. | One slice's FP32 inputs and packed FP16 values may coexist during conversion. Each FP32 input dies at its final conversion. The preceding FP16 payload occupies the shared slice while the current slice is materialized in registers. |
| Slot release and exit | Release tile `t` after its last TMEM read and the final slice's store issue. That release enables MMA for `t+2`. Before exit, wait for the final store group's shared read and verify destination visibility after synchronization. | Slot release and store-group bookkeeping and teardown handles. No drain fragment remains live after the final store issue. |

- [MEASURED, job 1795758493] The existing smoke executed both wraps. The Worked Example records the paired schedule and live-set evidence. For the delivery probe, report the logical generation of each wait and its matching completion or release. Use generated control flow to align the targets, tile-distinct outputs to check wrap and exit, and GPU event ordering to witness one supply/MMA overlap and one drain/next-tile MMA overlap. A serialized schedule, a mismatched generation, an output mismatch on wrap or a cap violation fails the contract. Keep SASS evidence in the report.
- [ESTIMATE] Use the measured Worked Example maxima as candidate caps for the delivered binaries, with separate counts for live 32-bit per-thread GPRs and warp-uniform registers. Include addressing and any FP32 drain copy in those counts. Audit the SM100 build against the same caps and the B200 occupancy limits in D0.4. Use the uninstrumented binary for liveness and spill checks.

### M0 Gate

1. **Smoke prerequisite.** Obtain a passing whole-machine `PROBE_REQUEST` certificate on the delivery tree. Lower and launch every dispatched kernel at its real card shapes and synchronize after each call. Record the covered workload IDs and launch results with `max_diff=n/a`. The launch preflight in the run log covers a single workload.
2. **Full correctness.** [VERIFY: correctness] The unmodified card reports PASS on all official workloads and all enabled judge checks per §5. Submit `M0-gate` as its own row after the decisions and smoke certificate are in the ledger.
3. **Architecture conformance.** [VERIFY: ncu-direct] Use the GPU probe's launch trace and compiled launch metadata when NCU is unavailable. Verify each regime's selected kernel group, direct grids covering their output tiles, and persistent `grid_size = min(output tile count, effective SM count)`. Validate the target resource ceilings in §0 against compiled metadata and the allocation formulas in Worked Example. A wrong route, excess grid, or over-budget binary falsifies the contract.
4. **Mechanism-verification line.** [VERIFY: ncu-direct] [ESTIMATE] Each call has exactly one output-producing GPU kernel activity, from one output owner per tile and no cross-kernel reduction or materialization. Check device kernel activities with the card's CUPTI or profiler trace on each dispatch branch, including every descriptor configuration. Zero visible activities or any separate compute, reduction, or output-copy launch fails this line. For the persistent branch, the same GPU probe must report compiled IR evidence of descriptor transfers, tensor-core MMA and stage/slot handoffs and show a successful launch that wraps both rings. Missing IR evidence or failure on wrap falsifies the pipeline contract. Keep any SASS transcription as report evidence.
5. **Sync attribution.** [VERIFY: ncu-direct] If a workload supplies `stall_barrier`, record it with `tensor_pct` and compare to a same-workload reference when available. This is advisory. The available baseline has no stall band, so the launch and compiled-artifact probe in item 4 is the handoff check.
6. **Timing record.** Record the card's device window and its per-workload timings, including a visible activity span for the workload flagged in Worked Example. M0 has no absolute latency cutoff. A good aggregate time cannot close a missing mechanism check.

**Four-state ruling.** PASS requires [MEASURED, job] evidence for the line. N/A (workload-structural) removes a line only when runtime evidence establishes structural inapplicability. DEFERRED requires a measured same-resource reference success, measured local non-response with an explanation, and a named planned receiving gate and lever with a falsification condition. A first-principles reachability estimate may replace the unavailable reference comparison with weaker evidence and a mandatory receiver falsification test. Correctness, structural completion and lines owned by the current phase are rigid. M0 has no receiving gate in this graph. INFEASIBLE requires the metric-by-metric comparison and counter-proof in §6. Leave a missed applicable line open, attribute its cause and settle all deferrals at their receiving gates.

## 4. Known dead ends

- The student status ledger is empty. No student decision has a correctness or performance verdict.

## 5. Global correctness / performance gate

- Run `eval/leaderboard.py` via the unchanged card on the full official workload list, with the destination supplied by the evaluator. The SOL judge checks shape and sanity, including nonfinite output and an all-zero solution against a nonzero reference. [ESTIMATE] The card's exact current defaults from `SOL_TOLERANCE_DEFAULTS` are `atol = rtol = 1e-2` and a matched fraction of at least `0.99` under `abs(C − ref) <= atol + rtol × abs(ref)`. The card applies any workload overrides and additional checks.
- For performance, use the full group's device-time geometric mean and the timing basis in §0. Record per-workload spans so a missing timer activity is visible. Treat the official board's reported public leader SOL as the comparison point for grading and use local GB300 timings only for directional comparisons.
- Treat high barrier stall with low tensor and DRAM activity as a handoff diagnostic when those counters exist. Follow launch failures through the last mounted mechanism. For a missing activity or extra launch, inspect the actual dispatch trace and synchronized completion before interpreting timings.

## 6. Rules

- Process the DAG top-down. Freeze the public signature and M0 resource topology after acceptance. The stage counts in Worked Example are starting values. Later lever sweeps require a planned decision and a B200-safe domain.
- Delivery granularity follows the dependency graph. Before first correctness PASS, substeps are NEUTRAL and use a build self-check (compile plus local GPU probe). Mount new high-risk mechanisms one at a time with a smoke after each mount. After green, measure each delivery once, respect the best-time watermark outside noise, and record bundled IDs joined by `+` and the budgets or knobs they share. A reverted bundle is one dead-end entry under its composite ID. The closing gate is a separate ledger row.
- If the same bundle FAILs whole-machine twice in a row, unbundle it. Use a conservative form only as the triggered recovery if necessary. Record `[PLACEHOLDER: D<x>.<y> → <real form>]` and `[RESTORED: D<x>.<y>]` on the corresponding deliveries, and clear the placeholder ledger before gate acceptance.
- Label job observations [MEASURED, job] and predictions [ESTIMATE] with their basis. Cite card settings, source-derived parameters and hardware ceilings where used.
- Allowed reads include the workspace `kernel.py`, `prior/`, card evaluator and rules, the Triton SM100 KB and permitted public material. Forbidden reads include paths designated as reference source or teacher-only by the card, the Oracle implementation, and equivalent reference implementations on other branches. Enforce the card's harness and L0 checks. Reject harness edits, source leakage, and copied online code in the milestone, KB or a probe. Use the existing checked-in seed in place. `prior/SOURCES.json` gives the supplied file an unknown license, so taking code from a prior file requires a confirmed compatible license.
- To rule INFEASIBLE, compare missed metrics against the reference under the same resources and present a measured or analytic target counter-proof. A metric met by the reference under the same resources cannot support this ruling. Stopping requires the meta diagnosis to show BLOCKED with `floor_opt > target × 1.20` [ESTIMATE, policy cutoff].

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

The fixed card axes are `N=28672` and `K=4096`. These shapes and workload IDs are from `eval/leaderboard/problem.json`.

| Workloads in card order | `M` values |
|---|---|
| `wl0–wl31` | 256 down to 8 in steps of 8 |
| `wl32–wl42` | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

[ESTIMATE] Starting configurations transcribed from the checked-in seed. Tiles are `B_M × B_N × B_K` in logical output order. These are source-derived parameters, and M0 requires the actual compiled and launch readings.

| Dispatch condition | Tile or work per CTA | Launch starting values |
|---|---|---|
| `M = 1` | 4 columns, full K reduction | 4 warps |
| `1 < M ≤ 16` | `16 × 64 × 128` | 2 warps, 4 stages |
| `16 < M ≤ 64` | `max(16, next_power_of_2(M)) × 64 × B_K` | 4 warps. `B_K=128`, 3 stages for `B_M≤32`. `B_K=64`, 4 stages otherwise. |
| `64 < M ≤ 128` or `256 < M ≤ 1024` | `128 × 256 × 64` | 4 stages, 64-column output slice, row-group size 8 |
| `128 < M ≤ 256` | `128 × 128 × 64` | 6 stages, 64-column output slice, row-group size 8 |
| `1024 < M < 4096` | `128 × 256 × 64` | 4 stages, 32-column output slice, row-group size 24 |
| `M ≥ 4096` | `128 × 256 × 64` | 4 stages, 32-column output slice, row-group size 16 |

- [ESTIMATE] Direct grids have `ceil(N/B_N)` CTAs. Persistent grids cover `ceil(M/B_M) × ceil(N/B_N)` logical tiles and use the capped launch count in D0.4. The persistent starting role requests are 4 output warps, 1 supply warp and 1 MMA warp. Read the effective compiled block size and resource usage.
- [ESTIMATE] Persistent shared payload is `2 × stages × B_K × (B_M + B_N) + 2 × B_M × output_slice_width` bytes. The rows above use 208 KiB, 208 KiB, or 200 KiB of payload per CTA, before barriers, padding and compiler scratch. Each payload accounts for more than half the SM ceiling and requires opt-in per-CTA capacity. Two full-width FP32 TMEM slots consume 256 or 512 columns per CTA before any allocation rounding. Budget one resident persistent CTA per SM for these starts and reject any compiled configuration that exceeds the CTA or SM ceilings.

[MEASURED, GB300 card probe 06:09:22 UTC] All five persistent dispatch rows passed tile-distinct exact-output checks with zero compiled spills at the card's locked clocks and effective SM count of 148. The table records peak live GPRs per thread and separate peak live uniform registers per warp from the launched SM103 binaries. The liveness extraction includes wait retry blocks and excludes compiler trap calls. It counts drain copies as register payload and leaves the TMEM running sum in the separate TMEM budget. The disassembly-only copies normalized the allocation metadata for the liveness reader while preserving the instruction bytes.

| D0.5 segment | Peak live GPRs per thread | Peak live uniform registers per warp |
|---|---|---|
| Prologue | 7 | 35 |
| Operand supply | 5 | 23 |
| MMA | 4 | 40 |
| Drain admission | 21 | 10 |
| Slice conversion and store | 87 for 64-column slices, 48 for 32-column slices | 16 |
| Slot release and exit | 14 for 64-column slices, 10 for 32-column slices | 7 |

- [MEASURED, GB300 instrumented card probe 06:11:50 UTC] On `wl37`, all eight trials showed supply issues for beats 4–6 between the first and last MMA issue of CTA-local tile zero. The drain windows of tiles zero and one each intersected the MMA issue window of their successor tile. Synchronized output matched exactly. The instrumented run establishes event order. The uninstrumented binaries supply the register readings above.
- [MEASURED, SM100 compile check 06:12:19 UTC] The five persistent dispatch rows compiled within the B200 shared-memory and TMEM limits. Their persistent instruction disassembly and segment liveness matched the SM103 readings. B200 runtime validation remains open.
- [MEASURED] `prior/baseline-b200.json` records the seed's standalone result at 42 of 43 timed workloads with no verified SOL. The corresponding collection record marks `wl25` (`M=56`) as missing timing activity and lists public leader SOL `1.0`. Record an explicit activity span for `wl25` at M0 and compare full-coverage submissions on the official board.
- [ESTIMATE] The favorable compute floor from the diagnosis is `geomean(2 × M × N × K / 2.25e15) × 1000 ≈ 0.00949 ms`. This is below the configured target. The floor omits traffic, synchronization and launch costs.
