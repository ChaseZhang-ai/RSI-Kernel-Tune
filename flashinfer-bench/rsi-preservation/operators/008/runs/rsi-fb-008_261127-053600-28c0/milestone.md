# rsi-fb-008 milestone

## 0. Problem statement and target

Implement destination-passing FP16 GEMM for the full SOL-ExecBench card. The fixed workload table is in the Worked Example, with `eval/leaderboard/problem.json` as its source.

- Correctness reference: the card's eager PyTorch definition, `torch.matmul(A, B.T)`, judged by `eval/leaderboard.py` via `eval/bench.py`.
- Timing reference: official B200 board `T_b`, device-window geometric mean `0.0468682877 ms` [MEASURED, `arch_baseline.json`]. The eager definition serves as the correctness judge. Profile the candidate via the card's `ncu` task and `eval/ncu_run.py`.
- Target: the board `T_SOL` geometric mean [MEASURED, workload card], about 42.05% of the board `T_b` geometric mean [ESTIMATE, ratio of the two aggregates]. Compare official scores on B200 over the full card.
- Grade on B200 SM100/SM100a. Hardware inputs [MEASURED, runtime B200 profile and development job] are 148 target SMs and locked clocks at 1500 MHz SM and 3996 MHz memory. The hardware model uses 2,500 TFLOP/s dense FP16 and 8 TB/s HBM [ESTIMATE, harness roofline peaks and target profile]. Use GB300 SM103 for local correctness and directional readings. Rebuild for SM100 on the grading device.

target_ms: 0.0197063862
target_window: device

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Dtype | Layout and ownership |
|---|---|---|---|
| A | M × K | FP16 | Row-major card input with K contiguous |
| B | N × K | FP16 | Row-major card input with K contiguous |
| C | M × N | FP16 | Row-major destination with N contiguous, supplied by caller |

`run(A, B, C)` writes the result into C on the calling stream. Each valid output element satisfies `C[m,n] = round_FP16(sum_k A[m,k] × B[n,k])` within the card's equivalence test. The sum is over the full logical K axis. Row padding has no mathematical effect. Preserve A and B.

## 2. Decision DAG + phase order

**M0 — Establish the runnable architecture.** Validate the in-tree starter against the frozen card, then deliver its route topology within the B200 resource envelope. `D0.1 → D0.2 → D0.3 → D0.4 → whole-machine smoke → M0-gate`. Existing portions of the starter can be verified together. The gate evaluates the completed tree.

- The board reference anchors timing. Its NCU fields in `arch_baseline.json` are empty. The successful local NCU preflight on the in-tree starter provides the architecture comparison for the profiled route. Job, shape, and readings are in the Worked Example.

## 3. Decision details

### D0.1 Destination and reduction contract

- Action — Preserve the destination-passing entry and deliver the starter's single-row, tiled GEMM, and stride-aware routes, with FP32 accumulation and FP32 partial reduction before the final FP16 store.
- Purpose — Give every card shape a complete path to C and preserve the starter's support for stride and alignment variations.
- Trigger condition — On the first delivery, check route selection and output ownership against the Worked Example. Use the single-row path for an aligned contiguous vector input, shape-dispatched GEMM for other aligned contiguous inputs, and the stride-aware path when descriptor preconditions fail.
- Cost — Small split-K routes add a finalizer launch and global partial traffic. The split-major FP32 scratch has independently padded row planes, is allocated by the dispatcher, and is completely overwritten over the logical output region by the producers. The finalizer reads only initialized logical rows after production on the same stream.
- Depends on — Root ⇒ D0.2.

[VERIFY: correctness] Check small and ragged rows, split-plane pitch, the last K partition, output strides, and the FP16 cast at the final destination. For the split route, check that a change to inputs changes the produced result and use the per-tensor diff to localize a broken handoff. The cross-kernel ABI is FP32 `[split, padded_M, N]` with unit stride along N, overwrite stores from the producer, and ordinary loads by the finalizer.

### D0.2 GEMM tile ownership and asynchronous data flow

- Action — Use the starter's persistent single-CTA-per-worker Tensor Core topology for descriptor GEMM, with an operand-ring producer, a Tensor Memory MMA owner, and an epilogue owner.
- Purpose — Keep each output accumulation resident through its assigned K partition and overlap operand staging and result drain with Tensor Core work.
- Trigger condition — Use this topology on the eligible tiled GEMM route in D0.1. Preserve the starting route geometry in the Worked Example.
- Cost — The CTA holds shared operand stages and a shared store tile, plus FP32 accumulators in Tensor Memory. Staging and epilogue depth start at the table's values [ESTIMATE, starter source]. They are lever starting values.
- Depends on — ⇐ D0.1 ⇒ D0.3.

[SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none] [VERIFY: ncu-direct]

| Shared buffer and owner | Write access | Read access and lifetime |
|---|---|---|
| A and B operand rings, supply role | TMA bulk load | Tensor Core shared-memory descriptors [SOURCE: smem]. Each affine K stage stays live until its MMA retires. Swapped shapes exchange the mathematical operand roles. |
| Epilogue exchange tile, drain role | Cooperative store of the converted Tensor Memory fragment | TMA bulk store. Keep the tile live until the store has consumed it. |
| Operand and accumulator handoff slots, CTA-local | Arrival and completion signals | Phase-matched consumption and reuse, with one slot per ring entry per direction. |

The access paths are sourced from the starter [ESTIMATE, `prior/submission.py`]. The MMA-to-MMA intermediate consumption ledger is empty. The epilogue is the only reader of completed Tensor Memory output and the split finalizer consumes the global scratch described in D0.1.

- **Supply and MMA** — Prime the operand pipeline with the first eligible K stage and let the producer fill available slots ahead of MMA. The MMA owner waits for the current tile's current K stage and releases that stage after use. The producer waits for the prior use of a reused slot while MMA can consume a different ready slot. Live data consist of the operand stages, the resident FP32 accumulators, and role-local addressing and phase state.
- **Drain** — Wait for the completed accumulator for the tile being drained. Permit MMA on a subsequent tile while the epilogue drains a different accumulator slot where the starting route has multiple slots. Hold at most one epilogue subtile fragment at a time [ESTIMATE, starter topology]. Conversion ends the register FP32 fragment's live range. Release the accumulator only after its last read, and finish stores before kernel exit.
- **Resource falsification** — If this topology exceeds the compiled resource bounds or spills, first shorten epilogue fragment lifetimes, then reduce concurrent temporary state within the same ownership and overlap. Persistent spills or invalid reuse after those checks falsify the initial budget and go back to meta with job evidence.

### D0.3 B200-safe worker and resource budget

- Action — Size persistent workers and split partitions from the effective runtime SM budget, and check compiled resource use and coverage for every route.
- Purpose — Preserve tile coverage and prevent local launch configurations from exceeding the grading device's capacity.
- Trigger condition — At launch planning, clamp a positive `FK_TARGET_SMS` override to the queried SM count. Use the queried count when the override is absent. Apply the effective cap to persistent grids, split planning, and any per-SM workspace, including tuning candidates.
- Cost — Persistent workers per split are bounded by the number of output tiles and the effective SM count divided across splits. Each worker walks its assigned tiles to completion. The working-set limits below account for simultaneous CTAs, workspace, and compiler allocations.
- Depends on — ⇐ D0.1, D0.2.

[VERIFY: ncu-direct] Apply the B200 limits [MEASURED, runtime hardware contract] of 48 KiB default/static SMEM per CTA, 227 KiB opt-in per CTA, and 228 KiB total per SM. Include static and dynamic storage, padding, and every stage. Enforce 65,536 registers per SM, at most 255 per thread, 64 warps, 2,048 threads, and 32 CTAs per SM, with at most 1,024 threads per CTA. Use compiler allocation granularity when computing residency. The persistent routes are single CTA, with at most 512 Tensor Memory columns per SM including every resident allocation. Respect the 180,000,000,000-byte HBM budget for inputs, outputs, reference and harness, allocator and native workspaces, and runtime headroom.

### D0.4 Pipeline issue order and segmented live-set contract

- Action — Verify D0.2's operand, MMA, and drain schedule together with the route's per-segment non-accumulator working-set caps.
- Purpose — Preserve independent operand lookahead and epilogue overlap while bounding the temporary state each role carries through its waits.
- Trigger condition — On the delivered descriptor GEMM, after D0.3 and before closing M0, verify the compiled issue and wait relations and the live sets together for an input from each starting descriptor configuration.
- Cost — Supply and MMA carry descriptors, barrier phase, and addressing state. The drain stages one output fragment in registers and one exchange subtile in SMEM. The per-role live-word caps and their evidence are in the Worked Example. D0.3 governs physical allocation and residency.
- Depends on — ⇐ D0.2, D0.3.

An operand beat is one paired A/B stage. Use `s` for the worker's beat across tile boundaries and `q` for its output-tile round. Use `S` for the operand ring depth and `A` for the accumulator slot count. The issue and lifetime relations below are [MEASURED, compiled pipeline audit in Worked Example]. The prologue count describes the readiness dependency and the initially free capacity.

| Segment | Issue order and wait target | Coexisting state under the segment cap |
|---|---|---|
| Prologue | The supply role can post to each initially free ring slot. MMA needs one ready beat, `s=0` of `q=0`, and its initially free accumulator slot. Supply can continue priming the ring while the first MMA starts. The drain begins when the first tile is complete. | Initialization state, then the supply role's normal live set and initially posted shared operands. |
| Supply | Reserve the slot for beat `s`, then post the two operand transfers for that beat. On wrap, reuse waits for the MMA retirement of `s−S` from the previous use of the slot. Posting later beats can proceed while MMA consumes an earlier ready beat in a different slot. | Ring descriptors, source coordinates, beat and phase state. Operand fragments reside in SMEM. |
| MMA | At the start of tile `q`, acquire its accumulator slot after drain release for `q−A` on wrap. For each `s), consume the readiness signal for that exact beat, posted earlier by the independent supply role. MMA retirement releases that operand slot. Publish readiness for `q` after its last MMA. | Current operand descriptors, TMEM address, and phase/loop state. FP32 accumulation remains in TMEM. |
| Drain acquire | Drain round `q` waits on the MMA completion published for `q` before its first TMEM read. With a spare accumulator slot, MMA for `q+1` can overlap drain of `q`. With one slot, supply can stage later operands while the MMA role waits for the drain release. | Current tile coordinates, accumulator slot address, and handoff state. |
| Drain read and conversion | Wait for the current subtile's TMEM read before using its register fragment. This read and its conversion may overlap the preceding subtile's exchange or store. On the FP16 path, narrowing ends the live range of the upstream FP32 values. On the split path, the store fragment stays FP32 through the SMEM write. | The current fragment's unread FP32 values and converted values can coexist during conversion. The preceding subtile can coexist in SMEM. |
| Drain exchange and store | Before overwriting the shared exchange tile, wait for the store from the previous subtile or the preceding tile's last subtile. The first wait has no earlier store. Stage the current fragment in shared memory and issue its store. The compiler can begin the next TMEM read after the preceding fragment has been staged. Release `q` after its last TMEM read. | Store-format registers until the shared write, exchange contents, and store addressing. A read of the next fragment can overlap the preceding exchange after its register payload has died. |
| Drain tail | Wait on the last store issued by this worker before teardown. | Final store state and no register data fragment. |

[VERIFY: ncu-direct] Use the existing M0 `tensor_pct` line as the overlap backstop. For D0.4, obtain an audited probe verdict on the delivered tree. Record the inferred first-fill depth, wait targets through ring reuse, the fragment lifetime at shared exchange, and each measured segment peak against its cap. Require completed launches and all predicates for `PROBE PASS max_diff=n/a`. Disassembly serves as report evidence.

If a cap is exceeded or a route spills, inspect the epilogue for extended FP32 or store-fragment lifetimes, then inspect excess address and phase state. A persistent excess, an invalid reuse, or a missed overlap backstop falsifies the contract on that tree. Report the failing segment and job and label any proposed revision [ESTIMATE].

### M0 Gate

- [ ] **Smoke prerequisite** — On the delivered tree, submit a whole-machine `PROBE_REQUEST` that uses the card's workload views and input and destination allocation to call the normal entry. Synchronize after each call. Cover every official workload and dispatched kernel, including the split finalizer, and exercise the stride-aware route at real extents in the probe. Require audited `PROBE PASS max_diff=n/a` with the job and workload coverage recorded before submitting `M0-gate`.
- [ ] [VERIFY: correctness] Every official workload passes the frozen card judge. Confirm split-route handoff continuity using the card's per-tensor result and check for unchanged output across distinct inputs if a split route fails.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] On the representative route, a single persistent Tensor Core kernel group has the starter's block and grid footprint in the Worked Example [MEASURED, job 1795757830]. Require `tensor_pct` at least 80% of that job's median [ESTIMATE, overlap health floor]. This catches loss of most staged overlap and allows moderate compiler and replay drift.
- [ ] [VERIFY: ncu-direct] The corresponding `stall_barrier` comparison is an attribution reading. Check whether it stays within 1.25× the starter's median [ESTIMATE, same-device noise band]. A miss directs inspection to stage readiness, reuse, and wait targets. Rule the overlap using the tensor-utilization line.
- [ ] [VERIFY: ncu-direct] Check B200 bounds and launch coverage on the compiled routes. The profiled starting route has zero local spill sectors [MEASURED, job 1795757830]. Require zero spill loads there and report any spill stores. When the driver omits NCU, use the card's standalone NCU task for the representative reading. If that collection path fails, use an audited probe of the compiled launch footprint and generated Tensor Core stage, consume, and reuse path for mechanism verification, with compiler metadata for resource limits and spills.
- [ ] Record the full-card geometric mean and per-workload device-time coverage from `gpu_entry.sh all` with the reported timer basis. Compare the aggregate to board `T_b` and record the gap to §0. A missing timing activity is an evaluation failure to diagnose. M0 has measured timing and no absolute latency threshold.

Record each gate line under the four-state ruling. **PASS** records the observed value and job. **DEFERRED** requires measured reference reachability at equivalent resources, measured local non-response with an explanation, and a named later gate whose decision can falsify the hypothesis. Correctness and structural completion are binary. **INFEASIBLE** requires the comparison and stop procedure in §6. **N/A** removes a line once its structural inapplicability is observed at runtime. M0 is the last gate in this patch and resolves all applicable lines. If timing lands while mechanism verification misses, attribute the timing and resolve the mechanism before closing M0.

## 4. Known dead ends

No measured student attempts. Iteration zero exited before evaluation because this milestone was absent. The NCU preflight is separate launch evidence.

## 5. Global correctness / performance gate

- Use the card defaults [MEASURED, `eval/leaderboard.py`] of absolute and relative tolerances `1e-2` and required matched fraction `0.99`. The card's elementwise match uses `abs(C − ref) ≤ atol + rtol × abs(ref)`. The card also checks shape, dtype, finite values, and its all-zero guard.
- Keep the existing card's coverage, clock lock, cold L2 per timed call, and single-call first-to-last activity device span. The device geometric mean is the driver metric. A fallback timer must retain its actual basis in the record. The official B200 score comes from the board's own per-workload readings.
- For a bad result, check dispatch, padded scratch pitch and initialized read extent on split-K, incomplete K coverage, tile edges, and conversion. For low tensor utilization with elevated barrier stalls, check stage readiness and reuse first. If register or shared-memory usage breaches the budget, inspect the concurrent live set and compiled launch before comparing performance.

## 6. Rules

- Build sub-decisions use compile and local probe self-checks. Before first correctness PASS, the driver records intermediate deliveries as NEUTRAL. Smoke newly mounted high-risk mechanisms one at a time. Submit the gate as its own row after smoke. After correctness PASS, a gate may reuse the same tree's KEEP reading under the driver's gate-record rules.
- If the same bundle FAILs twice in a row at compile, smoke, or full correctness, unbundle it and isolate the failing mechanism with a smaller probe. If a temporary conservative form is needed after those failures, use the driver's placeholder and restoration ledger and clear it before submitting the gate.
- Measure each post-green delivery once and record its source. Revert a clear regression outside measurement noise. Allow delivery in individual changes or bundles with shared budgets stated and IDs joined with `+`. Attribute a bundle's verdict to the bundle. Unbundle to establish independent evidence before retrying an unchanged failure combination.
- Freeze the entry signature and the resource topology on M0 closure. Planned later decisions may tune levers inside that topology. Mark evidence `[MEASURED]` with its source and derived expectations `[ESTIMATE]` with their basis.
- Read the in-tree starter, card and read-only harness, this milestone, `prior/`, the permitted local Triton sources, and the SM100 Triton KB. Respect the run's reference-source exclusions, other-branch restriction, and online-code boundary. Code reuse requires a permitting license. `prior/SOURCES.json` lists the prior submission's license as unknown. Use the already-present starter and its architecture evidence, preserve provenance, and write any new implementation independently. Reject any delivery that copies prohibited implementation bodies or modifies the frozen harness.
- To argue INFEASIBLE, provide a measured metric-by-metric reference comparison and the reachability counter-proof. Meta can stop only through `cause_class: INFEASIBLE` with BLOCKED reachability and `floor_opt > 1.20 × target`. The supplied floor is `0.00427107 ms` [ESTIMATE, dense FP16 compute floor over the card] and reachability is OPEN.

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

**Fixed workload table** [MEASURED, `eval/leaderboard/problem.json`]. All rows use `N=4096` and `K=14336`.

| Workloads, inclusive | M values in card order |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl31 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8 |
| wl32–wl42 | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

**Starting routing and payloads** [ESTIMATE, parameters read from `prior/submission.py`, payloads derived below]. Routes apply after checking contiguity and 16-byte base alignment. Preserve the empty-M no-op of the starter outside the scored card.

| Route | Output M × N × reduction tile K | Operand stages | MMA orientation | Splits | Accumulator slots | M grouping | Epilogue N width | SMEM payload |
|---|---|---:|---|---:|---:|---:|---:|---:|
| Stride/alignment path | 32 × 64 × 64 | 3 | A × Bᵀ | 1 | compiler-managed | 1 | 64 | check compiled |
| M = 1 | 1 × 2 × 2048 | — | vector reduction | 1 | compiler-managed | 1 | 2 | check compiled |
| 2 ≤ M ≤ 16 | 16 × 64 × 256 | 5 | B × Aᵀ | 2 | 1 | 1 | 64 | 204 KiB |
| 16 < M ≤ 32 | 32 × 64 × 256 | 4 | B × Aᵀ | 2 | 1 | 1 | 64 | 200 KiB |
| 32 < M ≤ 64 | 32 × 64 × 256 | 4 | B × Aᵀ | 1 | 1 | 4 | 64 | 196 KiB |
| 64 < M ≤ 128 | 128 × 64 × 128 | 4 | B × Aᵀ | 2 | 1 | 1 | 64 | 224 KiB |
| 128 < M ≤ 256 | 64 × 128 × 128 | 4 | A × Bᵀ | 1 | 1 | 1 | 128 | 208 KiB |
| M > 256 | 128 × 256 × 64 | 4 | A × Bᵀ | 1 | 2 | 4 | 64 | 208 KiB |

- The stride-aware GEMM and vector reduction start at 4 warps. The descriptor GEMM has a 4-warp default epilogue and one warp each for supply and MMA before compiler padding [ESTIMATE, starter source]. Respect the compiled CTA footprint.
- SMEM payload is the FP16 A/B stage total plus the output subtile staging payload in its store dtype. Add barriers, alignment, and compiled padding for the actual total. All listed persistent payloads imply at most one resident CTA per SM [ESTIMATE, 228 KiB divided by each payload]. The 224 KiB case leaves 3 KiB of per-CTA opt-in space for metadata and padding [ESTIMATE]. Check allocation-granularity-rounded Tensor Memory per route. The largest route requests two accumulator slots at 256 columns each, filling the 512-column ceiling [ESTIMATE, starter layout].
- At most 4 MiB of split partials at the starting settings [ESTIMATE, `2 × 128 × 4096 × 4` bytes]. A, B and C together use 419,430,400 bytes at the largest M [ESTIMATE, `2 × (8192 × 14336 + 4096 × 14336 + 8192 × 4096)`]. Add live harness and allocator usage to the total.
- At the local effective cap of 148 SMs [MEASURED, runtime contract], wl0's 128 tiles give 128 workers. For the largest route on wl40, 1,024 tiles use 148 workers, each covering its strided tile sequence [ESTIMATE, starting geometry and cap].
- Profile anchor for wl0 [MEASURED, `.jobs/1795757830/log.txt`]: one kernel group over eight captured calls, block size 256, grid size 128, static SMEM 0 B, dynamic SMEM 213,084 B, zero local load/store sectors, median `tensor_pct` 58.525%, and median `stall_barrier` 8.90 in the profiler's reported units. The gate's utilization floor is 46.82% and its advisory barrier band ends at 11.125 [ESTIMATE, respective multipliers applied to those medians].
- Stored official comparison [MEASURED, `prior/baseline-b200.json`]: public leader SOL 1.0. The prior standalone ran with timings for 38 of 43 workloads and has no verified SOL. Its missing timing activity and any new candidate's absolute ranking require official B200 evaluation. Use local results to assess correctness, resource fit, and directional performance.

**D0.4 schedule and live-set readings** [MEASURED, locked GB300 normal-entry probe on `883be8932b5292f9c66dc8bbf31948350aa0dd2b`, Triton 3.6.0]. All six descriptor configurations completed a launch, and the captured cubins report zero spills. The separate offline SM100a compile reproduced these PTX segment peaks. The issue and wait relations come from the compiled control flow and its barrier phase arithmetic. The first-fill column gives the required ready beats to start MMA and the maximum initial posts before any operand slot must recycle. The actual inter-warp issue timing can vary. Local job 1795758720 supplies the tensor-utilization reading for wl0.

Each numeric live-set cell is both the observed peak and the cap for the route. Count live virtual PTX data words immediately before or after each instruction in the segment of the executing role. Count a 64-bit value as two words and a smaller scalar as one. Include address and phase state and transient TMEM read fragments. Exclude predicate registers, resident TMEM accumulation, and shared payload bytes. Use the compiled launch resource and spill readings for physical register allocation.

| Route sample | First fill, required / available beats | Prologue initialization | Supply | MMA | Drain acquire | Drain read and conversion | Drain exchange and store | Drain tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| wl30 | 1 / 5 | 17 | 27 | 29 | 21 | 28 | 28 | 1 |
| wl28 | 1 / 4 | 19 | 27 | 29 | 23 | 38 | 38 | 1 |
| wl24 | 1 / 4 | 21 | 28 | 29 | 24 | 39 | 39 | 1 |
| wl16 | 1 / 4 | 31 | 25 | 29 | 35 | 98 | 98 | 1 |
| wl0 | 1 / 4 | 22 | 25 | 29 | 26 | 91 | 57 | 1 |
| wl40 | 1 / 4 | 21 | 26 | 31 | 27 | 92 | 58 | 1 |
