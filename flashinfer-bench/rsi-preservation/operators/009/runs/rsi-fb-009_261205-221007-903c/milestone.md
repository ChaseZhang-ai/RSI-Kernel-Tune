# rsi-fb-009 milestone

## 0. Problem statement and target

Compute the FP16 QKV projection GEMM with variable row count and fixed weight dimensions. The Worked Example lists every scored workload and its source dispatch. The objective is rank #1 on the SOL-ExecBench B200 leaderboard. The driver's engineering target is parity with the board's architecture reference in the device window.

target_ms: 0.020025820182257865
target_window: device

- **ARCH_REF** [MEASURED] SOL-ExecBench scoring baseline T_b on B200, archived in `arch_baseline.json` with no job ID. The target is the geometric mean of the group device medians divided by the configured equivalence ratio of 1.0. The archive also lists 0.020025820182257865 ms for its end-to-end field. The target uses only the separately labelled device field.
- **REF_BASELINE** [MEASURED, job 1796479989] Nebius B200 warmstart, with the SM and memory locked at 1500 and 3996 MHz. It records 0.0248 ms device and 0.0606 ms end-to-end over the group. Use 0.0248 ms divided by candidate device time as a library comparison.
- **Timing and contract**. The board reference and DPS `run(A, B, C)` each take A and B and produce C in one call per timed sample. `window.toml` declares no asymmetry or priced preparation. Device timing is the CUPTI per-call kernel span after the harness's L2 flush. The gate uses the geometric mean of the device medians. Keep the board's arithmetic mean of per-workload SOL scores as the ranking signal, using the card's individual T_b and T_SOL. Use `eval/bench.py` and `eval/leaderboard/problem.json`. The golden reference is PyTorch `matmul(A, B.T)` from the card.
- **Hardware specification**. B200, CUDA capability 10.0, SM100a compilation. Per SM there are 64 Ki 32-bit registers, at most 255 registers/thread, 228 KiB shared capacity and at most 227 KiB per CTA. The dense one-CTA Blackwell FP16 tensor atom has M in {64, 128}, N in multiples of 8 up to 256, and K = 16 with FP32 output. Triton dot lowering on the short paths is compiler-selected. [NVIDIA Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/12.9.2/blackwell-tuning-guide/index.html), [NVIDIA PTX matrix shapes](https://docs.nvidia.com/cuda/pdf/ptx_isa_9.2.pdf#page=641)
- **Nominal roofline** [ESTIMATE] The HGX specification gives 36 PFLOP/s sparse FP16 and up to 62 TB/s total for eight B200 GPUs. Dividing by eight and halving sparse throughput yields 2.25 PFLOP/s dense FP16 and up to 7.75 TB/s per GPU, about 290 FLOP/byte. These are nominal hardware ceilings. [NVIDIA HGX B200 datasheet](https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf#page=1)
- **Evidence available**. The oracle is the source for configuration and issue order. Both timing archives lack per-kernel tables and counter signatures for this run. Architecture checks use source-derived expected values and student launch probes or compiler artifacts. Timing comparisons use the archived duration in its stated window.

## 1. Problem contract (Math Spec)

| Tensor | Shape | Type | Layout |
|---|---|---|---|
| A | M × K | FP16 | Row-major, K contiguous on card inputs |
| B | N × K | FP16 | Row-major, K contiguous on card inputs |
| C | M × N | FP16 | Row-major DPS output on card inputs |

For each valid row m and column n, C[m,n] is the FP16 result of the sum over k of A[m,k] times B[n,k]. Write the entire logical destination in place. A and B are read-only. Each logical B row describes one output column. The source additionally supports strided views through actual tensor strides and returns immediately for empty M. Check B orientation with distinct output columns, the final partial M tile with nonzero A rows, and every logical C element with an initially poisoned destination.

## 2. Decision DAG + phase order

| Phase | Goal | Build order |
|---|---|---|
| M0 | Deliver all source dispatch paths with the complete single-launch dataflow | Establish D0.1, then D0.2 and D0.3. Follow with D0.4 for descriptor loads and weight-first ownership. Build D0.5 persistent tile ownership, then mount D0.6 and D0.7 as a companion group, running a synchronized smoke when each risky mechanism is first mounted. Complete D0.8 before M0 Gate. |
| M1 | Tune supply depth and writeback granularity inside the same output-stationary paths | Measure D1.1 and D1.2 branch by branch, then D1.3 and its bounded coupling check. Run D1.4 as the tail locality lever if the card is still short. Finish at M1 Gate. |

D0.6 ⊗ D0.7 share the operand pipeline, output slot release and epilogue staging. The real forms are the build steps. Each sub-step compiles and gets a local probe. Before first green the driver records NEUTRAL build checkpoints. The whole-machine reading belongs to the gate. After M0 the entry signature and resource topology freeze. The stage counts, writeback chunk and locality group width identified as levers below are tunable, measured round by round in M1+.

## 3. Decision details

### D0.1 Destination ownership and precision

- Action: Give each output tile a single owner that completes the full reduction and writes directly to the supplied destination. [VERIFY: correctness]
- Purpose: Implement one timed launch per nonempty call and one rounding at the output boundary.
- Trigger condition: Every nonempty input in the entry contract.
- Cost: Keep the output accumulator live over the complete K range. Keep FP32 products/reduction on the GEMV path and FP16 operands with FP32 accumulation on GEMM paths. Convert the completed output to FP16 at writeback.
- Depends on: —

**Algorithm contract.** Choose output-stationary reduction with FP32 accumulators and FP16 destination. The single launch has no cross-kernel representation, allocation, clearing or hand-off. Reject split K, global partials, host prepacking/folding and operand quantization for this architecture. The source consumes the original FP16 A and B, and each output tile's reduction completes in its owning CTA. The intermediate consumption-path ledger is **none**. No result of an MMA becomes a later MMA operand. Recurrence of the same FP32 accumulator is accumulation, and its final consumer is a store. All input feeds are affine [GATHER: none].

### D0.2 Stride-aware pointer tiling

- Action: Use the source's pointer GEMM tile family for the light matrix regime and for unsupported descriptor layouts. [VERIFY: correctness]
- Purpose: Keep adequate CTA count for very few rows and preserve the stride and alignment contract.
- Trigger condition: Any operand or output fails the source's contiguous/aligned check, or the aligned input falls in the pointer GEMM row of the dispatch table.
- Cost: M-tail predicates on A loads and C stores, with zero fill on A. One FP32 accumulator tile per CTA. Full K and N tiles permit unmasked in-range B loads.
- Depends on: ⇐ D0.1

**Source detail.** `submission.py:32–45,93–98,242–251`. The N tile is grid axis zero and the M tile is axis one. Use actual A, B, C strides. Use A-first `tl.dot` with logical transpose of the B tile and FP32 output. The starting `num_stages` comes from the table and is tunable in D1.1. Compile with each real variant in the table and probe the coordinate ownership and stride route.

### D0.3 Tiny-row weight reuse

- Action: Reduce each small group of B rows over the full K axis and reuse those loaded weights across the input rows in the CTA. [VERIFY: correctness]
- Purpose: Expose independent CTAs for the tiniest M and avoid padded matrix work.
- Trigger condition: The input reaches the aligned GEMV regime in the source table.
- Cost: One FP32 B tile lives across the statically specialized M rows, with only the current FP32 A row, products and reduction temporaries. Each output has a single writer.
- Depends on: ⇐ D0.1

**Source detail.** `submission.py:20–29,248–249`. Check that a grid position produces only its own group of N columns across all M rows. FP32 product/reduction order can differ from PyTorch within the card tolerance. There is no staged K loop.

### D0.4 Descriptor tiling and weight-first dot

- Action: Use descriptor tiles with K contiguous on both inputs and compute the temporary output in weight-row-first ownership. [VERIFY: correctness]
- Purpose: Fill a useful MMA tile for short M without materializing a transpose or introducing a second launch.
- Trigger condition: The input reaches the aligned descriptor raster regime.
- Cost: The FP32 tile is logically TN × TM while the dot accumulates, then viewed in TM × TN orientation for masked destination writes. Descriptor padding supplies zeros for the short A edge. Descriptor transit buffers are compiler-managed.
- Depends on: ⇐ D0.1 ⇐ D0.2

**Source detail.** `submission.py:48–90,101–110,252–256`. The source uses grouped linear tile IDs and a row mask on C. A and B remain K-contiguous physical tiles. The descriptor form uses the weight tile as dot operand A and the transposed activation tile as operand B. Apply the mathematical transpose once on the completed accumulator. Probe the last group and irregular M rows with distinct row and column signals. The source's `num_stages` is a starting value for D1.1.

### D0.5 Persistent tile ownership

- Action: Assign one persistent program per available SM up to the number of output tiles, and give all its partitions the same grid-stride tile sequence.
- Purpose: Amortize setup and reuse CTA-local pipeline resources across output tiles.
- Trigger condition: The input reaches an aligned persistent dispatch regime in the Worked Example.
- Cost: A persistent CTA holds the rings and writeback buffer for its full lifetime. CTA tail imbalance can affect the last wave.
- Depends on: ⇐ D0.1 ⇐ D0.4

[VERIFY: correctness] Verify complete nonoverlapping tile coverage with a tally from actual GPU grid coordinates. Source `submission.py:122–127,137–140,160–163,186–189,229–239`. The source advances a linear tile ID by the number of launched programs and starts with grouped M ordering as in the Worked Example. The grid and persistent stride are the contract. Group width is locality tuning in D1.4. The launch uses Triton Gluon. The default partition owns the store, and separate load and MMA partitions advance the same sequence. The Worked Example gives the partition sizes read at the call site, with the aggregate thread count checked via a launch probe. There is one MMA consumer partition [PHASE: none].

### D0.6 Staged delivery to the persistent dot

- Action: Keep one shared operand ring for A and one for B with stage readiness and retirement tracked separately. [VERIFY: correctness]
- Purpose: Allow future operand transfers to overlap the issued MMA chain.
- Trigger condition: The persistent grid advances tiles owned by D0.5.
- Cost: One pair of FP16 operand tiles and one ready plus one free signal per stage. The source uses a fixed K beat and one Gluon MMA operation per beat. See the resource bill for the source starts.
- Depends on: ⇐ D0.5 ⊗ D0.7

**Cross-role supply handoff** [SYNC: mbarrier-pipeline]. Source `submission.py:130–174,203–225,229–236`. Pair both descriptor loads under the same ready event. At beat j the producer waits for the prior ring cycle's use of that slot, j−S, to retire. Empty slots at startup admit up to S beats of producer lookahead. The source launches the partitions concurrently and imposes zero compulsory producer beats before the consumer starts waiting. The first MMA waits on the ready event for beat zero. Each subsequent MMA waits for the **current** beat j, which the producer can have issued during earlier consumer beats, possibly on the previous output tile when crossing a tile boundary. Retirement after MMA j frees that slot for j+S. Carry the beat sequence across output tiles so wrapping uses the correct phase. S is a starting value read from the launch dispatch and is tuned in D1.2. The supply stage and its Gluon dot consumer both advance once per full K beat.

**Operand shared inventory** [ESTIMATE from source shapes]. The D0.1 exchange ledger has no MMA-to-MMA row. These two buffers stage original inputs and the D0.7 buffer stages final output, so their endorsements are the following producer/consumer paths.

| Buffer | Owner and lifetime | Write access family | Read access family |
|---|---|---|---|
| A stage ring | Load partition fills a slot until MMA retires it | Descriptor TMA bulk, `_load_tiles` | Direct MMA read of shared tile, `_accumulate_tiles` |
| B stage ring | Load partition fills a slot until MMA retires it | Descriptor TMA bulk, `_load_tiles` | Direct MMA read of shared tile with logical transpose, `_accumulate_tiles` |

Use the source's descriptor-derived NVMMASharedLayout with K contiguous. The source chooses the default layout for the operand block and FP16 element type. This contract transcribes the paths from the source because the reference has no measured access signature.

- Advisory sync observability [VERIFY: none]. `stall_barrier` is unavailable in this run. Diagnose the same failure mode with the ring-wrap and successive-output probe at M0. If a later recon collects stalls, use the barrier share to locate misplaced waits.

### D0.7 Overlap persistent accumulation and writeback

- Action: Rotate two FP32 output accumulator slots while the store partition converts and drains the previous tile through one reusable FP16 shared slab. [VERIFY: correctness]
- Purpose: Let the next output tile begin its MMA chain while the previous tile writes back.
- Trigger condition: D0.6 delivers operands to the persistent MMA partition.
- Cost: Two FP32 accumulator tiles local to the CTA, one FP16 output chunk in shared memory, and one completion plus one release signal per slot. The output writeback partition handles only one chunk at a time.
- Depends on: ⇐ D0.5 ⇐ D0.6 ⊗ D0.6

**Issue and wait contract** [SYNC: mbarrier-pipeline] [PHASE: none]. Source `submission.py:152–200,211–225`.

| Segment | Issue and wait target | Live set |
|---|---|---|
| MMA runahead | For output ordinal i, acquire its accumulator slot after the store partition releases i−2, or use the initial free phase. Start the first beat without prior accumulation and carry FP32 through the remaining beats. Publish completion for i after its last MMA. The MMA partition can then start i+1 in the alternate slot while the store partition drains i. | Up to two complete output tiles in device accumulator storage. The MMA partition retains only current stage references, counters, phase and coordinates in its thread working set. |
| Convert and drain | The store partition waits for completion of **its** tile i in the same output ordinal, which the MMA producer issued earlier on its own timeline. Read and convert only the next N chunk. Wait for the previous chunk's async store before overwriting the shared slab. On the first chunk after the first output tile the pending operation is the previous tile's final chunk. Fence the new slab contents before its TMA store and release the accumulator slot after reading its last chunk. Drain the last pending store before CTA exit. | Only one FP32 slice and its transient FP16 conversion per store thread, descriptors, and address and phase scalars. The conversion ends the FP32 slice's thread live range. The shared slab remains live until the store consumes it. |

A full-output store slab never co-resides with the chunk slab. The output slab's write access is a Gluon distributed register-to-shared FP16 store with the source's blocked epilogue layout (`_store_tiles`). The read access is descriptor TMA bulk to global (`_store_tiles`). Use the descriptor's default NVMMASharedLayout for the C chunk. The output partition's blocked layout uses size per thread (1,1), threads per warp (32,1), warps per CTA (4,1) and order (0,1) [source, `submission.py:184`]. This gives P FP32 values per store thread for chunk width P. See the Worked Example for budgets. The one-buffer store wait allows zero outstanding prior stores at reuse [ESTIMATE from the source dependency]. Any different wait depth would change the permitted overlap and slab ownership. There is no separate MMA wait-depth knob for these handoffs.

If resources overflow, shorten duplicated address live ranges, then confirm the conversion releases the FP32 chunk and descriptor/address temporaries are recomputed at use. If this still exceeds the source topology's hardware envelope, capture the failing compile or launch and return the contract to meta. In M1 D1.3 can use a narrower chunk in the same writeback path. D0.6 and D0.7 share the async scheduling and shared allocation budget. **The cross-tile overlap benefit is realized at part 2 of 2**, when the MMA slot handoff and asynchronous writeback both land.

### D0.8 Verify the persistent overlap and live-set budget

- Action: Pair D0.7's issue and wait schedule with a measured live-range record for each persistent launch variant. [VERIFY: correctness]
- Purpose: Show that writeback of one tile overlaps the next tile's MMA chain and that the coexisting thread-register state fits at each point in that schedule.
- Trigger condition: D0.7 has a runnable persistent path. Complete the paired record at the M0 starting settings before M0 Gate.
- Cost: Run a target-device probe on the persistent variants. Report the schedule by partition, tile ordinal and chunk, with each wait's target and the events that bracket useful work between issue and wait. Cover startup, steady state through slot reuse and the drained tail. Derive live ranges from the corresponding uninstrumented lowered code across the loop backedge and report the peak and fragment lifetimes per segment. Record both readings together as [MEASURED, job N] with the specialization and probe verdict.
- Depends on: ⇐ D0.7

[ESTIMATE from the D0.7 source contract] Use the peak non-accumulator live words per thread in the existing compiled seed for the same variant and segment as that segment's candidate cap. Measure the seed and delivery under the same target compiler and starting settings. Count stage references, addresses, phase and control state, and converted FP16 data in the cap. Track the FP32 slice read from accumulator storage separately and include it in the total thread budget from §0. Report each cap and the delivered peak in the probe record. Use static disassembly for the live-range evidence and the probe verdict for acceptance.

| Segment | Schedule and coexisting fragments to record | Non-accumulator cap |
|---|---|---|
| MMA runahead | In steady state, the MMA partition starts tile i+1 in the alternate slot while the store partition drains tile i. Record the initial free phase and the later wait for release of the previous occupant of each slot. The accumulator tiles stay in tensor memory while the MMA thread state holds current stage references, coordinates, counters and phase state. | Measured seed peak for MMA runahead |
| Slice read and conversion | The store partition waits for completion of tile i. One FP32 slice, its transient FP16 conversion, the output descriptor and address and phase state may coexist. The FP32 live range ends at conversion before slab reuse. | Measured seed peak for slice read and conversion |
| Slab handoff and drain | The converted chunk and its store address and control state may coexist with a pending store from the preceding chunk, including across a tile boundary. Record the wait before the slab is overwritten, the last slice read before slot release and the final store drain. The converted fragment dies at the shared write, and the slab remains live until the async store consumes it. | Measured seed peak for slab handoff and drain |

An over-cap or spilling segment follows D0.7's live-range yield order. If it still fails, report the offending overlap and peak to meta before gate closure.

### M0 Gate

- [ ] **Entry prerequisite** [VERIFY: correctness]. Whole-machine target-device smoke already passed. Launch and synchronize the real entry for all card workloads and the stride route. Cover a persistent CTA with live slot reuse, a final partial M tile, and an irregular descriptor row. Require `PROBE PASS` with the compiled geometry recorded. Require a cleared placeholder ledger.
- [ ] **Correctness** [VERIFY: correctness]. D0.1–D0.7 pass the official card checks in §5 for every workload.
- [ ] **Launch conformance, D0.1–D0.5**. [ESTIMATE from `run`, its launchers and the Worked Example] A one-call activity trace and GPU launch probe must report `kernel_count == 1` for each nonempty case, `grid_size` matching the source tile formulas, and `block_size` matching the launch table. If the trace only exposes a span, collect the count in the launch probe. D0.4's local indexed probe must show correct weight-first orientation on the partial tile.
- [ ] **Resource conformance, D0.6–D0.7**. [ESTIMATE from source allocations and hardware limits] Compile the actual dispatch rows. Check the exact logical shared allocation inventory at M0 starting values against the Worked Example and report compiler shared bytes separately, including padding and overhead. Require `smem_static + smem_dynamic <= 227 KiB` per CTA and `regs_per_thread <= 255` with `spill == 0`, using compiler shared metadata and loaded-kernel registers/spills. The same resource shape must complete its synchronized launch.
- [ ] **Mechanism-verification line, D0.2/D0.4/D0.6/D0.7**. [ESTIMATE from the source dataflow and target capabilities] Inspect compiled target code from the actual launch variants for a tensor dot on the GEMM paths and, for the persistent path, descriptor load, async MMA and descriptor store. Print their presence from the compiled artifact in the probe job. On the pinned compiler the persistent TTGIR exposes the descriptor load and store and `ttng.tc_gen5_mma` as distinct operations, so also check their producer/consumer shapes. GPU smoke must additionally verify staged operand consumption and successive output-slot reuse with distinguishing tile values through a ring wrap, including the drained tail. The expected footprint is all three persistent operation families present and complete matching tile output. These compiler/probe readings backstop the mechanism in the absence of `tensor_pct` or a measured reference signature.
- [ ] **Mechanism-verification line, D0.8**. [VERIFY: correctness] Require `PROBE PASS` with the paired [MEASURED, job N] schedule and live-range record for each persistent variant. The schedule must show cross-tile MMA and writeback overlap with the stated wait targets through slot reuse and tail drain. Every segment must respect its fragment lifetimes and non-accumulator cap, with zero spills.

These topology predicates are evaluated once at M0. A miss in ownership, precision, operand paths or waits falsifies the M0 implementation and must be fixed at M0. Cost checks exhausted under the source configuration require meta review of the contract. No measured topology signature is available to claim fidelity or justify a reference-band deferral. The probe establishes the student behavior on the GPU. This gate has no absolute timing threshold.

### D1.1 Tune compiler-managed stage depth

- Action: Measure neighboring `num_stages` settings independently for each pointer or descriptor GEMM dispatch row.
- Purpose: Find enough prefetch distance to cover supply latency while protecting occupancy and avoiding spills.
- Trigger condition: M0 is green and a tiled nonpersistent branch still contributes to the target gap. [ESTIMATE] Candidates are the source setting and compiled neighbors within 2–5, starting one step below and one step above the source value.
- Cost: More stages increase live operands and may increase compiler shared allocation. Keep tile, warps, operand order and masks fixed. Print the compiled settings, tensor lowering and scratch usage in the GPU job. Accept only correct candidates that retain the mechanism and improve cold-L2 device time beyond noise.
- Depends on: ⇐ D0.2 ⇐ D0.4

[EXPR: A=num_stages | B=tl.range(num_stages=...) | C=->]. A prints the compiled launch setting. A B probe is relevant if launch staging fails to alter the loop; use the alternate Triton loop surface with the same tile and check the emitted loop and GPU result. A mere launch-argument change is insufficient when compiler allocation and loop footprint are identical.

### D1.2 Tune the explicit supply ring

- Action: Sweep the source's operand ring depth while keeping one producer and consumer beat at the fixed K chunk.
- Purpose: Trade load lookahead against shared allocation and tail completion.
- Trigger condition: The persistent paths contribute to the remaining gap. [ESTIMATE] Try S in {3, 4, 5, 6} per source row, nearest to the source first, skipping depths that exceed the per-CTA resource cap with the current writeback chunk. Include the source measurement in each comparison.
- Cost: Each added stage costs `2 × (TM + TN) × TK` bytes plus the signal pair. A change touches both ready and empty phase calculations. Require matching stage writes, MMA reads and retirements on a wrap probe before keeping an improvement.
- Depends on: ⇐ D0.5 ⇐ D0.6 ⇐ D0.7

[EXPR: A=STAGES: gl.constexpr | B=gl.allocate_shared_memory | C=->]. The job reports the compiled leading ring extent on both operand buffers and the probe validates the phase wrap. If the declared constexpr and compiled extent disagree, inspect or probe the shape-specialized Gluon allocation at both endpoints. Review compiler shared bytes and cold-L2 medians together.

### D1.3 Tune writeback granularity

- Action: Measure the source's writeback chunk widths within the same single-slab store path.
- Purpose: Reduce per-chunk conversion and synchronization overhead or recover capacity for operand prefetch.
- Trigger condition: A persistent regime still contributes to the gap after D1.2, or D1.2 excluded a deeper stage candidate on the shared-memory budget. [ESTIMATE] Screen P in {32, 64, 128} where it divides TN and the resulting allocation fits. Try the next narrower width first if allocation or spills limited D1.2, otherwise try the next wider width first.
- Cost: A wider chunk holds more FP32 values and uses more shared memory, with fewer store waits and fences. Keep FP16 staging, both slot releases, a single shared slab and descriptor TMA store. If a width frees enough space for the nearest depth excluded by D1.2, measure that newly legal pair once against the best independent settings. Use the paired result only if it improves the same device comparison.
- Depends on: ⇐ D0.7 ⇐ D1.2

[EXPR: A=GluonDescriptor.from_tensor(tensor, block_shape, layout) | B=GluonDescriptor(base, shape, strides, block_shape, layout) | C=->]. Print the compiled descriptor chunk and store-loop extent. If descriptor shape support differs on the runtime, probe direct Gluon descriptor construction for that same chunk and layout. Require successful partial-row store, all chunks present, and successful slot reuse on the chosen pair.

### D1.4 Tune grouped raster width

- Action: Measure the existing M-group raster with a few alternative group widths at fixed tiles and grid.
- Purpose: Improve within-call weight reuse and reduce scheduling tail waste.
- Trigger condition: The card remains short after pipeline and writeback tuning and the regime has multiple M tiles. [ESTIMATE] Compare group width 4 from the source to 1, 2 and 8, pruning widths that produce an identical tile permutation at that M.
- Cost: A group can change which activation and weight tiles co-reside while retaining tile coverage. Record the transformed tile sequence and verify complete coverage of the last partial group. Compare cold-L2 device medians and the full card score.
- Depends on: ⇐ D0.4 ⇐ D0.5 ⇐ D1.3

[EXPR: A=GROUP: tl.constexpr / GROUP: gl.constexpr | B=group width specialized per Triton JIT variant | C=->]. Print the specialization and the observed tile order for the chosen variant.

### M1 Gate

- [ ] **Correctness** [VERIFY: correctness]. The official full group still passes. Every scored workload has a device reading.
- [ ] **Performance**. Device geomean ≤ 0.020025820182257865 ms [MEASURED, ARCH_REF `arch_baseline.json`, job unavailable], as specified in §0. Use the full-group same-window comparison for each retained change and log the per-workload SOL scores separately.
- [ ] **Mechanism-verification line, D1.1–D1.4**. [ESTIMATE from the launch, ring and chunk geometry] For each changed path, the target GPU job reports the compiled stage setting, actual Gluon ring extent or descriptor chunk extent for the selected lever. The new footprint must match the selected value, and a ring or chunk change must pass the wrap/tail probe with zero spills. For a raster-width change, the observed order on a multi-M-tile case must differ and cover each tile exactly once. If no setting is retained, record the source footprint and the measured candidate rulings. A fast reading with missing mechanism evidence requires reattribution before closure.
- [ ] **Final ruling**. Close every outstanding line. If the graph was exhausted short of target, hand meta the device geomean, per-workload spans and score deltas, compiler resource readings, winning and losing knobs, and the estimated gap by dispatch family. If a fully swept lever missed the gate and the source setting itself lost, request the policy's joint coupling verdict before drawing a topology conclusion. For stage depth, inspect whether the producer's real chunk and the lowered consumer chunk still correspond before asking meta to test a coupled granularity change. A supported topology change requires an M0 amendment.

**Four-state rulings for both gates**. Record PASS in one line with [MEASURED, job] and the reading. DEFERRED requires measured same-envelope reachability, measured local nonresponse with explanation, and a named receiving milestone and lever. The receiving gate's lever must move the metric or falsify the attribution on that hop. Correctness, structural completion and a metric controlled by the current milestone are resolved locally. INFEASIBLE requires the metric-by-metric reachability case in §6. Runtime N/A removes a structurally inapplicable reading when that inapplicability only surfaces in the job. The last gate resolves or returns every deferred line for meta's final ruling.

## 4. Known dead ends

| Decision / bundle | Symptom | Trigger iteration | Retry precondition |
|---|---|---|---|
| — | No current student trajectory findings at v1 | — | — |

The archived campaign supplies smoke priorities only. [MEASURED, official submission 107858] The latest completed archive reports runtime errors on wl0 and wl19. [MEASURED, official submission 107791] The highest-scoring incomplete archive reports a runtime error on wl10. Reproduce the actual pointer, raster and persistent launches with synchronization at those shapes before performance testing. `prior/EVIDENCE.md` and `prior/B200_CAMPAIGN.json` preserve the reports. Their scores are outside the gate ladder.

## 5. Global correctness / performance gate

- **Correctness** [Specification, `eval/leaderboard.py`]. Per SOL workload use ten fresh-input rounds. The card uses `max_atol = 0.01`, `max_rtol = 0.01` and required matched fraction 0.99 unless the card overrides them. A matching element satisfies `|C − ref| <= max_atol + max_rtol × |ref|`. Apply the harness's finite-value rules and full-workload verdict. Probe strided views and tail writes separately.
- **Device health**. Use identical workload scope, timer basis and cold-L2 protocol. Reject correctness regressions and treat missing workload timings as an incomplete full gate. Aim to improve the actual aggregate board score alongside the device-geomean watermark.
- **Diagnosis order**. Confirm target compilation and synchronized launch, then output coverage and reference correctness. Check observed launch geometry and resource allocation before cold-L2 performance attribution.

| Symptom | Check first |
|---|---|
| First or last M tile differs | D0.2 mask and stride arithmetic, D0.4 descriptor padding and output orientation, then D0.7 descriptor store tail |
| Persistent launch hangs after initial progress | D0.6 actual current-beat ready phase and prior-cycle freed phase, then D0.7 pending store and output-slot release. Check that useful producer or epilogue work lies between issue and wait. If a follow-up profile has high barrier stalls, start with these wait targets. |
| Tensor lowering absent or throughput drops after staging change | Confirm compiled operand type and tensor operation first. Then inspect stage consumption, register spills and resident CTA budget. |
| Shared traffic excess in a follow-up profile | High conflicts point to the legal descriptor/layout pairing. High wavefront volume with clean conflicts points to scalarized or repeated staging, or a repeated writeback chunk. |
| Persistent end cases slow despite correct lowering | Check D0.7 writeback chunk count and live sets, then D1.4 coverage and ordering. Use per-workload score deltas to prioritize the branches. |

## 6. Rules

- Work from the licensed source available to the run, the card, the oracle, the checked-in warmstart and the SM100 Triton KB. Reading oracle and prior source is allowed. `prior/kernel.py` matches the checked-in seed and the oracle byte-for-byte. `prior/SOURCES.json` marks its license unknown and grants no new copying permission. Reuse the existing workspace seed and adapt its mechanisms. Any additional copied local code needs a license permitting reuse and preserved attribution. Public external material is readable. Online implementation code must stay out of the milestone, KB and probes. Use original descriptions and GPU certification for any new KB entry. Keep kernel bodies out of the milestone. The harness disallows vendor-library or Torch compute as the submitted implementation and rejects work moved outside the timed call.
- Choose delivery granularity freely within the DAG. Inside a companion group, announce a split delivery in the first sentence of change as `part k of n`, with n ≤ 4 per policy. A group can also land together. Record shared knobs and budgets and join bundled decision IDs with `+`. A bundle has one verdict and any REVERT or dead-end entry applies to that composite. Retry smaller pieces first unless a changed precondition justifies the same bundle.
- Build commits are NEUTRAL until correctness is green. Run compile and local GPU probes and mount each launch-risk mechanism with its own smoke. If the same bundle FAILs whole-machine twice in a row, unbundle and temporarily use the conservative copy or compiler-default resource form to isolate the failure. Mark a temporary form `[PLACEHOLDER: D<x>.<y> → <real form>]` and restore it one mechanism at a time with `[RESTORED: D<x>.<y>]`. A launch-only stub may fill wiring with fake data and omit writeback. Clear all placeholders before the M0 Gate.
- Submit each finish row on its own as `M<k>-gate`. After green, use the driver's same-tree KEEP reuse for notes-only or `[CLOSES: M<k>-gate]` delivery. Measure each changed delivery once outside NEUTRAL build or same-tree reuse. Revert clear regressions outside a declared companion group and leave changes inside the roughly ±1% template noise band alone. Mark measured values with job/source and estimates with their derivation. Source configuration and hardware specification numbers retain their own provenance.
- For INFEASIBLE, compare the best candidate with the reference metric by metric and provide a reachability counter-proof. Meta's `cause_class: INFEASIBLE` is the driver's stop channel and requires `reachability: BLOCKED` and `floor_opt > target × 1.20` per policy. Archived DUT scores are diagnostic context. Hand an exhausted graph to meta for diagnosis.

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

**Card shapes** [Specification, `eval/leaderboard/problem.json`]. N = 5120, K = 2048. The workload keys in order are below.

| Workload | M | Workload | M | Workload | M |
|---|---:|---|---:|---|---:|
| wl0 | 6 | wl9 | 64 | wl18 | 492 |
| wl1 | 1 | wl10 | 63 | wl19 | 14915 |
| wl2 | 34 | wl11 | 2 | wl20 | 32 |
| wl3 | 17 | wl12 | 93 | wl21 | 12853 |
| wl4 | 952 | wl13 | 4 | wl22 | 11006 |
| wl5 | 16 | wl14 | 289 | wl23 | 8828 |
| wl6 | 172 | wl15 | 5 | wl24 | 128 |
| wl7 | 16294 | wl16 | 25 | | |
| wl8 | 12251 | wl17 | 8 | | |

**M0 source configurations** [Source read, `submission.py:93–110,229–263`]. Tile dimensions are logical M,N,K. The M=0 early return and the generic stride/alignment branch precede all aligned branches. The generic branch fires if any of A, B or C is noncontiguous or its address is not 16-byte aligned. Stage and chunk values are source starts for M1.

| Guard in dispatch order | Workloads | Decision / implementation | Tile or N group | Stage start | Warp launch / partition | C chunk P |
|---|---|---|---|---:|---|---:|
| M = 0 | — | D0.1 empty | — | — | — | — |
| Unsupported layout or alignment | Auxiliary | D0.2 pointer | 32 × 128 × 64 | 3 | 4 | — |
| M ≤ 2 | wl1, wl11 | D0.3 GEMV | 4 output columns × full K | — | 8 for M=1, 4 for M=2 | — |
| M ≤ 8 | wl0, wl13, wl15, wl17 | D0.2 pointer | 16 × 16 × 128 | 4 | 2 | — |
| M ≤ 16 | wl5 | D0.4 descriptor | 16 × 32 × 256 | 3 | 2 | — |
| M ≤ 32 | wl3, wl16, wl20 | D0.4 descriptor | 32 × 32 × 256 | 3 | 4 | — |
| M ≤ 64 | wl2, wl9, wl10 | D0.4 descriptor | 64 × 64 × 128 | 4 | 4 | — |
| M ≤ 128 | wl12, wl24 | D0.4 descriptor | 128 × 64 × 128 | 4 | 4 | — |
| M ≤ 192 | wl6 | D0.4 descriptor | 64 × 64 × 128 | 3 | 4 | — |
| M ≤ 384 or 768 < M ≤ 1024 | wl4, wl14 | D0.5–D0.7 persistent | 128 × 128 × 64 | 5 | 4 store + 1 load + 1 MMA | 64 |
| Remaining M ≤ 768 | wl18 | D0.5–D0.7 persistent | 128 × 256 × 64 | 4 | 4 store + 1 load + 1 MMA | 128 |
| M > 1024 | wl7, wl8, wl19, wl21, wl22, wl23 | D0.5–D0.7 persistent | 128 × 256 × 64 | 4 | 4 store + 1 load + 1 MMA | 32 |

**Launch predicates** [ESTIMATE from call sites]. With MT = ceil(M/TM) and NT = N/TN, expect `grid_size` equal to (NT, MT) for pointer, (N/4) for GEMV, (MT × NT) for descriptor and (min(runtime SM count, MT × NT)) for persistent. The raster starting group is 4 M tiles. Within each group the M tile varies fastest, with the last group shortened to the remaining row tiles, then N advances. Each warp is 32 lanes. Expect the nonpersistent block to contain the listed warps times 32 threads. The persistent call passes `num_warps=4` for the default partition and requests two extra one-warp partitions and 24 registers per worker in the source. The logical roles occupy six warps. The installed Triton 3.5 SM100 compiler pads the launch to eight warps (256 threads) in each of the three archived source compilations, so check 256 in launch metadata and the actual launch probe. Treat the worker register request as a source setting and leave physical registers to the compiler.

**Persistent resource bill** [ESTIMATE from `submission.py:177–225`]. One full K beat is 64 elements, or four K=16 atoms per Gluon MMA at the stated native M,N shape. There are 32 K beats per output tile. Two FP32 accumulator slots have logical size `2 × 128 × TN × 4` bytes. The A and B buffers have `S × 128 × 64 × 2` and `S × TN × 64 × 2` bytes. The C slab has `128 × P × 2` bytes and the barrier payload has `(2S + 4) × 8` bytes. The source uses one-stride accumulator slots where supported, with the older unpacked API spelling as its compatibility branch. Keep two separate live slots, whatever the runtime API spelling.

| TN / S / P | A bytes | B bytes | C bytes | Signal bytes | Total logical shared bytes | Logical FP32 accumulator bytes |
|---|---:|---:|---:|---:|---:|---:|
| 128 / 5 / 64 | 81920 | 81920 | 16384 | 112 | 180336 | 131072 |
| 256 / 4 / 128 | 65536 | 131072 | 32768 | 96 | 229472 | 262144 |
| 256 / 4 / 32 | 65536 | 131072 | 8192 | 96 | 204896 | 262144 |

[ESTIMATE] At 128 store threads the logical FP32 slice inventory is P words per thread. As a first-order spill bound, the remaining live thread state during slice read fits in `255 − P` words per thread, including transient converted output, scalars and address state. During fill/compute, the two output tiles stay in accelerator accumulator storage, leaving the thread registers for stage references and coordinate/phase control. During writeback, release each slice on conversion and retain only the converted values needed to fill the shared slab. The compiled metadata and no-spill probe adjudicate allocator overhead.

The local source compiler cache, `operator-009/b200-round-1/triton35-cache`, contains the byte-identical seed compiled for SM100. Its three persistent `_persistent_tcgen.json` files report shared allocations of 180356, 229476 and 204900 bytes in table order. These are offline compiler observations, separate from ARCH_REF measurements. The accompanying TTGIR shows 128-byte default swizzles on the K-contiguous inputs, 128 bytes for P = 64 or 128 on C, and 64 bytes for P = 32 on C. Keep the descriptor-derived layout for each selected chunk.

**Compulsory traffic and residency** [ESTIMATE]. Unique FP16 traffic is `2 × (MK + NK + MN)` bytes and work is `2MNK` FLOPs. B is about 20 MiB, below the Blackwell tuning guide's 126 MB reported L2 capacity for GB200 GPU. Short-row intensity is roughly 1–154 FLOP/byte across the card's nonpersistent paths, so they are intrinsically bandwidth-sensitive but their dominant B footprint fits. The wl14 persistent case is about 241 FLOP/byte with the same B footprint. Larger persistent cases span about 368–1342 FLOP/byte, above the nominal ridge. The largest combined A+B+C footprint is about 255 MB, including roughly 167 MB of write-once C. The analytical ruling is that grouped raster is a tail locality lever. The higher-intensity cases are intrinsically compute-sensitive and the lower-intensity cases have a cache-sized dominant weight footprint. A fit permits reuse within a timed call, after the cold-L2 start. No reference hit-rate signature is available.
