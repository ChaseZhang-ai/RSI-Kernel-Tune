# rsi-fb-006 milestone

## 0. Problem statement and target

- **Operator** — Destination-passing FP16 GEMM, \(C = AB^T\), for the frozen FlashInfer-track card `eval/leaderboard/problem.json`. The official workload table is in Worked Example.
- **Reference** — `loop.toml` names the SOL-ExecBench scoring baseline \(T_b\). `arch_baseline.json` records [MEASURED] 0.026853391085167714 ms on B200 using the device-window geometric mean of the full card. `eval/bench.py` and `eval/ncu_run.py` are the harness entry points. The card's eager `torch.matmul(A, B.T)` supplies the correctness reference.
- **Target** — The existing run setting in `task.toml` and `student/governor_ledger.jsonl` is equivalent to [ESTIMATE] a 3.1961× speedup over the archived reference, computed by dividing the reference by the configured threshold. The judge is the device-time geometric mean over the complete card, subject to full correctness. Official B200 SOL remains the scoring objective.

target_ms: 0.0084020424

target_window: device

- **Hardware** — Grade on B200 SM100/SM100a and use the locked GB300 SM103 development runner for local evidence. Use [ESTIMATE] B200 peaks of 2.5 PFLOP/s dense FP16 and 8 TB/s HBM from the repository's `roofline/peaks.toml`. The B200 hardware limits in `prior/HARDWARE.md` are 48 KiB default shared memory per CTA, 227 KiB per CTA with opt-in, and 228 KiB per SM. Register and occupancy ceilings are 65,536 32-bit registers per SM, 255 per thread, 64 resident warps, 2,048 resident threads, 32 resident CTAs, and 1,024 threads per CTA. The portable cluster ceiling is 8 CTAs. SM100 TMEM is capped at 512 columns (256 KiB) per SM. The configured HBM budget is 180,000,000,000 bytes including harness, native and PyTorch allocations, with runtime headroom. Use the tightest occupancy limit after allocation rounding and account for all concurrently resident CTAs. Use `FK_TARGET_SMS` clamped to the real queried SM count when set (148 locally under the B200 profile), and the queried count when unset. Derive device architecture at runtime.

## 1. Problem contract (Math Spec)

- `run(A, B, C)` writes into the provided destination. Inputs are FP16 \(A[M,K]\) and \(B[N,K]\). Output is FP16 \(C[M,N]\). The card supplies row-major tensors with the reduction axis contiguous in both inputs. The seed also supports strided or insufficiently aligned tensors through its guarded route.
- For each valid row \(i\) and column \(j\), \(C_{ij} = \sum_{k=0}^{K-1} A_{ik} B_{jk}\), stored as FP16. \(B\) is supplied in \([N,K]\) order. Preserve input values and honor the destination layout.

## 2. Decision DAG + phase order

- **M0 → D0.1 → D0.2 → M0-gate** — Carry the checked-in seed through its first architecture and correctness gate. D0.1 delivers the assembled seed. D0.2 certifies its overlap and live-set contract on the delivered tree. The gate is a separate row.
- **Evidence** — The run's archived B200 scoring baseline has latency and an empty NCU digest. The separate local seed preflight [MEASURED, job 1795757800] provides a launch and tensor-activity signature for the split-K sentinel in Worked Example. For other routes use actual launch and compiled-resource evidence. `loop.toml` disables automatic NCU collection. The route-scoped card profiler can collect the sentinel manually.
- **Architecture source** — The checked-in `kernel.py` already matches `prior/submission.py` by SHA-256, as recorded in `prior/SOURCES.json`. Keep working from the checked-in seed. The prior manifest records an unknown license, so use the prior copy for comparison and avoid copying or vendoring it.

## 3. Decision details

### D0.1 Use the existing seed as the runnable foundation

- **Action** — Land the checked-in Triton/Gluon seed through the card's destination-passing entry point, preserving its regime dispatch and applying the B200 worker cap to persistent launches.
- **Purpose** — Establish a correctness-qualified starting point with the actual seed data flow, launch topology and resource use available for later attribution.
- **Trigger condition** — Start of M0, before the lineage has a whole-card correctness PASS.
- **Cost** — Short-row regimes spend parallelism on columns and, for batched dot, on within-CTA reduction. The warp-specialized regime reserves shared memory for input staging and writeback, and TMEM for live accumulators. The resource bill and initial dispatch values are in Worked Example.
- **Depends on** — None.
- **Verification** — [VERIFY: correctness] Full-card destination-passing equivalence. Launch, resource and mechanism evidence accompanies the gate.

**Algorithm contract** — Dispatch to the seed's FP32 vector reductions for the shortest rows, CTA-local split-K dot and FP32 merge for the next regimes, and TMA-fed warp-specialized GEMM for larger row counts. Preserve the stride-aware dot route for the seed's layout/alignment guard. Each nonempty call has one device kernel and no inter-kernel workspace. The final conversion to FP16 is at writeback. Each result tile owns its complete reduction, and the warp-specialized path keeps its FP32 accumulator stationary in TMEM while the input operands stream. The intermediate consumption-path ledger is **none**. The dot accumulator feeds accumulation or the output epilogue, with no intermediate reused as a later MMA operand.

**Hardware contract** — [ESTIMATE] Source-derived from the checked-in seed. Preserve the CTA tiles, local split orientation, warp roles and dispatch families listed in Worked Example. [GATHER: none] The input addresses are affine in the work coordinates. [PHASE: none] The warp-specialized path has one MMA consumer role.

- [SYNC: mbarrier-pipeline] The TMA producer, MMA consumer and epilogue coordinate through stage-local readiness and retirement. For a reduction slice, the producer can fill a free input slot while earlier MMA work is in flight. The consumer waits for that slice's staged A and B, and reuse waits for retirement of the prior use of the slot. The epilogue waits for the completed accumulator of its output tile while the mainloop may use another available TMEM slot. MMA waits on epilogue release when it reuses an accumulator slot. Initial empty slots allow the producer to fill ahead up to the configured ring depth.
- **Buffer inventory and lifetimes** — The TMA input rings are both global-to-shared TMA writes and shared-descriptor MMA reads. The epilogue staging tile is a register-to-shared FP16 write followed by a shared-to-global TMA read. These three buffers serve input or output boundaries. The input and accumulator barriers are synchronization state. The compiler owns scratch and instruction selection for the plain Triton routes.
- **Working set** — The input rings and epilogue tile can be live concurrently. Keep FP32 accumulation in TMEM on the TMA route, with only the current epilogue slice read into registers for conversion and staging. Retire that slice's high-precision register values at conversion. Use the source's layout family and stage-depth starting points. Compiled shared memory, register usage and TMEM rounding determine residency. If compiler allocation exceeds the envelope or spills emerge, check for retained conversion temporaries and excessive overlapping live ranges, then send the failed resource predicate to meta if the seed topology cannot fit.
- **Grid** — Preserve the seed's per-tile and persistent CTA schedules, including the starting grouping for the largest regime. Persistent workers are bounded by both output tiles and the effective target SM count. Evidence of excess workers, a missing/duplicate tile or extra device launch falsifies conformance.

### D0.2 Certify the M0 issue order and segmented live-set budget

- **Action** — Pair the warp-specialized route's executed issue and wait order with the live fragments and non-accumulator cap of each segment on the delivered D0.1 tree.
- **Purpose** — Catch a wait-target shift that drains the overlap window or a longer live range that adds spills while preserving correct outputs.
- **Trigger condition** — After D0.1 is delivered and before M0 closes, certify each warp-specialized variant at the matched sentinel in Worked Example.
- **Cost** — Collect a route-scoped GPU profile and analyze the launched binary's live ranges. The input ring holds the producer's lead, and every additional in-flight output tile occupies a TMEM slot. The epilogue cap includes the current readout's FP32 values and their packed FP16 successors.
- **Depends on** — ⇐ D0.1.
- **Verification** — [VERIFY: ncu-direct] Use per-PC execution evidence and the corresponding compiled control flow to verify the order and wait targets. Keep the SASS and live-range transcript as probe evidence. Require the route-matched tensor activity floor and zero local spill sectors in the overlap mechanism line.

Let \(s\) index input reduction slices continuously across a CTA's output tiles, \(w\) index that CTA's output tiles, and \(p\) index slices of an output tile in the epilogue. \(S\) and \(Q\) are the input-ring depth and accumulator-slot count from Worked Example. The executed instruction order is [MEASURED, local GB300 profile 20261127T055335Z]. The wait targets are aligned across successive iterations using the slot and phase in the delivered source and compiled control flow.

| Segment | Issue order, wait target and overlap | Live fragments and cap |
|---|---|---|
| Input supply | For slice \(s\), acquire the initially free slot or wait for MMA retirement of slice \(s-S\) from the previous use of that slot. Arm readiness and issue the A and B transfers for \(s\). This can run under earlier slices' MMA. The prologue must issue one A/B beat for the first consumer wait, and the initially free ring permits up to \(S\) beats of lead before a retirement is required. | Current coordinates, A/B transfer descriptors, ring index, phase and barrier state. Each issued A/B pair resides in shared memory. Use the supply cap. |
| MMA issue and retirement | At the start of output tile \(w\), acquire a free TMEM slot or wait for the epilogue release of tile \(w-Q\) from the previous use of that slot. Each MMA beat waits for both transfers of slice \(s\), issued by the producer for that same beat. Issue MMA, then publish retirement of that input slot on completion. Publish accumulator readiness after the last MMA for \(w\). The producer can fill later slices during this chain. | Current A/B shared descriptors, accumulator address, slice and tile counters, and barrier state. Operands reside in shared memory and the reduction accumulator resides in TMEM. Use the MMA cap. |
| Epilogue readout and store | Wait for the final MMA of tile \(w\), issued by the consumer for the same output tile. Read the current slice and convert it to FP16. The staging-buffer wait protects the outstanding store of slice \(p-1\) of \(w\), or the last slice of the previous output tile when \(p\) is the first slice. The first store starts with a free buffer. The compiled sliced route starts the next TMEM readout before issuing the preceding slice's store. Reuse staging after the preceding store completes. When another TMEM slot is available, readout, packing and store can run under the next output tile's MMA. | Current slice's FP32 readout and packed FP16 values during conversion, staging and destination addresses, and store/barrier state. The previous slice can occupy shared staging while the current slice uses registers. End each FP32 live range at its final pack use. Use the epilogue cap. |
| Accumulator release and drain | With an unsliced epilogue, release tile \(w\)'s TMEM slot after staging and before issuing its store. With a sliced epilogue, release after issuing the final slice's store. The terminal wait drains the last issued store before CTA exit. | Remaining staging and store state and release address. Retire the last FP32 readout by the end of conversion. Use the epilogue cap. |

- **Spill response** — Shorten the FP32 readout lifetime at packing, then retire packed and address temporaries at their last use. If the cap or zero-spill check still fails, return the segment and wait-target evidence to meta. [ESTIMATE] Any change to overlap or residency is a candidate for a priced reopen.
- **Reference evidence gap** — The B200 scoring archive has no instruction trace, wait-target alignment, segmented live-range data, tensor activity or spill readings. The local sentinels certify which compiled paths executed and their static ordering. The same-slot relations describe the overlap the handoffs permit. Cross-role timing and portability of the numeric caps to B200 remain open.

### M0 Gate

- [ ] **Whole-machine smoke certificate** — Before submitting `M0-gate`, use the runner on the delivered tree to lower and launch all seeded routes at real card shapes. Include the seed's stride/alignment guard with a strided view of a real card shape. Synchronize to certify completion, and record the passing job as `PROBE PASS max_diff=n/a`.
- [ ] **Whole-workload correctness** [VERIFY: correctness] — Submit `M0-gate` separately with full-card scope. Require a PASS on every workload under §5, including all dispatched row regimes and tails.
- [ ] **Architecture conformance** [VERIFY: ncu-direct] — The launch or compiled-metadata probe confirms one device kernel per nonempty call, the route-specific grid and worker cap, and the B200-bounded launch resources. Check static plus dynamic shared memory including alignment and padding, allocated registers and effective residency, and the TMA route's simultaneous TMEM allocation. Cross-check export for SM100. A route change, unintended workspace or resource excess fails the contract.
- [ ] **Mechanism-verification line** [VERIFY: ncu-direct] — On the split-K sentinel in Worked Example, check the seed's CTA-local dot route through its measured grid and block footprint and require [ESTIMATE] positive `tensor_pct` as a tensor-pipe sanity floor. The measured seed band is in Worked Example. Zero activity or a route/geometry mismatch falsifies the mechanism even if the timing improves. On the warp-specialized route, check the compiled paired ready/free handoffs and the TMA-fed MMA and TMEM writeback in the launch probe. If the sentinel's profiler is unavailable at runtime, use a GPU probe that passes only when the launched compiled variant has the expected CTA geometry, device-kernel count and tensor-dot lowering. Keep compiler artifacts as evidence for the probe.
- [ ] **Overlap mechanism-verification line** [VERIFY: ncu-direct] — For D0.2, record the GPU probe verdict for the executed issue order, aligned wait targets and segment caps. On each matched local sentinel require zero `spill_ld_sectors` and `spill_st_sectors` and the [ESTIMATE] `tensor_pct` floor in Worked Example. A wrong slot generation, a retained fragment beyond its cap, or a floor miss falsifies the contract. The floor catches a material loss of tensor activity and allows ordinary local profiling variation.
- **Sync attribution** [VERIFY: ncu-direct] — Collect `stall_barrier` on the warp-specialized route when the direct profiler is available and compare only with a matched seed profile on the same workload. Use [ESTIMATE] 1.25× a measured matched seed value as the advisory comparison band. The archived scoring baseline has no stall digest and the historical split-K stall reading does not cover the TMA handoff. Investigate a high reading at the producer/consumer wait and release targets using the probe's handoff evidence.
- **Rulings** — **PASS** records one line with the measured job and value or probe result. A correctness PASS with a mechanism miss remains open while the mechanism is checked. **DEFERRED** requires all of measured reference reachability in the same resource envelope, measured local nonresponse with a mechanism explanation, and a named later gate whose mechanism is a falsification test. M0 is the last declared phase, so it must resolve every applicable line. Correctness and structural completion are binary. **INFEASIBLE** requires the §6 counter-proof. **N/A** removes a structurally inapplicable metric discovered at runtime.

## 4. Known dead ends

- The initial run exhausted before a student evaluation because the milestone was missing. The decision ledger has no measured implementation failures.

## 5. Global correctness / performance gate

- **Correctness** — Use the unchanged SOL-ExecBench judge in `eval/leaderboard.py`. Its configured per-element bound is \(|x-y| \le 0.01 + 0.01|y|\), with matched fraction at least 0.99 for each checked output and round. Apply the harness's shape, dtype and sanity checks, including finite values and rejection of an all-zero output against a nonzero reference.
- **Timing** — Use the unchanged card timings and the device-window CUPTI kernel span. The configured target in §0 applies to the full-card geometric mean. M0 accepts correctness, architecture and mechanism evidence, with device time recorded for the driver.
- **Health** — Check route selection, tensor-pipe activity and compiled resources before attributing a timing change. Check local-memory spill traffic and the input-stage and accumulator-slot lifetimes when diagnosing regressions. Compare GB300 runs under the same locked runner and treat them as directional. `prior/baseline-b200.json` archives [MEASURED] a public leader SOL of 1.0. Its seed results have incomplete timing coverage. The seed's official speed and SOL comparison require full-workload, correctness-qualified B200 evaluation.

## 6. Rules

- Deliver any dependency-respecting slice or the full decision. In build-phase substeps, compile and probe the local contract and record NEUTRAL. Submit the gate on its own row after the smoke certificate. After the first correctness PASS, record one measured reading per changed tree and reuse the existing reading for evidence-only rows.
- Measure independently landed changes against the previous kept tree and revert clear regressions beyond noise. For a bundle, join decision IDs with `+` and document shared resource budgets and knobs. Attribute a bundled result to the whole bundle. Unbundle a failed bundle before retrying its members, or show what changed before retrying the same combination.
- For each newly mounted high-risk mechanism, run one smoke before introducing another. If the same multi-decision bundle fails whole-machine twice, unbundle it before retrying. For any triggered conservative form, record `[PLACEHOLDER: <id> → <real form>]` on entry and `[RESTORED: <id>]` on restoration. Clear the placeholder ledger before the closing gate. Use a declared step package for any restoration with coupled gain.
- Freeze the signature and the M0 topology at closure. Tune starting levers only through subsequent declared decisions. Attach [MEASURED] results to their job or archived reference and give the basis for [ESTIMATE] values.
- Read the checked-in seed, the licensed local materials where available, the card/harness and the Triton hardware KB. Keep oracle and sealed or reference source paths from `loop.toml` off limits. Read public material only to understand mechanisms. Reject copied online or unlicensed code in the milestone, KB or probes, as well as any kernel implementation body in the milestone. Keep hardware-interface recipes in the KB and require a GPU certificate for new KB examples.
- **INFEASIBLE** — Compare the failing metric against the reference metric by metric. A same-envelope reference success is evidence of reachability. The driver can stop for infeasibility only through a meta diagnosis of `cause_class: INFEASIBLE`, with BLOCKED reachability and [ESTIMATE] a justified `floor_opt > target × 1.20` under the prescribed policy.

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

**Card** — The frozen card fixes \(N=2048\), \(K=4096\), and FP16 inputs and output. The 29 workloads in official card order are:

| Workload | M | Workload | M | Workload | M |
|---|---:|---|---:|---|---:|
| wl0 | 6 | wl10 | 952 | wl20 | 25 |
| wl1 | 1 | wl11 | 172 | wl21 | 8 |
| wl2 | 34 | wl12 | 16294 | wl22 | 492 |
| wl3 | 969 | wl13 | 12251 | wl23 | 14915 |
| wl4 | 16 | wl14 | 63 | wl24 | 32 |
| wl5 | 15 | wl15 | 2 | wl25 | 12853 |
| wl6 | 15813 | wl16 | 93 | wl26 | 11006 |
| wl7 | 11938 | wl17 | 4 | wl27 | 8828 |
| wl8 | 64 | wl18 | 289 | wl28 | 128 |
| wl9 | 17 | wl19 | 5 | | |

**Seed starting values** — [ESTIMATE] These are source-derived launch settings from `kernel.py`, pending compiled-resource checks. The zero-row call returns without launch. The stride-aware row takes precedence over all nonempty aligned rows when any tensor is noncontiguous or misses the seed's 16-byte alignment guard.

| Route | Dispatch by \(M\) | Output tile and reduction | Launch and staging |
|---|---|---|---|
| Stride-aware dot | Guarded nonempty | \(32\times64\), \(T_K=64\) | Per-tile grid, 4 warps, 3 stages |
| Single-row reduction | 1 | 4 columns per CTA, full \(K\) | 512 CTAs, 8 warps |
| Two-row reduction | 2 | 2 columns per CTA, full \(K\) | 1,024 CTAs, 4 warps |
| Batched dot | 3–16 | \(16\times16\), \(T_K=128\), 8 CTA-local K partitions, weights first | 128 CTAs, 4 warps, 3 stages |
| Batched dot | 17–32 | \(32\times16\), \(T_K=128\), 8 CTA-local K partitions, activations first | 128 CTAs, 8 warps, 3 stages |
| TMA GEMM | 33–192 | \(64\times64\), \(T_K=128\) | Per-tile grid, 5 input stages, 1 accumulator slot, grouping 1, 64-column epilogue |
| TMA GEMM | 193–512 | \(128\times64\), \(T_K=128\) | Persistent, 4 input stages, 2 accumulator slots, grouping 1, 64-column epilogue |
| TMA GEMM | 513–1,024 | \(128\times128\), \(T_K=64\) | Persistent, 6 input stages, 2 accumulator slots, grouping 1, 128-column epilogue |
| TMA GEMM | Above 1,024 | \(128\times256\), \(T_K=64\) | Persistent, 4 input stages, 2 accumulator slots, grouping 8, 32-column epilogue |

- [ESTIMATE] The TMA routes request 4 epilogue warps plus one producer warp and one MMA warp before compiler padding. Verify the effective compiled CTA size and allocation. Persistent grids use at most 148 workers under the local target override and are further limited by the tile count and actual GPU SM count.
- [ESTIMATE] TMA shared-memory payload per CTA is \(2(T_M+T_N)T_K S + 2T_M E + 16(S+Q)\) bytes, with \(S\) input stages, \(Q\) accumulator slots and \(E\) epilogue columns. In row order this gives 172,128, 213,088, 229,504 and 204,896 bytes before compiler padding. Budget one TMA CTA per SM at these settings by shared-memory use. Nominal TMEM column budgets before allocation rounding are \(QT_N\) = 64, 128, 256 and 512 columns, respectively. The largest route has no TMEM margin for another resident allocation. Reject any compiled variant that exceeds the B200 ceilings. The largest card workload uses [ESTIMATE] 216,997,888 bytes for A, B and C from their element counts, before reference, harness and allocator overhead.
- **Split-K sentinel** — [MEASURED, job 1795757800] On GB300 at `wl0` (\(M=6\)), the seed ran a \((1,128,1)\) grid with \((128,1,1)\) blocks, 131,072 bytes of dynamic shared memory and zero static shared memory. Tensor activity was 4.39–4.92%, with kernel-active durations of 8,736–9,440 ns. This was a single-workload profile. Pair it only with the same local shape and profiler settings.

**Warp-specialized overlap sentinels** — [MEASURED, local GB300 profile 20261127T055335Z] On the delivered D0.1 tree `be6ecf6906e7`, the locked card runner captured one profiled `_matmul` launch per row with Nsight Compute Source Counters and no local load or store spill sectors. The executed paths contain the phase waits, input TMA, tensor MMA and retirement commits, TMEM readout and output TMA. `wl12` exercises inter-output slot reuse. The other sentinels exercise input-ring wrap and the initial and terminal output paths.

| Sentinel | Peak live non-accumulator words by segment, supply / MMA / epilogue [MEASURED] | Local caps in the same order [ESTIMATE] | `tensor_pct` [MEASURED] | Local floor [ESTIMATE] |
|---|---:|---:|---:|---:|
| `wl2` | 32 / 56 / 51 | 32 / 56 / 56 | 7.17% | 6.4% |
| `wl18` | 34 / 59 / 89 | 40 / 64 / 96 | 18.43% | 16.5% |
| `wl10` | 22 / 43 / 155 | 24 / 48 / 160 | 43.32% | 38.9% |
| `wl12` | 26 / 44 / 59 | 32 / 48 / 64 | 85.35% | 76.8% |

- The bill sums live vector and uniform 32-bit register words at executed PCs in each segment, excluding predicates and the TMEM-resident accumulators. The liveness tool required a scratch copy with adjusted register-count metadata. The instruction stream was checked against the launched binary, and the scratch copy was used only for disassembly. The caps round each peak to a multiple of eight words, rounding up where needed. The floors use roughly 90% of the corresponding locked GB300 readings. These figures are local architecture evidence.
