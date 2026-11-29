# rsi-fb-003 milestone

## 0. Problem statement and target

- Compute fused BF16 residual add and RMS normalization with a per-channel weight. The card's frozen workload group and reference timings are in Worked Example.
- Correctness reference: the eager FP32 definition in `eval/leaderboard/problem.json`, judged by `eval/leaderboard.py`. Timing reference: the board's `T_b`, aggregated in `arch_baseline.json`. The reference NCU digest is empty. M0 uses the seed's local launch profile as an architecture signature.
- Timing boundary: `window.toml` defines one destination-passing call on preallocated output. The card flushes L2 and reads the CUPTI kernel span. The driver uses the workload geomean. The official B200 score aggregates the board's per-workload SOL scores.
- [MEASURED] B200 device baseline `geomean(T_b) = 0.0120323965 ms`. The device stop line below is the card's `geomean(T_SOL)` over the same workload group and window.
- [MEASURED] Official objective: meet the public B200 leader's SOL of **0.874376** with full coverage. Verified seed #106583 scored **0.678822** with full coverage. The device stop line and official SOL use different aggregations.
- [ESTIMATE] Hardware envelope from `prior/HARDWARE.md`: B200 SM100, 148 SMs, is the target. GB300 SM103 is for local compilation, correctness and diagnostics. Use B200-normalized operation-specific capacity at most 1.0 and derive the architecture from the active device.

target_ms: 0.0022762462
target_window: device

## 1. Problem contract (Math Spec)

- `run(hidden_states, residual, weight, output)` consumes contiguous row-major BF16 input matrices of shape `(B, H)` and a contiguous BF16 weight vector of shape `(H,)`. It writes the supplied contiguous BF16 `(B, H)` output on the current stream. The weight broadcasts across rows and the inputs stay read-only.
- For each row, let `s[j] = FP32(hidden_states[j]) + FP32(residual[j])`. Let `q = mean_j(s[j]²)`. The output is `BF16((s[j] × rsqrt(q + ε)) × FP32(weight[j]))`. The card fixes `H` and `ε` as recorded in Worked Example. The sum, squares, RMS statistic and weighting use FP32 through final conversion.
- Check the card's regular workloads and its prescribed integrity checks. The shape, dtype, layout, output buffer and timing contract come from the frozen card.

## 2. Decision DAG + phase order

| Phase | Decision | Dependency | Gate |
| --- | --- | --- | --- |
| M0 | D0.1 — verified seed dispatch and fused row reduction | Root | M0-gate |
| M1 | D1.1 — targeted input-load issue order | D0.1 and its closed M0-gate | M1-gate |

## 3. Decision details

### M0 — Seed architecture and first runnable version

#### D0.1 — Alignment and row-parallelism dispatch

- **Action** — Use the verified seed already in `kernel.py` for a single fused launch, selecting independent full-row reductions with disjoint output stripes on aligned underfilled calls, a full-row CTA as row parallelism grows, and a masked Triton row CTA for unaligned pointers. [VERIFY: ncu-direct]
- **Purpose** — Expose more CTAs when row count alone underfills B200, while keeping the FP32 statistic local to each CTA and covering the board's alignment and launch cases.
- **Trigger condition** — Use the all-buffer alignment test and short-batch cutoffs in Worked Example. [MEASURED] Latest completed #107840 changed the striped launch and scored 0.669344 with full coverage, below #106583. The runtime failures in #106685 and #107665 make the affected striped workloads priority smoke cases at the official shape and layout.
- **Cost** — Output striping repeats the whole-row input reads and reduction in each replica. The single-row route removes that replication as the grid grows. Only the owner stripe reads its weights and writes its output. The cluster launch groups independent CTAs for scheduling. Per-CTA warp partials and live FP32 row fragments set scratch and register costs, respectively. Use the B200 bounds in §5.
- **Depends on** — None.

**Topology contract.** Each aligned CTA owns its row statistic and the output range assigned by dispatch. Contiguous vector input and output accesses feed the FP32 add-square chain. The striped route brings the owned weights in before the row reduction and the whole-row route takes weights in the output stage. The row statistic uses a warp-local fold, a CTA-local warp-partial exchange and a final FP32 fold. The epilogue consumes the row statistic and retained FP32 values, and finishes their lifetime at BF16 output conversion. The masked route uses the same row contract and zero contribution from padded positions. The host chooses the target ISA from the active device and launches on its current stream. The existing seed contains both the aligned native path and the Triton fallback.

| Segment | Live values and exchange |
| --- | --- |
| Input and accumulation | Packed input vectors are short-lived through widening. FP32 row fragments and square accumulators stay in registers. Owned weights can coexist on the striped route. |
| Row reduction | The aligned route has one CTA-local FP32 scalar slot per warp. A warp leader writes its slot and CTA lanes read warp partials after the CTA barrier. Slots live from the partial write through the fold. No global workspace is used. |
| Output | Read the row scale and retained FP32 values, consume the owned weights and narrow at the store. |

- Intermediate MMA consumption-path ledger: none. The FP32 warp-partial array serves the scalar CTA reduction. No tensor-memory allocation is required.
- [SYNC: none] Each CTA uses its local reduction synchronization. [GATHER: none] Inputs are directly addressed by row and column. [PHASE: none] There are no staggered consumer warpgroups.

#### M0-gate — Launch, correctness and architecture

- [ ] Whole-machine smoke certificate first. Obtain a job `PROBE PASS` showing that the delivered paths lower and complete on real card inputs. Exercise every aligned dispatch regime, the priority failure cases in Worked Example and the masked route on valid unaligned input and output storage. Cross-compile the exported paths for SM100. Use the full card judge in the next row.
- [ ] [VERIFY: correctness] Pass the full frozen card judge and integrity checks for every workload. Verify the alignment fallback with the same mathematical contract.
- [ ] Mechanism-verification line [VERIFY: ncu-direct] — Match the seed's observed representative launch grid and block shape in Worked Example. Confirm one fused launch per nonempty call and zero dynamic shared bytes on the aligned path. Use a job launch trace or launch metadata probe if the automatic NCU hook is disabled. Probe the other regimes against the same dispatch table.
- [ ] [ESTIMATE] Architecture conformance — Aligned static scratch is one FP32 scalar per CTA warp. The expected representative amount follows the seed profile in Worked Example. Verify the scratch and B200 residency from compiler or launch metadata, and check that the CTA owns the full statistic and writes its assigned stripe. Compare the representative spill sectors with the seed reading when collecting manual NCU diagnostics.

### M1 — Independent load-latency trial

#### D1.1 — Interleave aligned input loads with FP32 widening

- **Action** — [ESTIMATE] On the targeted underfilled calls in Worked Example, move useful FP32 widening of one input into the interval between issuing the other input load and consuming it, with the seed's vector width, cache policy, launch geometry, reduction and output contract fixed.
- **Purpose** — Increase independent work inside the exposed input-load interval. A compiled schedule that widens an earlier value while the other operand can still be pending makes this hypothesis testable.
- **Trigger condition** — M0 passes and the targeted calls select the aligned striped path. The seed has a long-scoreboard signature in the representative GB300 job. This warrants a B200 trial. The recent striped launch and reduction changes tested different mechanisms.
- **Cost** — Earlier widening can increase live FP32 values and reduce residency. [ESTIMATE] Restrict reordering to one existing aligned vector per input per thread and the current FP32 row fragment. Keep dynamic scratch and global workspace at zero. Match the seed's compiled residency class using the B200 caps and reject spills or a lower residency class. A compiled schedule with no additional overlap, or an official B200 result with no targeted latency gain, falsifies this candidate.
- **Depends on** — ⇐ D0.1.

Supply issue order expressibility:

`[EXPR: A=none(nvrtcResult nvrtcCompileProgram(nvrtcProgram prog, int numOptions, const char * const *options)); B=ld.global.L1::evict_last.v8.u32; C=toolchain-limit | -]`

- Rung A probes native source-level reordering on the existing aligned seed path. Print the actual compile API, SM100 target and selected load/conversion order. Record one [MEASURED] reading from the resulting SM100 cubin, including whether the intended order survived lowering.
- If the native compiler erases the change, rung B tests constrained inline PTX using the seed's vector load opcode and existing widening semantics. Obtain a job-recorded `PROBE PASS` on the resulting SM100 issue order before using the change, or record the absent footprint or compile error as `none(...)`. Record one [MEASURED] reading from this rung before recording `C=toolchain-limit`. The lower-surface opcode above denotes the candidate interface. Its ordering effect is determined by the probe.

#### M1-gate — Official B200 trial and promotion

- [ ] [VERIFY: correctness] Pass the full card locally and compile the exact exported candidate for SM100. Record its source hash and give the correct independent candidate to the official B200 submission lane.
- [ ] Mechanism-verification line — Require a job-backed issue-order probe verdict from the SM100 cubins for the exact seed and candidate. [ESTIMATE] Require at least one additional independent FP32 widening operation between an input vector load and its first dependent use on the targeted route. Record the relevant SASS order as report evidence and check that access width and resource bounds hold. Reattribute a timing gain if this predicate misses.
- [ ] [ESTIMATE] Official B200 performance — Require full workload coverage. Record the candidate and #106583 per-workload latency for both targeted cases, normalized to the card's corresponding `T_b` values in Worked Example. Require a lower targeted-pair latency geomean and a higher full official SOL than #106583 to promote. Retain the strongest verified B200 seed if coverage, mechanism or performance fails. A pending receipt leaves the official ruling open.
- [ ] Advisory NCU analysis — Compare the targeted route with the seed on the same local profile workload where available. Report long-scoreboard, spills and residency as diagnostics. Official B200 timings settle the performance ruling.

## 4. Known dead ends

| Decision | Symptom | Iteration | Retry precondition |
| --- | --- | --- | --- |
| — | The current student ledger is empty. | — | — |

## 5. Global correctness / performance gate

- Use the frozen SOL-ExecBench judge, reference, tolerances and integrity checks in `eval/leaderboard.py` and `eval/leaderboard/problem.json`. Correctness and coverage are binary. Preserve the card's shapes, inputs, output ABI, clocks and timed boundary.
- Report device time and per-workload results under the card. B300 readings serve correctness, compatibility and diagnostic profiling. Use official B200 coverage and SOL for ranking and promotion.
- [ESTIMATE] B200 ceilings from `prior/HARDWARE.md`: static/default shared memory at most 48 KiB/CTA, 227 KiB/CTA with opt-in and 228 KiB/SM. Cap registers at 255/thread and 65,536/SM, threads at 1,024/CTA, and resident threads, warps and CTAs at 2,048, 64 and 32 per SM. Use the strictest effective limit with allocation rounding and concurrent CTAs. Limit clusters to 8 CTAs and TMEM to 512 columns/SM. Total memory including native and framework allocations must fit within 180,000,000,000 bytes with runtime headroom. Card user BF16 buffers require `2H(3B+1)` bytes, with harness and runtime allocations counted separately.
- [ESTIMATE] The seed uses ordinary nonpersistent grids. Use the runtime queried SM count clamped by `FK_TARGET_SMS` when set for any SM-sized split search or workspaces, with the local override set to the B200 scheduling count. Check actual SM100 compiler metadata against the residency and scratch ceilings for every submitted branch.
- Attribute a wrong launch footprint to alignment or row-regime dispatch before changing reduction math. Attribute a spill after scheduling to widened values living longer and shorten the overlap window. If the issue-order probe passes and official latency stays flat, record the trial as rejected. BF16 storage and FP32 arithmetic use the seed's SM100 floating-point path.

## 6. Rules

- Follow the phase order and freeze the signature and topology at M0. Submit each gate as a separate acceptance row. After green, a delivery may use `[CLOSES: M<k>-gate]` for the driver to record that same tree's reading in a separate gate row. Build rows use compile and probe self-checks and are NEUTRAL until whole-machine correctness passes.
- Delivery granularity is free within the DAG, with one reading per measured commit. Record shared budgets and knobs for a bundled delivery, join its decision IDs with `+`, and attribute its result to the bundle. For a new launch-sensitive mechanism, mount it individually and smoke it. If the same bundle FAILs whole-machine twice in a row, unbundle it before retrying. Record any failure-triggered temporary form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and its restoration with `[RESTORED: D<x>.<y>]`. Clear placeholders before submitting a gate.
- Each clean gate line takes a single PASS with [MEASURED] evidence and a job or submission ID. Remove an N/A line only upon discovering structural inapplicability. DEFERRED requires ref reachability within the same resources, measured local nonresponse and a named later gate with a receiving mechanism and falsification test. Unresolved applicable lines at the final gate require a metric-by-metric ref comparison and an INFEASIBLE ruling if the evidence supports it. Correctness and architecture conformance must pass. INFEASIBLE can stop the loop only via the meta driver's reachability ruling.
- Relaxed early performance checks state both the regression they catch and the variation they allow, with the tighter check at the gate that owns the lever. Only declared companion-group intermediate deliveries qualify for performance relaxation, with the performance account settled at the phase gate. Refine an independent clearly regressing implementation before freezing it. When the magnitude of the concept's gain is unknown, use an A/B and accept its result. Correctness and structural completion stay binary throughout.
- Mark observations [MEASURED] with provenance and forecasts [ESTIMATE] with their basis. Retain the strongest verified full B200 artifact and reject clear official regressions. Consult `prior/B200_CAMPAIGN.json` for pending trials and recent variants before preparing a distinct candidate. The coordinator handles official submissions and score updates.
- L0 read scope allows the card, the active workspace, the supplied `prior/` files, certified KB and public technical material. Treat the supplied current seed as the starting tree. Read implementation priors under their declared licenses. Oracle source and other runs or disallowed sources in the harness read fence are outside the student's read scope. Copying public code into the milestone, KB or probes, transcribing implementation bodies, and editing protected harness or judge files violate the task. The harness rejects deliveries that alter the protected files.

## Worked Example

**Frozen card workloads [MEASURED, card].** All rows use hidden width **7168**, BF16 inputs and output, and epsilon **0.000001** as fixed by the card definition. Times are the board's device-window values in `eval/leaderboard/problem.json`.

| Workload | Batch | `T_b` (ms) | `T_SOL` (ms) |
| --- | ---: | ---: | ---: |
| wl0 | 7 | 0.004992 | 0.0004 |
| wl1 | 1 | 0.004608 | 0.0004 |
| wl2 | 32 | 0.004928 | 0.0006 |
| wl3 | 18 | 0.0050555 | 0.0005 |
| wl4 | 539 | 0.007584 | 0.0034 |
| wl5 | 14521 | 0.156384 | 0.0819 |
| wl6 | 11949 | 0.1299045 | 0.0674 |
| wl7 | 64 | 0.004976 | 0.0008 |

**D0.1 dispatch [ESTIMATE, seed source contract].** The source inspected in `prior/submission.py` and the active `kernel.py` match the [MEASURED] #106583 campaign digest `a6a50bb01f67fd25e6bd51fa5fb4e3a8b8dee8a356d3f64551db90bc76f12be0`.

| Predicate, in priority order | CTA grid | CTA and access parameters |
| --- | --- | --- |
| `B = 0` | No launch | — |
| Any input or output pointer lacks 32-byte alignment | `(B, 1, 1)` | Masked Triton row tile of 8192 elements, 8 warps, mask at `H` |
| Aligned, `1 ≤ B ≤ 24` | `(B, 4, 1)` | 448 threads, 4 output stripes, cluster size 4 in the stripe dimension, load-balancing preference |
| Aligned, `24 < B ≤ 40` | `(B, 4, 1)` | 448 threads, 4 output stripes, cluster size 1 with load-balancing preference |
| Aligned, `40 < B ≤ 64` | `(B, 2, 1)` | 448 threads, 2 output stripes, cluster size 1 with load-balancing preference |
| Aligned, `B > 64` | `(B, 1, 1)` | 224 threads, one full-row CTA, ordinary launch |

- [ESTIMATE] Aligned CTAs use 16 consecutive BF16 elements per lane vector (32 bytes), with output stripes of 1792 or 3584 elements. The 448-thread CTAs have one vector per input per lane and 56 bytes of aligned warp-partial scratch. The 224-thread CTA has two vectors per input per lane and 28 bytes of scratch. The seed launch-bound residency targets are 2 CTAs/SM for striped and 4 CTAs/SM for whole-row. Confirm achieved residency using resources after allocation rounding.
- [MEASURED, job 1795841091] Seed GB300 preflight on wl0 observed block `(448, 1, 1)`, grid `(7, 4, 1)`, 56 bytes static and 0 bytes dynamic shared memory, and 0 local load/store spill sectors or shared-memory bank conflicts. Long-scoreboard was 7.54–9.06 per issued instruction and DRAM throughput was 0.53–0.58% of local peak. These are local diagnostic readings.
- [MEASURED, official B200] #106583 and #107840 timed 8/8. #106685 scored 0.549072 with 7/8 timed and a runtime error at wl2 (`042aaf83-e452-482a-844f-0267918beaf2`, batch 32). #107665 scored 0.508026 with 6/8 timed and runtime errors at wl2 and wl3 (`37a25eac-6754-4c33-b5ca-37775bd5acc9`, batch 18). Smoke the exact card inputs for those UUIDs, capturing shapes, strides, dtype, alignment and cluster attributes so each dispatch path can be checked against the seed. Source: `prior/B200_CAMPAIGN.json`.
- [ESTIMATE] D1.1 addresses only wl1 (batch 1) and wl0 (batch 7) in the aligned clustered route. Both use the same CTA format, so compare the changed SM100 schedule with the exact seed before exporting. Use the board's timings for those workload UUIDs and require 8/8 timed for the official trial. The campaign file supplies the seed's aggregate SOL. Batch-specific seed timings require the official #106583 workload results for the M1 comparison.
