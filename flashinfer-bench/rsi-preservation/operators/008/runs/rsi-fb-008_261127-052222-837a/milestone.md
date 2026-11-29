# 008_gemm_n4096_k14336 milestone

## 0. Problem statement and target

target_ms: 0.0197063862
target_window: device

- **Operator** | Destination-passing FP16 GEMM for the down projection. The frozen workload table is in the Worked Example and comes from `eval/leaderboard/problem.json`.
- **Reference and judge** | Use the card's eager PyTorch definition as the numerical judge via `eval/bench.py`. The timing reference is the B200 SOL-ExecBench board baseline T_b, whose full-group device geomean is **0.0468682877 ms** [MEASURED, `arch_baseline.json`]. The governor's target is **42.05% of T_b** [ESTIMATE, ratio rounded from the measured baseline and the target in `student/governor_ledger.jsonl`].
- **Timed window** | One call from its first to last kernel on the device. This includes any gap between a producer and a reducer. The harness preallocates the destination. Report device and end-to-end times using the frozen card and judge the target on the full-group device geomean.
- **Hardware** | Official B200 SM100a, 148 SMs and rated HBM bandwidth 8 TB/s [ESTIMATE, target profile for bandwidth]. Local GB300 SM103a, 152 SMs on this run's development configuration. The job recorded 1500 MHz graphics and 3996 MHz memory [MEASURED, job 1795756952]. Use the queried SM count and device capability. The run has no qualified dense FP16 throughput ceiling at locked clocks.
- **Toolchains** | Local PyTorch 2.10.0 with stock Triton 3.6.0 and official B200 PyTorch 2.9.0 with fbtriton 3.7.1, as recorded in `prior/HARDWARE.md`. Cross-compile portable source for SM100 as a compatibility check and use the official B200 collection for qualification.
- **Architecture evidence** | The forward launch footprint comes from profiling the already seeded `kernel.py` on the local device with the card's `ncu` task [MEASURED, job 1795756952]. The B200 timing baseline has no NCU signature. Static topology and dispatch values below come from the seed. The prior B200 submission log records missing timing activity and is incomplete.

## 1. Problem contract (Math Spec)

| Tensor | Logical shape | Type and layout |
|---|---|---|
| A | M × K | FP16, row and reduction axes |
| B | N × K | FP16, output-column and reduction axes |
| C | M × N | FP16, row and output-column axes, caller-owned destination |

- **Math** | For each valid output row i and column j, C[i, j] is the FP16 result of the dot product of A[i, :] with B[j, :] over K. Equivalently C = A × Bᵀ.
- **Calling convention** | `run(A, B, C)` writes C on the current stream. The benchmark supplies contiguous tensors. For supported tensor views, the indices in the math contract refer to logical axes.
- **Correctness checklist** | Verify the orientation of B, complete K coverage, and writes confined to valid output rows and columns.

## 2. Decision DAG + phase order

| Phase | Order | Closing row |
|---|---|---|
| M0 | **D0.1 first**, then D0.2 and D0.3. D0.4 depends on D0.2 and D0.3. | M0-gate |

- **M0 goal** | Qualify the seed's destination-passing dispatch, reduction contract and Blackwell resource topology, then obtain the first whole-machine reading. The split handover and GEMM tile ownership determine which outputs the pipeline can publish.
- **Opening build** | Start D0.1 by requesting a whole-machine launch smoke on the current seed. Qualify decisions already present in `kernel.py` on the current tree and record them using build-phase semantics. Keep the first full numerical and timing evaluation in the separate gate row.
- **Lever scope** | Operand ring depth, accumulator buffering depth and legal swizzle modes have seed starting values. Any tuning belongs to a later decision priced on the applicable tree. The gate below closes the only phase in this patch.

## 3. Decision details

### D0.1 Qualify the entry point and dispatch

- **Action** | Use the existing destination-passing entry point with distinct routes for the aligned single-row case, aligned matrix regimes, and the stride-aware or descriptor-misaligned case. Preserve the empty-input return.
- **Purpose** | Establish coverage of the frozen card and route inputs to compatible kernels using tensor metadata.
- **Trigger condition** | First eligible decision at iteration zero. Launch the current entry point with real card tensors through each applicable dispatch branch and synchronize to verify completion.
- **Cost** | Shape and alignment checks on the host and separate JIT specializations. Use the frozen card's grouping and input generation for the official shapes.
- **Depends on** — None.
- **Verification** | [VERIFY: correctness] The destination and each timed dispatch regime are checked by the judge. Single-row and stride-aware routes have affine feeds and independent CTA ownership [SYNC: none] [GATHER: none] [PHASE: none].

### D0.2 Fix reduction precision and the split handover

- **Action** | Use FP32 accumulators and a final FP16 destination write. Where the seed splits the K axis, preserve disjoint K ownership and a separate same-stream FP32 reduction of padded partials.
- **Purpose** | Preserve numerical equivalence and expose enough parallel work for the seed's split regimes.
- **Trigger condition** | Applies to all routes for precision and to aligned matrix regimes with split count above unity for the handover. Use the seed dispatch table in the Worked Example.
- **Cost** | The split path allocates one FP32 plane per split, padded to the output-row tile boundary. It adds one write and one read per valid partial plus a reducer launch. Direct routes write the destination once.
- **Depends on** — ⇐ D0.1.
- **Verification** | [VERIFY: correctness] Apply the frozen judge across split and unsplit workloads, including an incomplete final row tile. Split planes use affine addressing and same-stream kernel ordering [SYNC: none] [GATHER: none] [PHASE: none].

| Intermediate | Producer, owner and layout | Initialization and publication | Consumer |
|---|---|---|---|
| Split partials | Call-local FP32 workspace. Each split owns a plane of padded rows × N in output order and each CTA owns disjoint tiles within it. | Producer overwrites its full valid-output footprint. The row padding keeps a tail store within its plane. Same-stream launch order publishes all planes before reduction. | One reduction per valid output element reads all split planes, accumulates in FP32 and writes FP16 C. |

### D0.3 Fix GEMM tile and accumulator ownership

- **Action** | Use the seed's persistent output-tile grid on the aligned matrix path, one worker population per active split, with a per-CTA FP32 tensor-memory accumulator for Blackwell tensor-core MMA. Use the seed's operand exchange for short-row regimes and restore output orientation in the epilogue.
- **Purpose** | Match the tensor-core tile geometry to output work and keep each accumulator local to the CTA owning the tile.
- **Trigger condition** | Aligned matrix inputs routed by D0.1. Derive the output tile count from the logical shape, and cap the workers per split by the queried SM count divided by the split count. Use the tile and group choices in the Worked Example.
- **Cost** | Edge tiles may execute padded work. Tensor-memory payload is one FP32 output tile per live accumulator slot. The epilogue reads the seed's output subtile per drain to bound live register fragments.
- **Depends on** — ⇐ D0.1, D0.2.
- **Verification** | [VERIFY: ncu-direct] Check the representative CTA grid and compiled block size in the Worked Example.

### D0.4 Fix the asynchronous supply and writeback topology

- **Action** | Use separate warp roles for affine TMA supply, tensor-core MMA and epilogue drain. Keep CTA-local operand stages and accumulator slots on distinct ready/free handoffs, and use one shared output face per CTA for the bulk store.
- **Purpose** | Overlap the supply of later reduction tiles with the current MMA, and overlap epilogue drain with the next output tile when another accumulator slot is available.
- **Trigger condition** | The descriptor-eligible GEMM path has D0.3 tile ownership and D0.2 write ownership. Use the seed stage and slot settings in the Worked Example. One operand stage supplies one reduction slice consumed by the MMA path.
- **Cost** | Operand storage is two bytes per element of the staged A and B tiles. The output face costs one output subtile at the destination or partial-plane dtype, plus alignment and handoff storage. Keep the high-precision accumulator in tensor memory between reduction slices.
- **Depends on** — ⇐ D0.2, D0.3.
- **Verification** | [VERIFY: ncu-direct] The representative shared-memory footprint, tensor activity and barrier-stall ratio are observed with the card profiler. [SYNC: mbarrier-pipeline] [GATHER: none] [PHASE: none]. There is one MMA consumer role.

**Shared storage and access paths** [ESTIMATE, seed source and profiler footprint]. No MMA result re-enters a later MMA as an operand, so the intermediate consumption-path ledger for MMA-to-MMA reuse is empty.

| Face and owner | Write side | Read side and lifetime |
|---|---|---|
| Separate FP16 A and B operand stages, CTA-local supply role | Bulk TMA into a reusable shared stage | MMA reads the shared descriptors after the current slice becomes ready. The stage stays live until that MMA has released it. |
| Output subtile, CTA-local epilogue | Distributed shared store of the tensor-memory drain, in logical output orientation | Bulk TMA to the destination or split plane. The face stays live until the store releases it. |
| Slot state, CTA-local and per stage or accumulator slot | Ready and free barrier arrivals by the owning role | Consumer and producer waits protect reuse across ring wraps. |

**Issue order and live-set budget** [ESTIMATE, seed source]. The prologue can fill operand stages up to the configured ring depth. For each reduction slice, supply waits for the prior occupant of its slot to retire, and MMA waits for the current slice's copy while later slices can arrive in other stages. For each output tile, MMA waits on the earlier tile occupying its accumulator slot, and the epilogue waits on the completed current tile. During the reduction, hold the live FP32 accumulators in tensor memory and keep operand payloads in shared memory. During the drain, bound non-accumulator fragment payload to one output subtile's conversion and one shared output face, plus address and barrier state. Conversion ends the drained FP32 fragment's register lifetime. If local spill appears, first check fragment lifetime and then duplicate materialization before escalating a topology miss to meta.

### M0 Gate

1. **Prerequisite** | Hold a passing whole-machine smoke certificate for the candidate tree. Launch and synchronize every delivered path at real card shapes, including the split producer and reducer and the stride-aware route. Attach the non-numerical smoke result and submit `M0-gate` as a separate row.
2. **Correctness** [VERIFY: correctness] | The frozen card passes the full group under §5. Split-path results must respond to changed inputs. Consecutive failed evals with identical per-tensor differences are a reason to check partial-plane publication, coverage and address mapping.
3. **Architecture conformance** [VERIFY: ncu-direct] | On the representative aligned direct GEMM, the launch count, CTA block/grid and shared-memory footprint satisfy the Worked Example. Inspect the same candidate tree with the card's `ncu` task on the locked local device. If the automatic digest has no NCU data, use the GPU probe channel to obtain the card's scoped NCU CSV and report the job and observed values.
4. **Mechanism-verification line** [VERIFY: ncu-direct] | Representative `tensor_pct` meets the Worked Example's lower bound. This checks that the supply and MMA path remains active. Report the representative local load/store sector counts alongside it to check for spill.
5. **Sync mechanism-verification line** [VERIFY: ncu-direct] | Representative `stall_barrier` is within the Worked Example's upper band on the same local device and stack. On a miss, check ready/free slot ownership and the expected wait targets before accepting the phase.

| Ruling | Record and disposition |
|---|---|
| PASS | One line per passed item with the measured value and job. A mechanism miss keeps the gate open even when end-to-end correctness passes. M0 records latency against T_b without an absolute latency cutoff. |
| DEFERRED | Requires measured reachability within the same resource envelope, measured local non-response with its cause, and a named later gate and lever. That gate must test the hypothesis and give a final ruling. M0 is currently the last phase and has no receiver. |
| INFEASIBLE | Give a metric-by-metric reference comparison and an optimistic lower bound, then follow §6. |
| N/A | Record runtime structural inapplicability and remove the affected row from the checklist. Missing data for an applicable mechanism leaves the line open. |

## 4. Known dead ends

- The trajectory is empty. Iteration zero stopped before evaluation because the milestone was missing. There are no measured dead ends to carry into M0.

## 5. Global correctness / performance gate

- **Correctness** | Use the SOL-ExecBench judge in `eval/leaderboard.py`. Each workload must pass its full set of correctness trials. For finite values the default criterion is at least 0.99 of output elements within the bound `0.01 + 0.01 × abs(reference)` [ESTIMATE, frozen judge configuration]. Apply the harness's tensor sanity and integrity checks.
- **Performance** | Use a complete same-window group record. Compare the device geomean with the measured B200 T_b and §0 target. Treat local GB300 results as comparative evidence and obtain official B200 completeness and correctness before making a score claim. A missing timed workload is a coverage miss.
- **Health and diagnosis** | Low tensor activity with elevated barrier stalls points to the handoff. Check current-stage readiness and previous-slot release. With barrier stalls in band, consult long scoreboard and MIO stalls, DRAM traffic, and local sectors to distinguish feed latency from excess live state. Compare the same workload, scope and stack. Job 1795756952 profiles the seed on the local representative workload only.

## 6. Rules

- **Delivery** | Choose commit granularity within the DAG. Build sub-steps use local compile and probe checks and are recorded NEUTRAL until the first whole-machine correctness PASS. Submit each milestone gate as its own row. After green, a valid `[CLOSES: M<k>-gate]` can file a separate gate row from the delivery's reading, and an unchanged tree can reuse its last eligible KEEP.
- **Measurement** | After green, measure each changed tree once and mark the source. Use [MEASURED] with a job for observations and [ESTIMATE] with its basis for projections and unmeasured contract values. Carry the timing window and workload identity with each comparison.
- **Watermark** | Revert a clear independent regression beyond measurement noise. The template's approximate ±1% comparison band [ESTIMATE] is for noise, with no per-workload threshold. Settle the performance of declared companion groups at their closing gate.
- **Bundle ledger** | Join bundled decision IDs with `+` and record shared tile, memory, register and synchronization budgets. A revert and its reading apply to the whole bundle. Retry in smaller units or record the changed precondition for retrying the same bundle.
- **Smoke and fallback** | For a newly mounted high-risk mechanism, require a smoke before mounting the next one. If an identical bundle fails whole-machine twice, unbundle it and temporarily use a conservative form where needed. Open each temporary form with `[PLACEHOLDER: D<x>.<y> → <real form>]` and clear it with `[RESTORED: D<x>.<y>]` before attempting gate closure.
- **Freeze and provenance** | Preserve the entry and resource topology after M0. Work from the existing `kernel.py`, the frozen card, the supplied hardware KB and local DSL interfaces. The prior manifest lists the snapshot's licence as unknown, so take no code from that snapshot. Exclude hidden optimized references, other branches and external implementation source. Online public material may inform a mechanism where the harness allows access. Any copied online code or optimized reference implementation body invalidates the submission, including copies in probes or the KB.
- **INFEASIBLE** | Present the measured metric-by-metric comparison. A reference achieving the line in the same resource envelope is evidence of reachability. A stop requires meta's `cause_class: INFEASIBLE`, a BLOCKED reachability ruling and `floor_opt > target × 1.20` [ESTIMATE, policy threshold].

### Tightness rules for performance metric lines

> Performance metric lines may appear in early milestones in a relaxed form as health checks, but
> **the comment must state what exactly is being caught and what is let through**; the tightened
> version sits in the milestone that has the means to close it. If a line unexpectedly fails beyond
> the relaxed line, issue the three-condition analysis per A.5 "Gate three-state ruling" and rule
> DEFERRED or INFEASIBLE; evidence that the ref meets it with the same resources **does not support**
> INFEASIBLE.
>
> Performance relaxation during the rebuild phase is distinguished by companion group, not applied
> across the board: **intermediate commits inside a companion group** (declared in the ledger) are
> expected to regress (let through, not refined; the performance account is settled at the group's
> end / the milestone gate); an **independent commit outside a group** (whose conceptual gain can be
> estimated as positive) that regresses is a red flag of a dubious implementation → refine it within
> this step before freezing, rather than letting it through and freezing.
> **Boundary**: for a step whose conceptual gain cannot be estimated in magnitude, "rough
> implementation" cannot be told apart from "the concept is useless at this shape", so no forced
> judgment — just A/B and accept the result.

## Worked Example

**Frozen card** [ESTIMATE, fixed manifest values in `eval/leaderboard/problem.json`]. All 43 workloads use FP16 A, B, C with N=4096 and K=14336. M values below are in workload order.

| Workload IDs | M values |
|---|---|
| wl0–wl15 | 256, 248, 240, 232, 224, 216, 208, 200, 192, 184, 176, 168, 160, 152, 144, 136 |
| wl16–wl31 | 128, 120, 112, 104, 96, 88, 80, 72, 64, 56, 48, 40, 32, 24, 16, 8 |
| wl32–wl42 | 4, 2, 1, 7, 35, 972, 70, 2053, 8192, 2379, 15 |

**D0.1–D0.4 seed parameters** [ESTIMATE, static transcription from the supplied `kernel.py`]. The dispatch table applies to contiguous inputs and destination with 16-byte pointer alignment. Otherwise the stride-aware route uses a 32 × 64 × 64 tile with FP32 accumulation, four warps and three starting stages. For one aligned row, the vector route uses two columns per CTA and a K chunk of 2048 with four warps. The descriptor path uses the default MMA shared-memory layout for each descriptor, a four-warp epilogue, one supply warp and one MMA warp as source settings.

| Aligned M | CTA tile M × N × K | K splits | Operand stages, start | Exchange operands | M tile group | Accumulator slots, start | Output drain N |
|---|---:|---:|---:|---|---:|---:|---:|
| 2–16 | 16 × 64 × 256 | 2 | 5 | yes | 1 | 1 | 64 |
| 17–32 | 32 × 64 × 256 | 2 | 4 | yes | 1 | 1 | 64 |
| 33–64 | 32 × 64 × 256 | 1 | 4 | yes | 4 | 1 | 64 |
| 65–128 | 128 × 64 × 128 | 2 | 4 | yes | 1 | 1 | 64 |
| 129–256 | 64 × 128 × 128 | 1 | 4 | no | 1 | 1 | 128 |
| Above 256 | 128 × 256 × 64 | 1 | 4 | no | 4 | 2 | 64 |

**Representative M0 predicates**. Use wl0, M=256, with one scoped call for launch structure and repeated calls for mechanism metrics. Use medians when a job repeats the call.

| Observable | Local seed reference [MEASURED, job 1795756952] | M0 criterion |
|---|---|---|
| `kernel_count`, `grid_size`, `block_size` | One GEMM per call, grid (128, 1, 1), block (256, 1, 1) | Same footprint on the local representative path. |
| Shared storage per CTA | 213084 B dynamic, 0 B static | [ESTIMATE] At least 212992 B total for the seed's operand and output payload and at most 223739 B, approximately 5% above the seed to allow layout and barrier overhead. |
| `tensor_pct` | 58.575% median | [ESTIMATE] At least 53.575%, allowing a five-point margin for collection variation while screening out a material loss of overlap. |
| `stall_barrier` | 8.915 median, NCU stalled-barrier-per-issue-active ratio | [ESTIMATE] At most 11.15 on the same stack, the measured median × 1.25 rounded up. |
| Local spill context | 0 load and 0 store sectors across the eight profiled launches | Report as diagnostic evidence for the live-set budget. |

The representative seed profile is a launch and mechanism measurement. Its NCU kernel active time has a different collection window from the full-group B200 timing baseline.
